"""Stage 2 — 由 1 Hz 資料建立 10 分鐘特徵表。

設計重點：

1. **風向一定要用 circular 統計**。直接算算術平均會讓 350° 與 10° 平均成
   180°，完全錯誤。本資料 WD 最大值恰為 360.000，跨零必然發生。

2. **跨通道物理特徵才是核心訊號**。單通道統計（mean/std/…）看不出感測器
   壞掉，因為風本來就會變。真正有訊息量的是「兩支應該一致的感測器現在不
   一致了」—— 百米冗餘對的差、比值，以及窗內 1 Hz 序列的相關係數。
   實測 2021-08 劣化期間相關係數由 0.998 掉到 0.970，就是這個特徵抓到的。

3. **零值判定必須 era-aware**。2019-08-26 全站重新校正後，四個通道的
   floor 全部改變（例如 WS_100E 由 0.241 變 0.264，且開始出現真正的 0）。
   用單一固定門檻會把 2019-08 之後整段誤判。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    HEIGHTS,
    PRIMARY_WD,
    REDUNDANT_PAIR,
    SCALAR_CHANNELS,
    WD_CHANNELS,
    WS_CHANNELS,
    get_eras,
    load_config,
)

# --- circular 統計 ----------------------------------------------------------


def _wrap360(x):
    """把角度收進 [0, 360)，並確保「幾乎是 0」不會變成 360。

    浮點陷阱：350° 與 10° 的向量平均會算出 -2.4e-15 度，取 % 360 之後
    變成 360.0（而不是 0.0）。接著 wd_sector = mean // 30 就會得到 12，
    憑空多出第 13 個風向扇區，讓分層標準化多一組樣本極少的雜訊組。
    """
    x = np.mod(x, 360.0)
    return np.where(x >= 360.0 - 1e-9, 0.0, x)


def circ_mean(deg: np.ndarray) -> float:
    """風向的向量平均（度）。"""
    r = np.deg2rad(deg)
    ang = np.rad2deg(np.arctan2(np.nanmean(np.sin(r)), np.nanmean(np.cos(r))))
    return float(_wrap360(ang))


def circ_std(deg: np.ndarray) -> float:
    """Yamartino 式的 circular 標準差（度）。

    R 越接近 1 表示風向越集中；R 接近 0 表示風向亂轉。
    """
    r = np.deg2rad(deg)
    s, c = np.nanmean(np.sin(r)), np.nanmean(np.cos(r))
    R = np.hypot(s, c)
    R = min(max(R, 1e-12), 1.0)
    return float(np.rad2deg(np.sqrt(-2.0 * np.log(R))))


def circ_diff(a, b):
    """a ⊖ b，結果落在 (-180, 180]。用於 veer（上下兩層風向差）。"""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def _resample_circ(series: pd.Series, window: str) -> tuple[pd.Series, pd.Series]:
    """向量化的 circular 平均與標準差。

    等價於逐窗呼叫 circ_mean/circ_std，但用 resample 的 sin/cos 平均一次算完，
    比 .apply(lambda) 快兩個數量級（4,464 個窗 x 2 通道會很有感）。
    """
    r = np.deg2rad(series.to_numpy(dtype="float64"))
    parts = pd.DataFrame({"s": np.sin(r), "c": np.cos(r)}, index=series.index)
    g = parts.resample(window).mean()
    mean = pd.Series(
        _wrap360(np.rad2deg(np.arctan2(g["s"], g["c"]))), index=g.index
    )
    R = np.hypot(g["s"], g["c"]).clip(1e-12, 1.0)
    std = np.rad2deg(np.sqrt(-2.0 * np.log(R)))
    return mean, std


def _resample_corr(x: pd.Series, y: pd.Series, window: str) -> pd.Series:
    """窗內 1 Hz 皮爾森相關係數（向量化）。

    pandas 的 Resampler 沒有 .corr(other)，而 .apply 逐窗算會很慢。
    這裡用 corr = (E[xy] - E[x]E[y]) / (sd_x * sd_y) 直接由 resample 動差算出。
    先把兩邊任一為 NaN 的時刻同時遮掉，確保兩者用同一組樣本。
    """
    both = pd.DataFrame({"x": x, "y": y}).dropna()
    if both.empty:
        return pd.Series(dtype="float64")
    g = both.assign(xy=both["x"] * both["y"]).resample(window)
    m = g.mean()
    n = g.size()
    # 用母體標準差 (ddof=0) 才與 E[xy]-E[x]E[y] 一致
    sx = g["x"].std(ddof=0)
    sy = g["y"].std(ddof=0)
    cov = m["xy"] - m["x"] * m["y"]
    corr = cov / (sx * sy).replace(0.0, np.nan)
    return corr.where(n >= 2)


# --- 逐秒 QC ----------------------------------------------------------------


def _run_lengths(values: np.ndarray) -> np.ndarray:
    """每個位置所屬的「連續同值 run」有多長。用於卡值偵測。

    注意 NaN 不算同值（NaN != NaN），這正是我們要的行為。
    """
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = values[1:] != values[:-1]
    group = np.cumsum(change) - 1
    counts = np.bincount(group)
    return counts[group].astype(np.int32)


def _era_floor(ts: pd.Timestamp, channel: str) -> float:
    for era in get_eras():
        if era.start <= ts < era.end:
            return era.floors.get(channel, 0.0)
    return 0.0


def era_name_for(ts: pd.Series) -> pd.Series:
    """向量化的 era 標記。"""
    out = pd.Series("unknown", index=ts.index, dtype="object")
    for era in get_eras():
        mask = (ts >= era.start) & (ts < era.end)
        out[mask] = era.name
    return out


def compute_qc_flags(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """逐秒 QC，回傳與 df 同長度的 flag 表。

    這些 flag 之後會彙總成每 10 分鐘的計數特徵，**不直接當最終判準**。
    實測 WS 通道每月 stuck >= 60 s 可達數千秒，單獨拿來判異常會滿江紅。
    """
    cfg = cfg or load_config()
    ranges = cfg["qc_ranges"]
    qc = cfg["qc"]
    out = pd.DataFrame(index=df.index)

    for ch in WS_CHANNELS + WD_CHANNELS + SCALAR_CHANNELS:
        v = df[ch].to_numpy(dtype="float64")
        lo, hi = ranges[ch]
        out[f"{ch}__oor"] = (v < lo) | (v > hi)
        out[f"{ch}__nan"] = np.isnan(v)
        runs = _run_lengths(v)
        thr = qc["stuck_min_run_scalar"] if ch in SCALAR_CHANNELS else qc["stuck_min_run_ws"]
        out[f"{ch}__stuck"] = runs >= thr
        out[f"{ch}__runlen"] = runs

    # spike：1 秒內風速跳動超過物理上限
    for ch in WS_CHANNELS:
        d = np.abs(np.diff(df[ch].to_numpy(dtype="float64"), prepend=np.nan))
        out[f"{ch}__spike"] = d > qc["spike_max_dws"]

    # 零值／低於該 era 的起動門檻
    ts0 = df["TIMESTAMP"].iloc[0]
    for ch in WS_CHANNELS:
        v = df[ch].to_numpy(dtype="float64")
        floor = _era_floor(ts0, ch)
        out[f"{ch}__zero"] = v == 0.0
        out[f"{ch}__below_floor"] = v < floor - 1e-9

        # 「卡在起動門檻上」不是故障，是沒有風。
        #
        # 實測 2020-09-09 22:00 有一段 2,291 秒的固定值 run，四個通道同時發生，
        # 一開始看起來像嚴重的多通道卡值。但實際的值是：
        #   WS_100E=0.000（2019 校正後的真零）、WS_100W=0.235、
        #   WS_69W=0.244、WS_38W=0.247 —— 全都正好是各自的 floor，
        # 而且 WD_97 在 0.65~359.8 之間亂轉（無風時風向標自由擺動）。
        # 這是不折不扣的靜風期，感測器完全正常。
        #
        # 真正的卡值故障會卡在**任意**值上（軸承卡死在當下的讀值）。
        # 所以只把「卡在明顯高於 floor 的值」算作可疑，否則每次靜風都會誤報。
        runs = out[f"{ch}__runlen"].to_numpy()
        above_floor = v > floor + 0.05
        out[f"{ch}__runlen_active"] = np.where(above_floor, runs, 0).astype(np.int32)
        out[f"{ch}__calm"] = ~above_floor

    # 全通道同時凍結 —— 真的 logger 凍結才會這樣
    all_stuck = np.ones(len(df), dtype=bool)
    for ch in WS_CHANNELS + WD_CHANNELS:
        all_stuck &= out[f"{ch}__runlen"].to_numpy() > 1
    out["all_frozen"] = all_stuck

    return out


# --- 10 分鐘彙總 ------------------------------------------------------------


def _shear_alpha(u_lo, u_hi, z_lo, z_hi):
    """冪律剪力指數 alpha: u ∝ z^alpha。

    低風速時比值不穩定，會放大成假訊號，因此設下限 0.5 m/s。
    """
    u_lo = np.where(u_lo < 0.5, np.nan, u_lo)
    u_hi = np.where(u_hi < 0.5, np.nan, u_hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(u_hi / u_lo) / np.log(z_hi / z_lo)


def build_tenmin(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """把一個月的 1 Hz 資料變成 10 分鐘特徵表。"""
    cfg = cfg or load_config()
    fcfg = cfg["features"]
    window = fcfg["window"]

    qc = compute_qc_flags(df, cfg)
    work = df.set_index("TIMESTAMP")
    qc.index = work.index
    grp = work.resample(window)

    feats: dict[str, pd.Series] = {}

    # --- 單通道統計 ---
    for ch in WS_CHANNELS:
        g = grp[ch]
        mean, std = g.mean(), g.std()
        feats[f"{ch}_mean"] = mean
        feats[f"{ch}_std"] = std
        feats[f"{ch}_min"] = g.min()
        feats[f"{ch}_max"] = g.max()
        feats[f"{ch}_ti"] = std / mean.where(mean > 0.5)
        # gust factor：3 秒滾動平均的最大值 / 窗平均
        gust = work[ch].rolling(fcfg["gust_window_s"], min_periods=1).mean()
        feats[f"{ch}_gust"] = gust.resample(window).max() / mean.where(mean > 0.5)
        feats[f"{ch}_n"] = g.count()

    for ch in SCALAR_CHANNELS:
        feats[f"{ch}_mean"] = grp[ch].mean()
        feats[f"{ch}_std"] = grp[ch].std()

    # --- 風向：circular ---
    for ch in WD_CHANNELS:
        feats[f"{ch}_mean"], feats[f"{ch}_std"] = _resample_circ(work[ch], window)

    out = pd.DataFrame(feats)

    # --- QC 計數 ---
    qc_num = qc.astype("float64")
    qc_grp = qc_num.resample(window)
    for ch in WS_CHANNELS:
        out[f"{ch}_stuck_frac"] = qc_grp[f"{ch}__stuck"].mean()
        out[f"{ch}_maxrun"] = qc_grp[f"{ch}__runlen"].max()
        # 排除靜風後的最長固定值 run —— 這才是真正的卡值訊號
        out[f"{ch}_maxrun_active"] = qc_grp[f"{ch}__runlen_active"].max()
        out[f"{ch}_calm_frac"] = qc_grp[f"{ch}__calm"].mean()
        out[f"{ch}_zero_frac"] = qc_grp[f"{ch}__zero"].mean()
        out[f"{ch}_below_floor_frac"] = qc_grp[f"{ch}__below_floor"].mean()
        out[f"{ch}_spike_frac"] = qc_grp[f"{ch}__spike"].mean()
        out[f"{ch}_oor_frac"] = qc_grp[f"{ch}__oor"].mean()
    for ch in WD_CHANNELS:
        out[f"{ch}_stuck_frac"] = qc_grp[f"{ch}__stuck"].mean()
        out[f"{ch}_maxrun"] = qc_grp[f"{ch}__runlen"].max()
    out["all_frozen_frac"] = qc_grp["all_frozen"].mean()

    # --- 跨通道物理特徵（核心訊號）---
    a, b = REDUNDANT_PAIR
    out["pair_diff"] = out[f"{a}_mean"] - out[f"{b}_mean"]
    denom = out[f"{b}_mean"].where(out[f"{b}_mean"] > 0.5)
    out["pair_ratio"] = out[f"{a}_mean"] / denom
    # 窗內 1 Hz 相關係數：對單邊卡值／雜訊暴增極為敏感
    out["pair_corr"] = _resample_corr(work[a], work[b], window)
    out["pair_std_ratio"] = out[f"{a}_std"] / out[f"{b}_std"].where(out[f"{b}_std"] > 1e-3)

    # 剪力指數
    hi = out[[f"{a}_mean", f"{b}_mean"]].mean(axis=1)  # 100 m 取兩支平均
    out["alpha_38_69"] = _shear_alpha(
        out["WS_38W_mean"], out["WS_69W_mean"], HEIGHTS["WS_38W"], HEIGHTS["WS_69W"]
    )
    out["alpha_69_100"] = _shear_alpha(out["WS_69W_mean"], hi, HEIGHTS["WS_69W"], 100.0)
    out["alpha_38_100"] = _shear_alpha(out["WS_38W_mean"], hi, HEIGHTS["WS_38W"], 100.0)
    # 三點剖面自洽性：兩段 alpha 若差很多，代表某一層的讀值不合物理
    out["alpha_resid"] = out["alpha_38_69"] - out["alpha_69_100"]

    # veer：上下兩層風向差
    out["veer"] = circ_diff(out["WD_97_mean"], out["WD_35_mean"])

    # --- 情境欄位（給 Stage 3 分層標準化用）---
    idx = out.index
    out["ts"] = idx
    out["era"] = era_name_for(pd.Series(idx, index=idx))
    out["wd_sector"] = (out[f"{PRIMARY_WD}_mean"] // cfg["normalize"]["wd_sector_deg"]).astype(
        "Int64"
    )
    speed_bins = cfg["normalize"]["speed_bins"]
    out["speed_bin"] = pd.cut(hi, bins=speed_bins, labels=False, include_lowest=True)
    out["month"] = idx.month
    out["hour"] = idx.hour
    out["season"] = out["month"].map(cfg["normalize"]["season_map"])

    # 有效樣本率：整窗是否可用
    expected = pd.Timedelta(window).total_seconds()
    out["valid_frac"] = out[[f"{c}_n" for c in WS_CHANNELS]].min(axis=1) / expected
    out["usable"] = out["valid_frac"] >= fcfg["min_valid_frac"]

    return out.reset_index(drop=True)
