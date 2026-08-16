"""Stage 5 — 合成故障注入。

因為真實資料沒有標籤，唯一能「量化」模型好壞的辦法，就是在**確認乾淨的
時段**人工加入已知的故障，看模型抓不抓得到。

只做 3 類故障，而且每一類都刻意對應一個我在真實資料中已驗證的事件，
這樣「合成驗證 -> 真實驗收」可以一一對照：

  卡值凍結 (stuck) -> 2020-09 四通道 ~2,200~2,300 秒的最長固定值 run
  增益漂移 (drift) -> 2019-08-26 全站重新校正（四通道 floor 同時改變）
  雜訊放大 (noise) -> 2021-05~09 百米冗餘對劣化
                      （1 Hz E/W 比值 sd 由 0.028 漲到 0.085，2021-10 回復）

**注入的是 1 Hz 訊號，不是特徵。** 這點很重要：如果直接去改 10 分鐘特徵，
等於偷偷告訴模型「答案在這幾欄」，評估就沒有意義了。實際做法是改 1 Hz
序列後重算特徵，讓故障自然傳播到所有相關特徵上（例如卡值會同時影響
std、TI、maxrun、pair_corr）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import WS_CHANNELS, load_config

FAULT_TYPES = ("stuck", "drift", "noise")


@dataclass
class Episode:
    """一次注入：在哪個通道、哪段時間、哪種故障、多嚴重。"""

    channel: str
    start: pd.Timestamp
    end: pd.Timestamp
    fault: str
    severity: float
    severity_level: int  # 0=輕 1=中 2=重


def _apply_stuck(v: np.ndarray, sl: slice, rng, severity: float) -> np.ndarray:
    """卡值：整段固定在故障開始那一刻的讀值。

    這是感測器最常見的故障之一（軸承卡死、通訊凍結）。
    """
    v = v.copy()
    v[sl] = v[sl.start]
    return v


def _apply_drift(v: np.ndarray, sl: slice, rng, severity: float) -> np.ndarray:
    """增益漂移：乘性 ramp，讀值從 1.0 慢慢偏到 (1 + severity)。

    模擬校正跑掉、積污、老化 —— 這類故障最難抓，因為任何單一時刻看起來
    都很正常，只有跟冗餘通道比較才看得出來。
    """
    v = v.copy()
    n = sl.stop - sl.start
    ramp = np.linspace(0.0, severity, n)
    v[sl] = v[sl] * (1.0 + ramp)
    return v


def _apply_noise(v: np.ndarray, sl: slice, rng, severity: float) -> np.ndarray:
    """雜訊放大：疊加高斯雜訊，標準差為該段原始 std 的 (severity - 1) 倍。

    模擬接觸不良、軸承磨損。平均值幾乎不變，所以只看 mean 的方法抓不到，
    必須靠 std / TI / 冗餘對相關係數。
    """
    v = v.copy()
    seg = v[sl]
    base = np.nanstd(seg)
    if not np.isfinite(base) or base <= 0:
        base = 0.1
    v[sl] = seg + rng.normal(0.0, base * (severity - 1.0), size=len(seg))
    return np.clip(v, 0.0, None)  # 風速不能為負


_APPLY = {"stuck": _apply_stuck, "drift": _apply_drift, "noise": _apply_noise}


def plan_episodes(
    ts_index: pd.DatetimeIndex, cfg: dict | None = None, seed: int | None = None
) -> list[Episode]:
    """規劃注入清單：每個 (故障類型 x 嚴重度) 隨機挑若干段。

    起訖與通道都隨機，但固定亂數種子，確保結果可重現。
    """
    cfg = cfg or load_config()
    ic = cfg["inject"]
    rng = np.random.default_rng(seed if seed is not None else ic["seed"])

    win_s = pd.Timedelta(cfg["features"]["window"]).total_seconds()
    lo_w, hi_w = ic["episode_len_windows"]
    t0, t1 = ts_index.min(), ts_index.max()
    total_s = (t1 - t0).total_seconds()

    episodes: list[Episode] = []
    for fault in FAULT_TYPES:
        for level, sev in enumerate(ic["severities"][fault]):
            for _ in range(ic["n_episodes_per_cell"]):
                # 最多重試幾次以避開跨月的區段（見下方說明）
                for _attempt in range(20):
                    if fault == "stuck":
                        # 卡值的嚴重度就是持續長度本身（見 config 註解）
                        n_win = int(sev)
                    else:
                        n_win = int(rng.integers(lo_w, hi_w + 1))
                    dur_s = n_win * win_s
                    # 對齊到 10 分鐘邊界，讓故障區間與特徵窗一致
                    max_start = total_s - dur_s
                    if max_start <= 0:
                        break
                    off = float(rng.uniform(0, max_start))
                    start = (t0 + pd.Timedelta(seconds=off)).floor(cfg["features"]["window"])
                    end = start + pd.Timedelta(seconds=dur_s)
                    # 1 Hz 資料是按月分檔串流處理的，若一段故障跨越月界，
                    # 它會被切成兩半分別套用（卡值的凍結值、漂移的 ramp 起點
                    # 都會在月初重設），變成兩個不完整的事件。直接避開跨月，
                    # 讓每段故障都是完整且語意乾淨的單一事件。
                    if start.to_period("M") == (end - pd.Timedelta("1s")).to_period("M"):
                        break
                else:
                    continue
                if max_start <= 0:
                    continue
                episodes.append(
                    Episode(
                        channel=str(rng.choice(WS_CHANNELS)),
                        start=start,
                        end=end,
                        fault=fault,
                        severity=float(sev),
                        severity_level=level,
                    )
                )
    return episodes


def inject_stuck_duration(ep: Episode, rng) -> float:
    """卡值沒有「幅度」可調，嚴重度改由持續長度表現。"""
    return ep.severity


def apply_episodes(
    df_1hz: pd.DataFrame, episodes: list[Episode], cfg: dict | None = None, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """把故障套用到 1 Hz 資料上。

    回傳 (被污染的 1 Hz 資料, 標籤表)。標籤表記錄每段故障的真實起訖，
    供事件層級評估使用。
    """
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    out = df_1hz.copy()
    ts = out["TIMESTAMP"].to_numpy()

    labels = []
    for ep in episodes:
        i0 = int(np.searchsorted(ts, np.datetime64(ep.start), side="left"))
        i1 = int(np.searchsorted(ts, np.datetime64(ep.end), side="left"))
        if i1 - i0 < 60:  # 太短就跳過（不足一分鐘無法形成有意義的窗特徵）
            continue
        sl = slice(i0, i1)
        v = out[ep.channel].to_numpy(dtype="float64")
        out[ep.channel] = _APPLY[ep.fault](v, sl, rng, ep.severity).astype("float32")
        labels.append(
            dict(
                channel=ep.channel,
                start=ep.start,
                end=ep.end,
                fault=ep.fault,
                severity=ep.severity,
                severity_level=ep.severity_level,
                n_seconds=i1 - i0,
            )
        )

    return out, pd.DataFrame(labels)


def label_windows(
    ts_windows: pd.Series, labels: pd.DataFrame, cfg: dict | None = None
) -> pd.DataFrame:
    """把故障區間轉成每個 10 分鐘窗的標籤。

    回傳與 ts_windows 等長的表：is_fault（該窗是否落在任何故障內）、
    fault_type、severity_level、episode_id。
    """
    cfg = cfg or load_config()
    win = pd.Timedelta(cfg["features"]["window"])
    n = len(ts_windows)
    out = pd.DataFrame(
        {
            "is_fault": np.zeros(n, dtype=bool),
            "fault_type": pd.Series(["none"] * n, dtype="object"),
            "channel": pd.Series(["none"] * n, dtype="object"),
            "severity_level": np.full(n, -1, dtype=int),
            "episode_id": np.full(n, -1, dtype=int),
        },
        index=ts_windows.index,
    )
    if labels.empty:
        return out

    tsv = pd.to_datetime(ts_windows).to_numpy()
    for eid, row in labels.reset_index(drop=True).iterrows():
        # 窗與故障區間有重疊即算受影響
        mask = (tsv < np.datetime64(row["end"])) & (
            tsv + np.timedelta64(win) > np.datetime64(row["start"])
        )
        out.loc[mask, "is_fault"] = True
        out.loc[mask, "fault_type"] = row["fault"]
        out.loc[mask, "channel"] = row["channel"]
        out.loc[mask, "severity_level"] = int(row["severity_level"])
        out.loc[mask, "episode_id"] = eid
    return out
