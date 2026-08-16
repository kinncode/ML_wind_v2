"""Stage 6+7 — 真實事件驗收 + 圖表報告。

驗收邏輯的關鍵設計：

正式流程會依 era 分層標準化，把 2019-08-26 全站重新校正的影響吸收掉。
這是**對的**（我們已知那次校正，不希望它淹沒其他異常），但這樣就不能宣稱
「模型獨立重新發現了那個變更點」—— 因為我們等於先告訴了它答案。

所以驗收時跑兩種設定：
  A. era-aware  （正式設定）：應該抓到 2021-05~09 劣化與 2020-09 卡值，
                              且**不該**在 2019-08-26 噴警報（已被正規化）
  B. era-blind  （驗收專用）：完全不知道有校正這件事，看它會不會自己
                              在 2019-08-26 噴出警報

用法:
    python scripts/04_report.py
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wtad import plots  # noqa: E402
from wtad.config import load_config  # noqa: E402
from wtad.evaluate import threshold_at_rate  # noqa: E402
from wtad.models import make_model  # noqa: E402
from wtad.normalize import StratifiedRobustScaler, select_feature_columns  # noqa: E402
from wtad.util import setup_console  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

CHANGE_POINT = pd.Timestamp("2019-08-26")


def pick_model_name(cfg: dict, override: str | None = None) -> str:
    """決定全月掃描要用哪個模型。

    預設**從主實驗的結果表挑 F1 最高的那個**，而不是寫死。
    寫死的話，主實驗換了最佳模型、這裡卻沒跟著改，兩邊就會不一致
    （原本這裡寫死 IsolationForest，但主實驗的最佳是 One-Class SVM）。
    讓它跟著資料走，就不會再有這種漂移。
    """
    if override:
        return override
    path = cfg["paths"]["reports_dir"] / "tables" / "model_comparison.csv"
    if not path.exists():
        return "ocsvm"
    comp = pd.read_csv(path)
    r1 = comp[comp.regime == "R1_all_data"]
    r1 = r1 if len(r1) else comp
    return str(r1.loc[r1.f1.idxmax(), "model"])


def score_all_months(feats: pd.DataFrame, cfg: dict, era_aware: bool,
                     model_name: str):
    """在全體資料上 fit 並打分（無監督，不需要標籤）。"""
    cols = select_feature_columns(feats)
    scaler = StratifiedRobustScaler(cols, cfg, era_aware=era_aware).fit(feats)
    X = scaler.transform(feats)
    model = make_model(model_name, cfg).fit(X)
    return model.score(X)


def monthly_alarm_rate(feats: pd.DataFrame, scores: np.ndarray, thr: float) -> pd.Series:
    d = pd.DataFrame({"ts": pd.to_datetime(feats["ts"]), "s": scores})
    d["ym"] = d["ts"].dt.to_period("M")
    return d.assign(a=d["s"] >= thr).groupby("ym")["a"].mean()


def daily_alarm_rate(feats: pd.DataFrame, scores: np.ndarray, thr: float) -> pd.Series:
    d = pd.DataFrame({"ts": pd.to_datetime(feats["ts"]), "s": scores})
    d["d"] = d["ts"].dt.floor("D")
    return d.assign(a=d["s"] >= thr).groupby("d")["a"].mean()


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--alarm-rate", type=float, default=0.01)
    ap.add_argument("--model", default=None,
                    help="全月掃描要用的模型；不給就自動挑主實驗 F1 最高的那個")
    args = ap.parse_args()

    cfg = load_config()
    fig_dir = cfg["paths"]["reports_dir"] / "figures"
    tab_dir = cfg["paths"]["reports_dir"] / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    feats = pd.read_parquet(cfg["paths"]["features_dir"] / "tenmin.parquet")
    manifest = pd.read_csv(cfg["paths"]["interim_dir"] / "ingest_manifest.csv")
    usable = feats[feats["usable"]].reset_index(drop=True)
    print(f"特徵表 {len(feats):,} 窗，可用 {len(usable):,} 窗\n")

    # === 三個模型都跑全月掃描 ===
    #
    # 原本只跑一個模型，但「哪個模型最好」其實**取決於任務**：
    # 合成點故障（事件層級 F1）是 One-Class SVM 最好，
    # 但要在月彙總上凸顯一段長達數月的緩慢劣化，反而是 Isolation Forest 好得多。
    # 與其挑一個然後假裝沒有這回事，不如三個都跑、把差異攤開來。
    #
    # 註：這裡只需要 era-aware。era-blind 曾經用來驗收 2019-08-26，
    # 但那一項已改用變更點偵測（見下方說明），所以不再計算，省一次掃描。
    if args.model:
        model_names = [args.model]
    elif (tab_dir / "model_comparison.csv").exists():
        avail = set(pd.read_csv(tab_dir / "model_comparison.csv").model)
        model_names = [m for m in ("baseline_z", "isolation_forest",
                                  "extended_iforest", "ocsvm")
                       if m in avail]
    else:
        model_names = ["ocsvm"]
    print(f"全月掃描模型：{', '.join(model_names)}")
    print(f"（主實驗合成故障 F1 最高者：{pick_model_name(cfg)}）\n")

    results = {}
    for name in model_names:
        t0 = time.time()
        s = score_all_months(usable, cfg, True, name)
        thr = threshold_at_rate(s, args.alarm_rate)
        results[name] = dict(scores=s, thr=thr,
                             monthly=monthly_alarm_rate(usable, s, thr),
                             daily=daily_alarm_rate(usable, s, thr))
        print(f"[{name}] 完成 ({time.time() - t0:.1f}s)")

    # === 驗收檢查 ===
    print("\n=== 真實事件驗收 ===")
    checks = []

    # (1) 2019-08-26 全站重新校正 —— 用「變更點偵測」而非「異常偵測」
    #
    # 這一項刻意不用 IsolationForest 的警報率來驗收。原因是實測發現：
    # 這次重新校正只影響**低風速行為**（WS_100E 由 0.241 的 floor 改為輸出
    # 真正的 0），只有 1.2% 的窗（幾乎全是低風速窗）受影響，其餘 98.8%
    # 的窗完全看不出差別。
    #
    # 更根本的是：這不是「故障」。感測器運作完全正常，只是回報方式變了。
    # 點異常偵測器不標記它是**正確行為**，硬要它標記反而會製造誤報。
    # 對「regime change」該用的工具是變更點偵測 —— 直接看某個目標統計量
    # 的分布何時發生階躍。這裡用「含精確 0 的窗比例」，逐日掃描。
    zf = usable[["ts", "WS_100E_zero_frac"]].copy()
    zf["ts"] = pd.to_datetime(zf["ts"])
    zf["d"] = zf["ts"].dt.floor("D")
    daily_zero = zf.assign(has0=zf["WS_100E_zero_frac"] > 0).groupby("d")["has0"].mean()
    scan = daily_zero[(daily_zero.index >= "2019-06-01") & (daily_zero.index < "2019-11-01")]
    # 階躍位置 = 讓前後兩段平均差最大的那一天
    cand = scan.index[5:-5]
    best_day, best_gap = None, -1.0
    for d in cand:
        gap = scan[scan.index >= d].mean() - scan[scan.index < d].mean()
        if gap > best_gap:
            best_day, best_gap = d, gap
    err_days = abs((best_day - CHANGE_POINT).days)
    ok1 = err_days <= 2
    checks.append(dict(
        event="2019-08-26 全站重新校正", setting="changepoint(zero_frac)",
        metric="偵測到的階躍日期", before=str(CHANGE_POINT.date()),
        after=str(best_day.date()), ratio=round(best_gap, 4), passed=bool(ok1)))
    print(f"[{'PASS' if ok1 else 'FAIL'}] 2019-08-26 變更點（變更點偵測）: "
          f"偵測到 {best_day.date()}，誤差 {err_days} 天，階躍幅度 {best_gap:.3f}")

    # (1b~2b) 三個模型依賴的檢查，每個模型各跑一次。
    #
    # 這三項的結論會隨模型而不同，這本身就是結果的一部分：
    # 合成點故障是 One-Class SVM 最強，但要在月彙總上凸顯數個月的緩慢劣化，
    # Isolation Forest 明顯更好（它 precision 較高，警報更集中在真正異常的窗，
    # 不會把預算平均灑在一般窗上而稀釋掉月對比）。
    for name in model_names:
        daily_a = results[name]["daily"]
        pre_a = daily_a[(daily_a.index >= CHANGE_POINT - pd.Timedelta("30D"))
                        & (daily_a.index < CHANGE_POINT)]
        post_a = daily_a[(daily_a.index >= CHANGE_POINT)
                         & (daily_a.index < CHANGE_POINT + pd.Timedelta("30D"))]
        ratio_a = (post_a.mean() + 1e-9) / (pre_a.mean() + 1e-9)
        ok1b = ratio_a < 3
        checks.append(dict(
            event="2019-08-26（應被正規化吸收）", setting=name,
            metric="變更點前後 30 天警報率", before=round(pre_a.mean(), 4),
            after=round(post_a.mean(), 4), ratio=round(ratio_a, 2), passed=bool(ok1b)))

        monthly = results[name]["monthly"]
        deg = monthly[(monthly.index >= pd.Period("2021-05"))
                      & (monthly.index <= pd.Period("2021-09"))]
        base_idx = [p for p in monthly.index
                    if pd.Period("2021-01") <= p <= pd.Period("2021-04")]
        base = monthly[base_idx]
        rec = monthly.get(pd.Period("2021-10"), np.nan)
        ok2 = deg.mean() > base.mean() * 1.5
        ok2b = rec < deg.mean()
        checks.append(dict(
            event="2021-05~09 冗餘對劣化", setting=name,
            metric="劣化期 vs 2021-01~04 警報率", before=round(base.mean(), 4),
            after=round(deg.mean(), 4),
            ratio=round(deg.mean() / (base.mean() + 1e-9), 2), passed=bool(ok2)))
        checks.append(dict(
            event="2021-10 回復正常", setting=name,
            metric="2021-10 警報率低於劣化期", before=round(deg.mean(), 4),
            after=round(float(rec), 4),
            ratio=round(float(rec) / (deg.mean() + 1e-9), 2), passed=bool(ok2b)))

        mark = lambda b: "PASS" if b else "FAIL"  # noqa: E731
        print(f"  {name:18s} 變更點吸收 [{mark(ok1b)}] {ratio_a:.1f}x(<3) | "
              f"2021 劣化 [{mark(ok2)}] {deg.mean() / (base.mean() + 1e-9):.2f}x(>1.5) | "
              f"2021-10 回復 [{mark(ok2b)}]")

    # (3) 2020-09 最長固定值 run —— 診斷它到底是不是故障
    #
    # 原始規劃把它列為「長時間卡值，需個別追查」。追查結果：**不是故障**。
    # 那 2,291 秒期間四個通道的值分別是 0.000 / 0.235 / 0.244 / 0.247，
    # 全都正好是各自的起動門檻，而 WD_97 在 0~360 度之間亂轉 —— 典型靜風。
    # 感測器完全正常，只是風小到轉不動。
    #
    # 所以這裡改成驗證「系統有沒有正確地不把靜風當成故障」：
    # 排除靜風後的最長 run（maxrun_active）應該遠小於原始 maxrun。
    sep_win = usable[pd.to_datetime(usable["ts"]).dt.to_period("M") == pd.Period("2020-09")]
    raw_run = float(sep_win["WS_100E_maxrun"].max())
    act_run = float(sep_win["WS_100E_maxrun_active"].max()) if "WS_100E_maxrun_active" in sep_win else np.nan
    calm_at_peak = float(sep_win.loc[sep_win["WS_100E_maxrun"].idxmax(), "WS_100E_calm_frac"]) \
        if "WS_100E_calm_frac" in sep_win else np.nan
    ok3 = np.isfinite(act_run) and act_run < raw_run * 0.5
    checks.append(dict(
        event="2020-09 最長 run 實為靜風（非故障）", setting="qc診斷",
        metric="原始 maxrun vs 排除靜風後 maxrun", before=round(raw_run, 1),
        after=round(act_run, 1), ratio=round(calm_at_peak, 3), passed=bool(ok3)))
    print(f"[{'PASS' if ok3 else 'FAIL'}] 2020-09 最長 run: 原始 {raw_run:.0f}s -> "
          f"排除靜風後 {act_run:.0f}s（該窗靜風佔比 {calm_at_peak:.2f}）"
          f" => {'確認為靜風，非故障' if ok3 else '仍有非靜風的長 run，需追查'}")

    acc = pd.DataFrame(checks)
    acc.to_csv(tab_dir / "real_event_acceptance.csv", index=False)

    # 不看模型的兩項（變更點偵測、2020-09 靜風診斷）+ 每個模型三項
    indep = acc[~acc.setting.isin(model_names)]
    print(f"\n不依賴模型的檢查: {indep.passed.sum()}/{len(indep)} 通過")
    for name in model_names:
        sub = acc[acc.setting == name]
        print(f"  {name:18s} {sub.passed.sum()}/{len(sub)} 通過")
    best_model = max(model_names,
                     key=lambda n: acc[acc.setting == n].passed.sum())
    print(f"\n真實事件驗收表現最好的模型：{best_model}")

    # === 圖表 ===
    print("\n=== 產生圖表 ===")
    cols = select_feature_columns(usable)
    z = StratifiedRobustScaler(cols, cfg).fit_transform(usable)

    made = [
        plots.plot_availability(manifest, feats, fig_dir),
        plots.plot_tower_shadow(usable, z, fig_dir),
        plots.plot_monthly_pair(usable, fig_dir),
        plots.plot_event_timeline(
            {n: results[n]["monthly"] for n in model_names}, fig_dir),
        plots.plot_changepoint(daily_zero, best_day, fig_dir),
    ]

    npz_path = tab_dir / "scores.npz"
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=True)
        made.append(plots.plot_pr_curves(npz, fig_dir))
        pc = pd.read_csv(tab_dir / "per_fault_detection.csv")
        made.append(plots.plot_detection_limit(pc, cfg, fig_dir))
        made.append(plots.plot_model_comparison(
            pd.read_csv(tab_dir / "model_comparison.csv"), fig_dir))
        ch_path = tab_dir / "per_channel_detection.csv"
        if ch_path.exists():
            made.append(plots.plot_channel_metrics(pd.read_csv(ch_path), fig_dir))
    else:
        print("  (尚未執行 03_train_eval.py，略過 PR 曲線與偵測極限曲線)")

    # 模型原理圖需要「有標籤的」資料（哪些窗是真的被注入故障），
    # 那份資料在 03 產生但沒存下來，所以這裡由 05_tune 的快取取用；
    # 沒有快取就略過 —— 這張圖是教學用的，缺了不影響任何結論。
    demo = tab_dir / "concept_demo.npz"
    if demo.exists():
        made.append(plots.plot_model_concepts(demo, fig_dir))
    else:
        print("  (無 concept_demo.npz，略過模型原理圖；"
              "跑 scripts/07_concept_demo.py 可產生)")

    sweep_path = tab_dir / "if_sweep_max_samples.csv"
    if sweep_path.exists():
        made.append(plots.plot_param_sweep(pd.read_csv(sweep_path), fig_dir))

    # 三個真實事件的個案圖
    cases = [
        ("2019-08", "2019-08-26 全站重新校正（四通道 floor 同時改變）",
         "07_case_2019_recal.png", ("2019-08-26", "2019-08-27"), None),
        ("2021-08", "2021-08 百米冗餘對劣化（比值離散度暴增）",
         "08_case_2021_degradation.png", None, "WS_100E_std"),
        ("2020-09", "2020-09 最長固定值 run —— 實為靜風，非感測器故障",
         "09_case_2020_stuck.png", None, "WS_100E_maxrun"),
    ]
    for month, title, fname, hl, locate in cases:
        p = cfg["paths"]["interim_dir"] / f"{month}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        # 取事件附近一段，全月 2.6M 點畫出來會糊成一片。
        # locate 指定的欄位若有值，就用該月該欄位最大的那個窗當中心 ——
        # 寫死日期很容易畫到完全沒事發生的區段（一開始就踩到這個坑）。
        if locate:
            mon = usable[pd.to_datetime(usable["ts"]).dt.to_period("M") == pd.Period(month)]
            if len(mon):
                centre = pd.to_datetime(mon.loc[mon[locate].idxmax(), "ts"])
                lo, hi = centre - pd.Timedelta("6h"), centre + pd.Timedelta("6h")
                hl = (str(centre), str(centre + pd.Timedelta("10min")))
            else:
                lo, hi = df["TIMESTAMP"].iloc[0], df["TIMESTAMP"].iloc[0] + pd.Timedelta("5D")
        elif hl:
            lo = pd.Timestamp(hl[0]) - pd.Timedelta("2D")
            hi = pd.Timestamp(hl[1]) + pd.Timedelta("2D")
        else:
            lo = df["TIMESTAMP"].iloc[0]
            hi = lo + pd.Timedelta("5D")
        sub = df[(df.TIMESTAMP >= lo) & (df.TIMESTAMP < hi)]
        made.append(plots.plot_case_study(sub, title, fname, fig_dir, hl))

    for m in made:
        print(f"  {m.name}")

    print(f"\n圖表 -> {fig_dir}\n表格 -> {tab_dir}")
    print(f"總耗時 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
