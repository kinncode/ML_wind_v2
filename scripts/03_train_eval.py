"""Stage 4+5 — 主實驗：合成故障注入 + 三個模型 x 兩種訓練策略。

流程：
  1. 在乾淨參考期的 1 Hz 資料上注入 3 類故障 x 3 種嚴重度
  2. 重算 10 分鐘特徵（注入的是 1 Hz 訊號，讓故障自然傳播到所有特徵）
  3. 依情境分層標準化（參數只從訓練集估計）
  4. 三個模型各自打分，做事件層級評估
  5. 兩種訓練策略比較：R1 全部資料 / R2 只用乾淨期

用法:
    python scripts/03_train_eval.py
    python scripts/03_train_eval.py --alarm-rate 0.02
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

from wtad.config import load_config  # noqa: E402
from wtad.evaluate import evaluate_scores  # noqa: E402
from wtad.features import build_tenmin  # noqa: E402
from wtad.inject import apply_episodes, label_windows, plan_episodes  # noqa: E402
from wtad.models import build_models, exact_ocsvm_sanity_check  # noqa: E402
from wtad.normalize import StratifiedRobustScaler, select_feature_columns  # noqa: E402
from wtad.util import setup_console  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)


def build_contaminated_features(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在乾淨期注入故障，重算特徵，回傳 (特徵表, 窗標籤)。

    關鍵：注入在 1 Hz 層級，然後**重算**特徵。若直接改 10 分鐘特徵，等於
    偷偷告訴模型答案在哪幾欄，評估就失去意義。

    採逐月串流：整段乾淨期的 1 Hz 一次載入約 3 GB，加上注入時的複本會到
    6 GB 以上，這台機器只有 16 GB 且要跟其他步驟共用。逐月處理峰值僅約
    0.2 GB，而且 plan_episodes 已保證每段故障不跨月，語意完全等價。
    """
    in_dir = cfg["paths"]["interim_dir"]
    cp = cfg["clean_period"]
    months = [
        p for p in sorted(in_dir.glob("*.parquet"))
        if cp["start"][:7] <= p.stem < cp["end"][:7]
    ]
    print(f"乾淨參考期: {cp['start'][:7]} ~ {cp['end'][:7]}  ({len(months)} 個月)")

    t0 = pd.Timestamp(cp["start"])
    t1 = pd.Timestamp(cp["end"])
    episodes = plan_episodes(pd.DatetimeIndex([t0, t1]), cfg)

    feat_parts, label_parts = [], []
    for path in months:
        raw = pd.read_parquet(path).sort_values("TIMESTAMP").reset_index(drop=True)
        if raw.empty:
            continue
        m0, m1 = raw["TIMESTAMP"].iloc[0], raw["TIMESTAMP"].iloc[-1]
        mine = [e for e in episodes if e.start >= m0 and e.start <= m1]
        contaminated, labels = apply_episodes(raw, mine, cfg)
        feat_parts.append(build_tenmin(contaminated, cfg))
        if not labels.empty:
            label_parts.append(labels)
        del raw, contaminated

    feats = pd.concat(feat_parts, ignore_index=True).sort_values("ts").reset_index(drop=True)
    labels = (
        pd.concat(label_parts, ignore_index=True)
        if label_parts else pd.DataFrame(columns=["channel", "start", "end", "fault"])
    )
    print(f"注入 {len(labels)} 段故障 "
          f"({labels.groupby('fault')['fault'].size().to_dict()})")

    win_labels = label_windows(feats["ts"], labels, cfg).reset_index(drop=True)
    print(f"污染後特徵表: {len(feats):,} 窗，其中 {win_labels['is_fault'].sum():,} 窗含故障")
    return feats, win_labels


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--alarm-rate", type=float, default=0.01,
                    help="警報預算：允許多少比例的窗被標為異常")
    ap.add_argument("--skip-sanity", action="store_true",
                    help="略過精確 OCSVM 的 sanity check")
    args = ap.parse_args()

    cfg = load_config()
    out_dir = cfg["paths"]["reports_dir"] / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # --- 全體特徵表（供 R1 訓練與真實事件驗收）---
    all_feats = pd.read_parquet(cfg["paths"]["features_dir"] / "tenmin.parquet")
    print(f"全體特徵表: {len(all_feats):,} 窗\n")

    # --- 污染資料集 ---
    ctf, labels = build_contaminated_features(cfg)
    usable = ctf["usable"].to_numpy()
    print(f"可用窗: {usable.sum():,} / {len(ctf):,}\n")
    ctf_u = ctf[usable].reset_index(drop=True)
    labels_u = labels[usable].reset_index(drop=True)

    feat_cols = select_feature_columns(ctf_u)
    print(f"模型輸入特徵: {len(feat_cols)} 個\n")

    # --- 兩種訓練策略 ---
    # R1: 用全部 66 個月訓練（IF/OCSVM 假設異常是少數）
    # R2: 只用乾淨期訓練（學正常長什麼樣）
    #
    # 注意兩者的訓練集都不含被注入故障的那份資料 —— 我們是拿「乾淨版本」
    # 去 fit，再對「污染版本」打分。這樣才沒有洩漏。
    all_usable = all_feats[all_feats["usable"]].reset_index(drop=True)
    cp = cfg["clean_period"]
    clean_mask = (all_usable["ts"] >= cp["start"]) & (all_usable["ts"] < cp["end"])
    regimes = {
        "R1_all_data": all_usable,
        "R2_clean_only": all_usable[clean_mask].reset_index(drop=True),
    }

    rows = []
    per_cell_rows = []
    per_channel_rows = []
    score_store: dict[str, np.ndarray] = {}

    for reg_name, train_df in regimes.items():
        print(f"=== 訓練策略 {reg_name}: {len(train_df):,} 窗 ===")
        scaler = StratifiedRobustScaler(feat_cols, cfg).fit(train_df)
        Xtr = scaler.transform(train_df)
        Xte = scaler.transform(ctf_u)

        for model in build_models(cfg):
            t0 = time.time()
            model.fit(Xtr)
            scores = model.score(Xte)
            fit_s = time.time() - t0

            res = evaluate_scores(scores, labels_u, args.alarm_rate, cfg)
            key = f"{reg_name}|{model.name}"
            score_store[key] = scores

            rows.append(dict(
                regime=reg_name, model=model.name,
                precision=res["precision"], recall=res["recall"], f1=res["f1"],
                pr_auc=res["pr_auc"],
                mean_delay_windows=res["mean_delay_windows"],
                false_alarm_rate=res["false_alarm_rate"],
                n_true_events=res["n_true"], n_pred_events=res["n_pred"],
                fit_seconds=round(fit_s, 1),
            ))
            pc = res["per_cell"].copy()
            pc["regime"] = reg_name
            pc["model"] = model.name
            per_cell_rows.append(pc)
            if "per_channel" in res:
                ch = res["per_channel"].copy()
                ch["regime"] = reg_name
                ch["model"] = model.name
                per_channel_rows.append(ch)

            print(f"  {model.name:18s} P={res['precision']:.3f} R={res['recall']:.3f} "
                  f"F1={res['f1']:.3f} PR-AUC={res['pr_auc']:.3f} "
                  f"延遲={res['mean_delay_windows']:.1f}窗 "
                  f"誤報={res['false_alarm_rate']:.4f}  ({fit_s:.1f}s)")
        print()

    comparison = pd.DataFrame(rows)
    per_cell = pd.concat(per_cell_rows, ignore_index=True)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    per_cell.to_csv(out_dir / "per_fault_detection.csv", index=False)
    if per_channel_rows:
        per_ch = pd.concat(per_channel_rows, ignore_index=True)
        per_ch.to_csv(out_dir / "per_channel_detection.csv", index=False)
        best = per_ch[per_ch.model == "ocsvm"]
        print("=== 分通道 recall（ocsvm）：檢驗「有無冗餘夥伴」的影響 ===")
        print(best.pivot_table(index="channel", columns="fault_type",
                               values="recall").round(3).to_string())
        print()

    # 保存分數供繪圖使用
    np.savez_compressed(
        out_dir / "scores.npz",
        labels=labels_u["is_fault"].to_numpy(),
        fault_type=labels_u["fault_type"].to_numpy().astype(str),
        severity_level=labels_u["severity_level"].to_numpy(),
        **score_store,
    )

    # --- OCSVM 近似的 sanity check ---
    if not args.skip_sanity:
        print("=== OCSVM 近似 sanity check ===")
        scaler = StratifiedRobustScaler(feat_cols, cfg).fit(regimes["R2_clean_only"])
        chk = exact_ocsvm_sanity_check(
            scaler.transform(regimes["R2_clean_only"]), scaler.transform(ctf_u), cfg
        )
        print(f"  精確 RBF OCSVM (n={chk['n_train']:,}) vs Nystroem 近似: "
              f"Spearman rho = {chk['spearman_rho']:.3f}")
        pd.DataFrame([chk]).to_csv(out_dir / "ocsvm_sanity_check.csv", index=False)

    print(f"\n=== 模型比較 ===\n{comparison.to_string(index=False)}")
    print(f"\n結果已寫入 {out_dir}")
    print(f"總耗時 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
