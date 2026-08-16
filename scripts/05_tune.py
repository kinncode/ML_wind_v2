"""Stage 4b — Isolation Forest 調參掃描。

把 config.yaml 裡 models.isolation_forest 的任一參數掃過一組候選值，
其餘參數維持 config 設定，輸出比較表與曲線圖。

為什麼需要這支：sklearn 的 IsolationForest 預設 max_samples=256，在這個
問題上明顯不夠 —— 我們有 78 個特徵，而單通道故障的訊號常常只集中在
一兩欄，淺樹大多數切不到那一欄。不掃過一次就直接說「IF 表現不好」
是不公平的比較。

用法:
    python scripts/05_tune.py                                  # 掃 max_samples
    python scripts/05_tune.py --param max_features --values 0.3 0.5 0.7 1.0
    python scripts/05_tune.py --param n_estimators --values 100 300 600
"""
from __future__ import annotations

import argparse
import ast
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wtad import plots  # noqa: E402
from wtad.config import load_config  # noqa: E402
from wtad.evaluate import evaluate_scores  # noqa: E402
from wtad.models import make_model  # noqa: E402
from wtad.normalize import StratifiedRobustScaler, select_feature_columns  # noqa: E402
from wtad.util import setup_console  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

DEFAULT_VALUES = {
    "max_samples": [256, 1024, 4096, 16384, 65536],
    "max_features": [0.2, 0.4, 0.6, 0.8, 1.0],
    "n_estimators": [50, 100, 300, 600],
    # Extended IF 專屬：法向量的非零座標數 = extension_level + 1
    # 0 等同標準 IF，77 (=d-1) 為完全延伸
    "extension_level": [0, 2, 8, 32, 77],
}


def _coerce(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", default="max_samples", help="要掃描的參數名")
    ap.add_argument("--values", nargs="*", help="候選值（不給就用內建預設）")
    ap.add_argument("--alarm-rate", type=float, default=0.01)
    ap.add_argument(
        "--seed-noise", action="store_true",
        help="不掃參數，改成固定所有參數只換 random_state，量出「什麼都沒改」時"
             "指標本身的擺動幅度。沒有這條基準線，就無法判斷掃描出來的差異"
             "到底是真的還是雜訊。")
    args = ap.parse_args()

    if args.seed_noise:
        args.param = "random_state"
        values = [_coerce(v) for v in args.values] if args.values else [0, 1, 7, 42, 123]
    else:
        values = ([_coerce(v) for v in args.values] if args.values
                  else DEFAULT_VALUES.get(args.param))
    if not values:
        print(f"參數 {args.param} 沒有內建候選值，請用 --values 指定", file=sys.stderr)
        return 1

    cfg = load_config()
    out_dir = cfg["paths"]["reports_dir"] / "tables"
    fig_dir = cfg["paths"]["reports_dir"] / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 重用 03 的污染資料集建構流程，確保和主實驗完全一致
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "s3", Path(__file__).resolve().parent / "03_train_eval.py")
    s3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s3)

    ctf, labels = s3.build_contaminated_features(cfg)
    keep = ctf["usable"].to_numpy()
    ctf = ctf[keep].reset_index(drop=True)
    labels = labels[keep].reset_index(drop=True)

    all_feats = pd.read_parquet(cfg["paths"]["features_dir"] / "tenmin.parquet")
    train = all_feats[all_feats["usable"]].reset_index(drop=True)

    cols = select_feature_columns(ctf)
    scaler = StratifiedRobustScaler(cols, cfg).fit(train)
    Xtr, Xte = scaler.transform(train), scaler.transform(ctf)
    print(f"\n訓練 {len(Xtr):,} 窗，評估 {len(Xte):,} 窗，特徵 {len(cols)} 個")
    print(f"掃描參數 {args.param}: {values}\n")

    rows = []
    print(f'{args.param:>14s} {"PR-AUC":>8s} {"F1":>7s} {"recall":>7s} '
          f'{"prec":>7s} {"stuck_R":>8s} {"fit_s":>6s}')
    for v in values:
        t0 = time.time()
        model = make_model(args.model, cfg, **{args.param: v}).fit(Xtr)
        scores = model.score(Xte)
        fit_s = time.time() - t0
        res = evaluate_scores(scores, labels, args.alarm_rate, cfg)
        pc = res["per_cell"]
        stuck_r = pc[pc.fault_type == "stuck"]["recall"].mean() if len(pc) else np.nan
        rows.append(dict(**{args.param: v}, pr_auc=res["pr_auc"], f1=res["f1"],
                         recall=res["recall"], precision=res["precision"],
                         stuck_recall=stuck_r, fit_seconds=round(fit_s, 1)))
        print(f"{str(v):>14s} {res['pr_auc']:8.3f} {res['f1']:7.3f} "
              f"{res['recall']:7.3f} {res['precision']:7.3f} {stuck_r:8.3f} {fit_s:6.1f}")

    sweep = pd.DataFrame(rows)
    name = "if_seed_noise" if args.seed_noise else f"if_sweep_{args.param}"
    csv_path = out_dir / f"{name}.csv"
    sweep.to_csv(csv_path, index=False)

    if args.seed_noise:
        print("\n什麼參數都沒改、只換 random_state 造成的擺動：")
        for col in ("pr_auc", "f1", "stuck_recall"):
            print(f"  {col:14s} {sweep[col].min():.3f} ~ {sweep[col].max():.3f}"
                  f"  (sd {sweep[col].std():.3f})")
        print("\n下次掃描參數時，差異若沒超過這個範圍就不算真的效果。")
    else:
        noise_path = out_dir / "if_seed_noise.csv"
        noise = pd.read_csv(noise_path) if noise_path.exists() else None
        p = plots.plot_param_sweep(sweep, fig_dir, args.param, noise)
        print(f"\n圖表 -> {p}")
        real = True
        if noise is None:
            print("  (提示：先跑 --seed-noise 才能在圖上畫出雜訊基準帶)")
        else:
            for col in ("pr_auc", "f1"):
                rng = sweep[col].max() - sweep[col].min()
                nz = noise[col].max() - noise[col].min()
                ok = rng > nz
                if col == "pr_auc":
                    real = ok
                print(f"  {col:8s} 掃描變動 {rng:.3f} vs 雜訊範圍 {nz:.3f} -> "
                      f"{'超出雜訊，是真的效果' if ok else '落在雜訊內，不算真效果'}")
        best = sweep.loc[sweep["pr_auc"].idxmax()]
        if real:
            print(f"\n最佳 {args.param} = {best[args.param]} (PR-AUC {best['pr_auc']:.3f})")
        else:
            # 這時候挑「分數最高」等於在挑雜訊，該挑的是最便宜的
            cheap = sweep.loc[sweep["fit_seconds"].idxmin()]
            print(f"\n{args.param} 在這個範圍內對結果沒有可測量的影響 —— "
                  f"分數最高的 {best[args.param]} 只是隨機波動。")
            print(f"既然買不到準確度，就挑最便宜的：{cheap[args.param]} "
                  f"（{cheap['fit_seconds']:.1f}s vs {sweep['fit_seconds'].max():.1f}s）")
    print(f"表格 -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
