"""Stage 4c — Extended IF 的優勢在什麼條件下才出現？

主實驗顯示 EIF 贏標準 IF 很多（F1 0.378 -> 0.524），但在 2D 原理圖上兩者
幾乎一樣。原因推測是「斜切要有斜向結構才有用」，這支腳本把它量出來。

實驗設計的關鍵：**兩邊都用同一份 EIF 實作**，只改 extension_level
  extension_level = 0      -> 法向量只有 1 個非零座標 = 軸平行 = 標準 IF
  extension_level = d - 1  -> 全部非零 = 完全斜切 = Extended IF
這樣唯一的變因就是切分方向，不會混入不同實作的差異
（拿 sklearn 的 IF 跟自己寫的 EIF 比，差異可能來自實作而非演算法）。

用法:
    python scripts/07_eif_advantage.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wtad import plots  # noqa: E402
from wtad.config import load_config  # noqa: E402
from wtad.eif import ExtendedIsolationForest  # noqa: E402
from wtad.util import setup_console  # noqa: E402

warnings.filterwarnings("ignore")

N_SUB = 20000       # 子樣本數；這是條件掃描，不需要全量
N_TREES = 100
MAX_SAMPLES = 4096
SEEDS = (0, 1, 2)   # 每個設定重複幾次，用來估雜訊


def pr_auc(scores: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, scores))


def run_one(X: np.ndarray, y: np.ndarray, ex: int, seed: int) -> float:
    m = ExtendedIsolationForest(n_estimators=N_TREES, max_samples=MAX_SAMPLES,
                                extension_level=ex, random_state=seed).fit(X)
    return pr_auc(m.score(X), y)


def main() -> int:
    setup_console()
    cfg = load_config()
    tab = cfg["paths"]["reports_dir"] / "tables"
    figs = cfg["paths"]["reports_dir"] / "figures"
    demo = tab / "concept_demo.npz"
    if not demo.exists():
        print("找不到 concept_demo.npz，請先跑產生它的步驟", file=sys.stderr)
        return 1

    d = np.load(demo, allow_pickle=True)
    Z, cols, y_all = d["Z"], list(d["cols"]), d["y"].astype(bool)
    A = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    # 標準化到同尺度，否則相關性掃描會被量綱主導
    A = (A - A.mean(0)) / (A.std(0) + 1e-9)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(A), size=min(N_SUB, len(A)), replace=False)
    A, y = A[idx], y_all[idx]
    print(f"子樣本 {len(A):,} 窗（故障 {y.sum():,}），特徵 {A.shape[1]}\n")

    C = np.corrcoef(A, rowvar=False)
    C = np.nan_to_num(C)

    # ---------- 實驗 A：優勢 vs 兩軸相關性 ----------
    print("=== 實驗 A：2D，優勢 vs 特徵相關性 ===")
    iu = np.triu_indices(len(cols), 1)
    r = np.abs(C[iu])
    rows_a = []
    # 在 |r| 的各個區間各挑一對真實特徵
    for lo, hi in [(0.0, 0.1), (0.2, 0.3), (0.4, 0.5), (0.6, 0.7),
                   (0.8, 0.85), (0.9, 0.95), (0.97, 0.999)]:
        cand = np.flatnonzero((r >= lo) & (r < hi))
        if not len(cand):
            continue
        k = cand[len(cand) // 2]
        i, j = iu[0][k], iu[1][k]
        X = A[:, [i, j]]
        ax_ = np.mean([run_one(X, y, 0, s) for s in SEEDS])
        ob_ = np.mean([run_one(X, y, 1, s) for s in SEEDS])
        rows_a.append(dict(abs_r=float(r[k]), feat_a=cols[i], feat_b=cols[j],
                           axis_parallel=ax_, oblique=ob_, gain=ob_ - ax_))
        print(f"  |r|={r[k]:.2f}  軸平行 {ax_:.4f}  斜切 {ob_:.4f}  "
              f"增益 {ob_-ax_:+.4f}   ({cols[i]} vs {cols[j]})")
    A_df = pd.DataFrame(rows_a)
    A_df.to_csv(tab / "eif_gain_vs_correlation.csv", index=False)

    # ---------- 實驗 B：優勢 vs 維度 ----------
    print("\n=== 實驗 B：優勢 vs 特徵數 ===")
    # 每個維度用多組不同的隨機特徵子集，才能區分「維度的效果」與
    # 「剛好挑到好特徵」。只跑一組會把選特徵的運氣誤當成維度效應。
    rows_b = []
    N_SUBSETS = 4
    for dim in [2, 4, 8, 16, 32, A.shape[1]]:
        t0 = time.time()
        n_fs = 1 if dim == A.shape[1] else N_SUBSETS
        gs, axs, obs, rs = [], [], [], []
        for fs in range(n_fs):
            sel = np.random.default_rng(100 + fs).permutation(A.shape[1])[:dim]
            X = A[:, sel]
            a_ = np.mean([run_one(X, y, 0, s) for s in SEEDS])
            o_ = np.mean([run_one(X, y, dim - 1, s) for s in SEEDS])
            sub_c = np.abs(np.corrcoef(X, rowvar=False))
            np.fill_diagonal(sub_c, 0)
            gs.append(o_ - a_); axs.append(a_); obs.append(o_)
            rs.append(float(np.nanmean(sub_c)))
        rows_b.append(dict(n_features=dim, axis_parallel=float(np.mean(axs)),
                           oblique=float(np.mean(obs)), gain=float(np.mean(gs)),
                           gain_lo=float(np.min(gs)), gain_hi=float(np.max(gs)),
                           mean_abs_r=float(np.mean(rs)), n_subsets=n_fs,
                           seconds=round(time.time() - t0, 1)))
        print(f"  d={dim:3d}  軸平行 {np.mean(axs):.4f}  斜切 {np.mean(obs):.4f}  "
              f"增益 {np.mean(gs):+.4f}  範圍 [{min(gs):+.4f},{max(gs):+.4f}]  "
              f"平均|r| {np.mean(rs):.3f}")
    B_df = pd.DataFrame(rows_b)
    B_df.to_csv(tab / "eif_gain_vs_dimension.csv", index=False)

    p = plots.plot_eif_advantage(A_df, B_df, figs)
    print(f"\n圖表 -> {p}")
    print(f"表格 -> {tab}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
