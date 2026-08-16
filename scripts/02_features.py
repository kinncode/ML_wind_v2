"""Stage 2 — 1 Hz parquet -> 10 分鐘特徵表。

輸出一張約 285,000 列的表，之後所有建模都在這張小表上跑，非常快。

用法:
    python scripts/02_features.py
    python scripts/02_features.py --months 2019-08 2021-08
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wtad.config import load_config  # noqa: E402
from wtad.features import build_tenmin  # noqa: E402
from wtad.util import setup_console  # noqa: E402


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="*", help="只做指定月份 (YYYY-MM)")
    args = ap.parse_args()

    cfg = load_config()
    in_dir = cfg["paths"]["interim_dir"]
    out_dir = cfg["paths"]["features_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.parquet"))
    if args.months:
        files = [f for f in files if f.stem in set(args.months)]
    if not files:
        print(f"找不到 1 Hz parquet 於 {in_dir}，請先跑 01_ingest.py", file=sys.stderr)
        return 1

    print(f"處理 {len(files)} 個月份\n")
    parts = []
    t_start = time.time()

    for i, path in enumerate(files, 1):
        t0 = time.time()
        df = pd.read_parquet(path)
        tm = build_tenmin(df, cfg)
        parts.append(tm)
        print(
            f"[{i:2d}/{len(files)}] {path.stem}  {len(tm):>5,} 窗  "
            f"可用 {tm['usable'].mean():.3f}  {time.time() - t0:5.1f}s"
        )

    feats = pd.concat(parts, ignore_index=True).sort_values("ts").reset_index(drop=True)
    out_path = out_dir / "tenmin.parquet"
    feats.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)

    print(f"\n特徵表: {len(feats):,} 列 x {feats.shape[1]} 欄 -> {out_path}")
    print(f"可用窗比例: {feats['usable'].mean():.4f}")
    print(f"時間範圍: {feats['ts'].min()} ~ {feats['ts'].max()}")
    print("\n各 era 窗數:")
    print(feats["era"].value_counts().to_string())
    print(f"\n總耗時 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
