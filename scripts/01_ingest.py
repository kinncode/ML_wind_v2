"""Stage 1 — 把 66 個 TOA5 原始檔轉成每月一個 parquet。

為什麼要先落地成 parquet 再做特徵，而不是一步到位：
特徵工程一定會反覆重跑，parquet 讀取比重新 parse 14 GB CSV 快一個量級。
多花約 7 GB 磁碟換掉每次重跑的解析成本，很划算。

用法:
    python scripts/01_ingest.py            # 全部（略過已存在的）
    python scripts/01_ingest.py --force    # 重做全部
    python scripts/01_ingest.py --months 2019-05 2019-08
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wtad.config import load_config  # noqa: E402
from wtad.io import find_raw_files, month_key, read_toa5  # noqa: E402
from wtad.util import setup_console  # noqa: E402


def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="重做已存在的月份")
    ap.add_argument("--months", nargs="*", help="只做指定月份 (YYYY-MM)")
    args = ap.parse_args()

    cfg = load_config()
    raw_dir = cfg["paths"]["raw_dir"]
    out_dir = cfg["paths"]["interim_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_raw_files(raw_dir)
    if args.months:
        files = [f for f in files if month_key(f) in set(args.months)]
    if not files:
        print(f"找不到原始檔於 {raw_dir}", file=sys.stderr)
        return 1

    print(f"找到 {len(files)} 個原始檔\n")
    records = []
    t_start = time.time()

    for i, path in enumerate(files, 1):
        mk = month_key(path)
        out_path = out_dir / f"{mk}.parquet"
        t0 = time.time()

        if out_path.exists() and not args.force:
            print(f"[{i:2d}/{len(files)}] {mk}  已存在，略過")
            # 仍需重建 manifest 一列，因此只讀檔頭
            continue

        res = read_toa5(path)
        res.df.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)

        expected = pd.Period(mk, freq="M").days_in_month * 86400
        completeness = res.n_rows / expected

        records.append(
            dict(
                month=mk,
                source=res.source,
                header_variant=res.header_variant,
                n_header_lines=res.n_header_lines,
                logger_os=res.logger_os,
                program=res.program,
                signature=res.signature,
                n_raw_rows=res.n_raw_rows,
                n_rows=res.n_rows,
                n_bad_rows=res.n_bad_rows,
                bad_row_numbers=";".join(map(str, res.bad_row_numbers)),
                n_dup_dropped=res.n_dup_dropped,
                n_unparsable_ts=res.n_unparsable_ts,
                expected_rows=expected,
                completeness=round(completeness, 5),
                max_gap_s=res.max_gap_s,
                ts_start=res.df["TIMESTAMP"].iloc[0],
                ts_end=res.df["TIMESTAMP"].iloc[-1],
                out_mb=round(out_path.stat().st_size / 1e6, 1),
            )
        )

        flags = []
        if res.n_bad_rows:
            flags.append(f"損毀列={res.n_bad_rows}")
        if res.n_dup_dropped:
            flags.append(f"去重={res.n_dup_dropped}")
        if res.max_gap_s > 60:
            flags.append(f"最大缺口={res.max_gap_s:.0f}s")
        flag_s = ("  [!] " + ", ".join(flags)) if flags else ""

        print(
            f"[{i:2d}/{len(files)}] {mk}  變體{res.header_variant}  "
            f"{res.n_rows:>9,} 列  完整度 {completeness:.4f}  "
            f"{time.time() - t0:5.1f}s{flag_s}"
        )

    if records:
        man_path = out_dir / "ingest_manifest.csv"
        new = pd.DataFrame(records)
        if man_path.exists() and not args.force and args.months:
            old = pd.read_csv(man_path)
            new = (
                pd.concat([old[~old.month.isin(new.month)], new])
                .sort_values("month")
                .reset_index(drop=True)
            )
        new.sort_values("month").to_csv(man_path, index=False)
        print(f"\nmanifest 已寫入 {man_path}")

    print(f"總耗時 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
