"""強健的 Campbell TOA5 讀取器。

這支資料集有 4 種檔頭變體和 2 種真實的資料損毀，全部都實測確認過：

檔頭變體
  A (2016-03~2018-07, 29 檔) 4 行檔頭、`Record`、timestamp 加引號
  B (2018-08~2018-09,  2 檔) 4 行檔頭、檔頭全欄位加引號
  C (2018-10~2021-08, 33 檔) 4 行檔頭、`RECORD`、無引號
  D (2021-09~2021-10,  2 檔) 僅 3 行檔頭、第 3 行為 `UTC+8,RN,m/s,...`

損毀情況
  1. 殘缺引號：2018-08 第一筆資料列是 `2018-08-01 00:00:00",73818845,...`
     —— 只有結尾引號沒有開頭引號，parse 後 timestamp 會多一個 `"`。
  2. 欄位爆開：2019-05-23 07:36:52 那列有 21 個欄位而非 11 個。
     pyarrow 預設會直接丟 ArrowInvalid 中斷整個檔案，必須掛 invalid_row_handler。
  3. 重複列：多個月份列數超過該月秒數（2019-05 多 55,242 列）。

因此本模組刻意「不信任檔頭」：自動偵測第一行資料在哪，欄名一律硬性覆寫。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

from .config import COLS, NUMERIC_CHANNELS

# 資料列的第一欄長這樣：2016-03-16 11:11:53（可能被引號包住）
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
_MAX_HEADER_SCAN = 8

# Campbell 對缺失值寫 "NAN"
_NULL_VALUES = ["NAN", "NaN", "nan", "NULL", "", '"NAN"']


@dataclass
class Toa5Result:
    """一個月的讀取結果：資料本身 + 供 manifest 用的診斷資訊。"""

    df: pd.DataFrame
    source: str
    header_variant: str
    n_header_lines: int
    logger_os: str = ""
    program: str = ""
    signature: str = ""
    n_raw_rows: int = 0
    n_bad_rows: int = 0
    bad_row_numbers: list[int] = field(default_factory=list)
    n_dup_dropped: int = 0
    n_unparsable_ts: int = 0
    max_gap_s: float = 0.0

    @property
    def n_rows(self) -> int:
        return len(self.df)


def _scan_header(path: Path) -> tuple[int, list[str]]:
    """回傳 (第一行資料的 0-based 行號, 檔頭原始行)。

    不信任 TOA5 宣告的檔頭行數 —— 直接找第一行「首欄位可解析為時間戳」的列。
    這樣 4 種變體用同一段程式碼就能處理。
    """
    header_lines: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        for i in range(_MAX_HEADER_SCAN):
            line = fh.readline()
            if not line:
                break
            first_field = line.split(",", 1)[0].strip().strip('"').strip()
            if _TS_RE.match(first_field):
                return i, header_lines
            header_lines.append(line.rstrip("\r\n"))
    raise ValueError(f"{path}: 前 {_MAX_HEADER_SCAN} 行找不到資料列")


def _classify_variant(n_header: int, header_lines: list[str]) -> str:
    """把檔頭歸類為 A/B/C/D，純粹供 manifest 稽核用。"""
    if n_header == 3:
        return "D"
    if len(header_lines) < 2:
        return "?"
    field_line = header_lines[1]
    quoted = field_line.lstrip().startswith('"')
    if quoted:
        return "B"
    return "A" if "Record" in field_line else "C"


def _parse_meta(header_lines: list[str]) -> dict[str, str]:
    """從 TOA5 第 1 行取出 logger OS / 程式名 / 簽章。

    這三個欄位是儀器變更的客觀紀錄，用來提出 era 邊界的候選。
    注意：metadata 變不代表資料真的變 —— 實測 2018-08 與 2019-04 的程式
    變更並沒有造成任何資料斷點，所以候選還要再用資料驗證。
    """
    if not header_lines:
        return {}
    parts = [p.strip().strip('"') for p in header_lines[0].split(",")]
    return {
        "logger_os": parts[4] if len(parts) > 4 else "",
        "program": parts[5] if len(parts) > 5 else "",
        "signature": parts[6] if len(parts) > 6 else "",
    }


def _read_arrow(path: Path, skip_rows: int, bad_rows: list[int], as_string: bool):
    """呼叫 pyarrow，掛上跳過損毀列的 handler。"""

    def handler(row):
        bad_rows.append(row.number)
        return "skip"

    if as_string:
        col_types = {c: pa.string() for c in COLS}
    else:
        col_types = {"TIMESTAMP": pa.string(), "RECORD": pa.int64()}
        col_types.update({c: pa.float32() for c in NUMERIC_CHANNELS})

    return pv.read_csv(
        path,
        read_options=pv.ReadOptions(skip_rows=skip_rows, column_names=COLS),
        parse_options=pv.ParseOptions(delimiter=",", invalid_row_handler=handler),
        convert_options=pv.ConvertOptions(
            column_types=col_types, null_values=_NULL_VALUES, strings_can_be_null=True
        ),
    )


def read_toa5(path: str | Path) -> Toa5Result:
    """讀一個 TOA5 檔，回傳正規化後的 DataFrame 與診斷資訊。"""
    path = Path(path)
    skip_rows, header_lines = _scan_header(path)
    meta = _parse_meta(header_lines)
    bad_rows: list[int] = []

    try:
        table = _read_arrow(path, skip_rows, bad_rows, as_string=False)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        # 某一欄有非數值雜訊 —— 全部當字串讀進來，之後再逐欄 coerce。
        bad_rows.clear()
        table = _read_arrow(path, skip_rows, bad_rows, as_string=True)

    df = table.to_pandas()
    n_raw = len(df)

    # 殘缺引號：2018-08 首列的 timestamp 會殘留一個結尾 `"`
    ts = df["TIMESTAMP"].astype("string").str.strip().str.strip('"')
    df["TIMESTAMP"] = pd.to_datetime(ts, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    n_unparsable = int(df["TIMESTAMP"].isna().sum())
    df = df.dropna(subset=["TIMESTAMP"])

    # 走 string 後備路徑時，數值欄還是字串，這裡統一 coerce
    for col in NUMERIC_CHANNELS:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].astype("float32")
    df["RECORD"] = pd.to_numeric(df["RECORD"], errors="coerce").astype("Int64")

    # 去重：實測 2019-05 有 55,242 列重複／溢出
    before = len(df)
    df = df.sort_values("TIMESTAMP", kind="stable").drop_duplicates(
        subset="TIMESTAMP", keep="first"
    )
    n_dup = before - len(df)

    df = df.reset_index(drop=True)

    gaps = df["TIMESTAMP"].diff().dt.total_seconds()
    max_gap = float(gaps.max()) if len(gaps) > 1 else 0.0

    return Toa5Result(
        df=df,
        source=path.name,
        header_variant=_classify_variant(skip_rows, header_lines),
        n_header_lines=skip_rows,
        logger_os=meta.get("logger_os", ""),
        program=meta.get("program", ""),
        signature=meta.get("signature", ""),
        n_raw_rows=n_raw,
        n_bad_rows=len(bad_rows),
        bad_row_numbers=bad_rows[:20],
        n_dup_dropped=n_dup,
        n_unparsable_ts=n_unparsable,
        max_gap_s=max_gap if np.isfinite(max_gap) else 0.0,
    )


def month_key(path: str | Path) -> str:
    """由檔名取出 'YYYY-MM'。"""
    stem = Path(path).stem
    return stem.replace("Raw_BSMI_Wind_Hz_", "")


def find_raw_files(raw_dir: str | Path) -> list[Path]:
    """列出所有原始檔（.csv 與 .txt），依月份排序。

    2021-07 起檔案改為 .txt，兩種都要吃。
    """
    raw_dir = Path(raw_dir)
    files = list(raw_dir.glob("**/*.csv")) + list(raw_dir.glob("**/*.txt"))
    return sorted(files, key=month_key)
