"""TOA5 讀取器的回歸測試。

Fixture 直接重現 4 種真實檔頭變體與 2 種真實損毀情況，因此測試不需要
存取那 14 GB 原始資料，跑起來不到一秒。檔案末端另有一個 slow 測試，
在原始資料存在時才會真的去讀。
"""
from __future__ import annotations

import pandas as pd
import pytest

from wtad.io import find_raw_files, month_key, read_toa5

DATA_ROWS = [
    ("2016-03-16 11:11:53", 2232428, 8.3, 8.12, 6.775, 6.785, 35.47, 37.94, 16.04, 95.6, 1007.297),
    ("2016-03-16 11:11:54", 2232429, 7.981, 8.12, 6.867, 6.693, 34.11, 40.37, 16.04, 95.6, 1007.297),
    ("2016-03-16 11:11:55", 2232430, 7.9, 8.0, 6.8, 6.7, 33.0, 39.0, 16.05, 95.5, 1007.3),
]

TOA5_LINE = (
    "TOA5,BSMI,CR1000,74534,CR1000.Std.28,"
    "CPU:8ws_5wd_2hmp155_2cs100_20160219.CR1,31030,Wind_Hz"
)
FIELDS_A = "TIMESTAMP,Record,WS_100E,WS_100W,WS_69W,WS_38W,WD_97,WD_35,AT_95,RH_95,BP_93"
FIELDS_C = FIELDS_A.replace("Record", "RECORD")
UNITS = "TS,RN,m/s,m/s,m/s,m/s,Degrees,Degrees,Deg C,%,hPa"
UNITS_D = "UTC+8,RN,m/s,m/s,m/s,m/s,Degrees,Degrees,Deg C,%,hPa"
PROC_A = ",Smp,Smp,Smp,Smp,Smp,Smp,Smp,Smp,Smp"
PROC_C = ",,Smp,Smp,Smp,Smp,Smp,Smp,Smp,Smp,Smp"


def _row(vals, quote_ts=True):
    ts = f'"{vals[0]}"' if quote_ts else vals[0]
    rest = ",".join(str(v) for v in vals[1:])
    return f"{ts},{rest}"


def _quote_all(line: str) -> str:
    return ",".join(f'"{f}"' for f in line.split(","))


def _write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# --- 4 種檔頭變體 -----------------------------------------------------------


def test_variant_a(tmp_path):
    """4 行檔頭、`Record`、timestamp 加引號。"""
    f = _write(tmp_path, "a.csv", [TOA5_LINE, FIELDS_A, UNITS, PROC_A]
               + [_row(r) for r in DATA_ROWS])
    res = read_toa5(f)
    assert res.header_variant == "A"
    assert res.n_header_lines == 4
    assert res.n_rows == 3
    assert res.n_bad_rows == 0
    assert res.df["TIMESTAMP"].iloc[0] == pd.Timestamp("2016-03-16 11:11:53")
    assert res.df["WS_100E"].iloc[0] == pytest.approx(8.3, abs=1e-4)


def test_variant_b_quoted_header(tmp_path):
    """檔頭全欄位加引號（2018-08、2018-09）。"""
    f = _write(tmp_path, "b.csv",
               [_quote_all(TOA5_LINE), _quote_all(FIELDS_C), _quote_all(UNITS),
                _quote_all(PROC_C)] + [_row(r) for r in DATA_ROWS])
    res = read_toa5(f)
    assert res.header_variant == "B"
    assert res.n_rows == 3


def test_variant_c(tmp_path):
    """4 行檔頭、`RECORD`、無引號。"""
    f = _write(tmp_path, "c.csv", [TOA5_LINE, FIELDS_C, UNITS, PROC_C]
               + [_row(r, quote_ts=False) for r in DATA_ROWS])
    res = read_toa5(f)
    assert res.header_variant == "C"
    assert res.n_rows == 3


def test_variant_d_three_line_header(tmp_path):
    """僅 3 行檔頭（2021-09、2021-10 的 .txt）。硬編 skiprows=4 會吃掉第一筆資料。"""
    f = _write(tmp_path, "d.txt", [TOA5_LINE, FIELDS_C, UNITS_D]
               + [_row(r, quote_ts=False) for r in DATA_ROWS])
    res = read_toa5(f)
    assert res.header_variant == "D"
    assert res.n_header_lines == 3
    assert res.n_rows == 3, "3 行檔頭時第一筆資料不可被當成檔頭吃掉"


# --- 真實損毀情況 -----------------------------------------------------------


def test_stray_trailing_quote_on_timestamp(tmp_path):
    """2018-08 首列：`2018-08-01 00:00:00",...` 只有結尾引號沒有開頭引號。"""
    broken = '2016-03-16 11:11:53",2232428,8.3,8.12,6.775,6.785,35.47,37.94,16.04,95.6,1007.297'
    f = _write(tmp_path, "quote.csv", [TOA5_LINE, FIELDS_C, UNITS, PROC_C, broken]
               + [_row(r, quote_ts=False) for r in DATA_ROWS[1:]])
    res = read_toa5(f)
    assert res.n_rows == 3
    assert res.n_unparsable_ts == 0
    assert res.df["TIMESTAMP"].iloc[0] == pd.Timestamp("2016-03-16 11:11:53")


def test_corrupt_row_is_skipped_not_fatal(tmp_path):
    """2019-05-23 07:36:52 的真實損毀，逐字重現。

    BP 欄開了一個引號卻沒關 (`"1001.623` + 大量空白)，於是把「下一筆記錄」
    整個吞進同一個欄位裡，造成這一行有 21 個欄位而非 11 個。
    後果是 07:36:52 與 07:36:53 兩秒的資料都遺失。

    pyarrow 預設會丟 ArrowInvalid 中斷整檔 —— 必須靠 invalid_row_handler 跳過。
    """
    corrupt = (
        '2016-03-16 11:11:54,99334179,4.43,4.469,4.388,4.236,4.028,1.188,19.95,100,'
        '"1001.623' + " " * 300 + '""2016-03-16 11:11:56""",99334180,'
        "4.384,4.423,4.434,4.144,6.756,1.919,19.92,100,1001.691"
    )
    f = _write(tmp_path, "corrupt.csv", [TOA5_LINE, FIELDS_C, UNITS, PROC_C,
                                         _row(DATA_ROWS[0], quote_ts=False), corrupt,
                                         _row(DATA_ROWS[2], quote_ts=False)])
    res = read_toa5(f)
    assert res.n_bad_rows == 1, "損毀列必須被計數"
    assert res.n_rows == 2, "其餘各列必須完好保留，不可整檔中斷"
    assert res.df["TIMESTAMP"].tolist() == [
        pd.Timestamp("2016-03-16 11:11:53"),
        pd.Timestamp("2016-03-16 11:11:55"),
    ]


def test_duplicate_timestamps_dropped(tmp_path):
    """實測 2019-05 有 55,242 列重複／溢出。"""
    dup = _row(DATA_ROWS[0], quote_ts=False)
    f = _write(tmp_path, "dup.csv", [TOA5_LINE, FIELDS_C, UNITS, PROC_C]
               + [_row(r, quote_ts=False) for r in DATA_ROWS] + [dup, dup])
    res = read_toa5(f)
    assert res.n_dup_dropped == 2
    assert res.n_rows == 3
    assert res.df["TIMESTAMP"].is_unique


def test_nan_values_become_null(tmp_path):
    """Campbell 對缺失值寫 NAN。"""
    row = "2016-03-16 11:11:56,2232431,NAN,8.0,6.8,6.7,33.0,39.0,16.05,95.5,1007.3"
    f = _write(tmp_path, "nan.csv", [TOA5_LINE, FIELDS_C, UNITS, PROC_C,
                                     _row(DATA_ROWS[0], quote_ts=False), row])
    res = read_toa5(f)
    assert res.n_rows == 2
    assert pd.isna(res.df["WS_100E"].iloc[1])


# --- 其他契約 ---------------------------------------------------------------


def test_column_names_are_overridden_not_parsed(tmp_path):
    """檔頭欄名可能是 Record 或 RECORD，一律覆寫成固定 COLS。"""
    f = _write(tmp_path, "a.csv", [TOA5_LINE, FIELDS_A, UNITS, PROC_A]
               + [_row(r) for r in DATA_ROWS])
    res = read_toa5(f)
    assert list(res.df.columns) == [
        "TIMESTAMP", "RECORD", "WS_100E", "WS_100W", "WS_69W", "WS_38W",
        "WD_97", "WD_35", "AT_95", "RH_95", "BP_93",
    ]
    assert res.df["WS_100E"].dtype == "float32"


def test_header_metadata_extracted(tmp_path):
    """logger 程式簽章是 era 邊界的候選來源。"""
    f = _write(tmp_path, "a.csv", [TOA5_LINE, FIELDS_A, UNITS, PROC_A]
               + [_row(r) for r in DATA_ROWS])
    res = read_toa5(f)
    assert res.logger_os == "CR1000.Std.28"
    assert res.signature == "31030"
    assert "20160219" in res.program


def test_month_key():
    assert month_key("Raw_BSMI_Wind_Hz_2021-10.txt") == "2021-10"
    assert month_key("Raw_BSMI_Wind_Hz_2016-03.csv") == "2016-03"


def test_find_raw_files_picks_up_both_extensions(tmp_path):
    """2021-07 起改為 .txt，兩種都要吃到，且要依月份排序。"""
    (tmp_path / "sub").mkdir()
    for n in ["Raw_BSMI_Wind_Hz_2021-10.txt", "Raw_BSMI_Wind_Hz_2016-03.csv",
              "Raw_BSMI_Wind_Hz_2019-08.csv"]:
        (tmp_path / "sub" / n).write_text("x", encoding="utf-8")
    found = [month_key(p) for p in find_raw_files(tmp_path)]
    assert found == ["2016-03", "2019-08", "2021-10"]


# --- 真實資料（存在才跑）----------------------------------------------------


@pytest.mark.slow
def test_real_files_all_parse_headers():
    """對 66 個真實檔只掃檔頭，確認變體判定與預期一致。"""
    from wtad.config import load_config
    from wtad.io import _classify_variant, _scan_header

    raw = load_config()["paths"]["raw_dir"]
    files = find_raw_files(raw)
    if not files:
        pytest.skip("原始資料不存在")
    assert len(files) == 66
    variants = {}
    for f in files:
        n, lines = _scan_header(f)
        variants[month_key(f)] = _classify_variant(n, lines)
    assert variants["2016-03"] == "A"
    assert variants["2018-08"] == "B"
    assert variants["2019-08"] == "C"
    assert variants["2021-10"] == "D"
    counts = pd.Series(variants).value_counts().to_dict()
    assert counts == {"A": 29, "B": 2, "C": 33, "D": 2}
