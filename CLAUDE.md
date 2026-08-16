# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).

---

## 專案概要

用無監督機器學習，從 BSMI 風塔 66 個月的 1 Hz 原始資料中找出感測器故障時段。
**資料完全沒有故障標籤**，所以不能用監督式學習；而且資料表面很乾淨（NaN ≈ 0%），
真正的異常藏在**通道之間的物理一致性**裡。

專案文件（README.md、`reports/專案報告.md`、config.yaml 註解、程式碼 docstring）
一律使用繁體中文，新增內容請沿用。

## 常用指令

```bash
# 測試（37 個快速測試，暖跑約 2~3 秒；冷啟動約 10 秒）
python -m pytest tests/ -v -m "not slow"

# 單一測試
python -m pytest tests/test_pipeline.py::test_circ_mean_handles_wraparound -v

# slow 測試會去讀 raw data/ 的 66 個真實檔（只掃檔頭），沒有原始資料就自動 skip
python -m pytest tests/ -v -m slow
```

管線有嚴格順序，**後面的階段依賴前面產出的檔案**：

```bash
python scripts/01_ingest.py        # raw data/ -> data/interim/*.parquet + ingest_manifest.csv
python scripts/02_features.py      # -> data/features/tenmin.parquet
python scripts/03_train_eval.py    # 注入故障 + 訓練 + 評估 -> reports/tables/*.csv, scores.npz
python scripts/04_report.py        # 真實事件驗收 + 圖 -> reports/figures/, real_event_acceptance.csv
python scripts/05_tune.py          # 選用：IF 調參掃描
python scripts/06_build_report.py  # 選用：單檔 HTML 報告
```

常用旗標：

| 腳本 | 旗標 |
|---|---|
| `01_ingest.py` | `--force`（重做已存在月份）、`--months 2019-05 2019-08` |
| `02_features.py` | `--months` |
| `03_train_eval.py` | `--alarm-rate 0.02`、`--skip-sanity`（略過精確 OCSVM 對照） |
| `04_report.py` | `--alarm-rate`、`--model ocsvm`（不給則自動挑主實驗 F1 最高者） |
| `05_tune.py` | `--param max_features --values 0.3 0.5 1.0`、`--seed-noise` |

`05_tune.py` 用 `importlib` 動態載入 `03_train_eval.py` 來重用它的污染資料集建構流程，
所以改 `build_contaminated_features()` 會同時影響主實驗與調參掃描。

## 架構：階段之間只靠檔案交接

`wtad/` 是函式庫（純函式與類別，不做 I/O 決策），`scripts/` 是各階段的驅動程式。
兩者之間的交接全部經由磁碟檔案，因此任何一個階段都可以單獨重跑而不必重跑前面。

| 階段 | 驅動腳本 | 核心模組 | 產出 |
|---|---|---|---|
| 1 讀取 | `01_ingest.py` | `wtad/io.py` | 逐月 1 Hz parquet（約 2.6 GB） |
| 2 特徵 | `02_features.py` | `wtad/features.py` | 285,189 × 93 的 10 分鐘特徵表 |
| 3 標準化 | （被 4、5 呼叫） | `wtad/normalize.py` | 78 欄 robust z |
| 4 模型 | `03_train_eval.py` | `wtad/models.py` | 異常分數 |
| 5 評估 | `03_train_eval.py` | `wtad/inject.py`、`evaluate.py` | 事件層級指標 |
| 6 驗收 | `04_report.py` | `wtad/plots.py` | 圖表 + 驗收表 |

## 幾個要讀多個檔案才看得懂的設計

### config.yaml 是唯一事實來源

`wtad/config.py` 的 `load_config()` 掛了 `@lru_cache(maxsize=1)`：
**同一個 process 內修改 config.yaml 不會重新載入**，寫測試或在 REPL 裡調參時要注意。
載入時 `paths` 會被解析成絕對 `Path`，所以從任何工作目錄執行結果都一致。
檔案底部的 `COLS` / `WS_CHANNELS` / `HEIGHTS` 等捷徑常數在 **import 當下**就固定了。

### era 是橫跨四處的概念

`config.yaml` 的 `eras` 同時被這些地方使用：
`features.py` 的 `_era_floor()`（零值/門檻判定）、`era_name_for()`（標記）、
`normalize.py` 的分層鍵、以及 `04_report.py` 的驗收邏輯。
**改動 era 邊界會同時改變這四處的行為**，不能只改一個地方。

目前只有 2 個 era（以 2019-08-26 為界）。config 註解說明了為什麼：
logger 簽章提供 4 個候選變更點，但實測只有 1 個在資料上真的存在。

### 標準化的防洩漏契約靠慣例維持

`StratifiedRobustScaler` 刻意做成 sklearn 風格的 `fit` / `transform`，
目的是讓「標準化參數只從訓練集估計」這件事在程式上是明確的。
但**類別本身不會強制**——是各腳本的呼叫慣例（`fit(train)` 然後 `transform(test)`）在維持它。
新增流程時要自己守住這條線。

分層有四層階梯，組樣本數不足 `min_group_n`（200）時自動退到較粗的層級，
最後還有全域統計量兜底；MAD 為 0 時另有下限保護，避免產生 inf。

### 新增特徵會自動進入模型

`select_feature_columns()` 是**黑名單**制：排除情境欄（era/wd_sector/...）、
`_n` 結尾的計數欄、以及絕對風向與風速平均，其餘所有數值欄都會被送進模型。
所以在 `build_tenmin()` 加一個數值欄，它會**自動**成為模型輸入，除非明確加入排除清單。

### 故障注入在 1 Hz 層級，且逐月串流

`03_train_eval.py` 逐月讀 parquet、注入、重算特徵，是為了控制記憶體
（整段乾淨期一次載入約 3 GB，加上複本會超過 6 GB）。
`plan_episodes()` 保證每段故障不跨月，所以逐月處理與一次處理語意等價。
**改 `features.window` 或 `clean_period` 時要一起檢查這個耦合。**

注入一定要在 1 Hz 再重算特徵；直接改 10 分鐘特徵等於告訴模型答案在哪幾欄。

### 三個模型共用介面

都實作 `fit(X)` / `score(X)`，且 **score 一律越大越異常**。
`MODEL_REGISTRY` 與 `make_model(name, cfg, **overrides)` 支援用名稱建立，
名稱與 `model_comparison.csv` 的 `model` 欄一致。
`IForestModel` / `OCSVMModel` 接受 `**overrides` 臨時覆寫 config 參數而不必改檔。

`04_report.py` **不寫死用哪個模型**：`pick_model_name()` 從 `model_comparison.csv`
挑 F1 最高者，預設三個模型全跑。這是刻意的——之前寫死 IF、主實驗最佳卻是 OCSVM，
兩邊會悄悄不一致。

## 領域規則（修改時不要回歸掉）

這些都有測試或註解護著，改動前先讀對應的 docstring：

- **風向必用 circular 統計**。算術平均會讓 350° 與 10° 變成 180°。
  `_wrap360()` 另外處理浮點陷阱：向量平均可能算出 −2.4e−15，取模後變 360.0 而非 0.0，
  會憑空多出一個風向扇區。
- **靜風不是卡值**。四支風速計同時停在各自起動門檻上是靜風，不是故障。
  `maxrun_active` 只計算「卡在明顯高於 floor」的 run。拿掉它會讓每次靜風都誤報。
- **零值判定必須 era-aware**。2019-08-26 校正後四個通道 floor 全變，單一固定門檻會誤判整段。
- **指標是事件層級不是逐點**。一段故障只要有任一窗被標記就算抓到。
- **門檻用固定警報預算**（`threshold_at_rate`），不是用 `contamination`，
  這樣三個模型才在同一條件下比較。

## 環境與資料細節

- **Windows / cp950**：每個腳本開頭都呼叫 `wtad/util.py` 的 `setup_console()`，
  否則中文輸出會丟 `UnicodeEncodeError` 中斷整個腳本。新增腳本請照做。
- 圖表中文字型用 Microsoft JhengHei（`wtad/plots.py` 的 `rcParams`），否則中文變豆腐。
  模型配色固定跟著「模型」走，不要改成跟著訓練策略。
- **讀檔刻意不信任檔頭**：4 種檔頭變體（3 行或 4 行）、2 種真實資料損毀、重複列。
  硬編 `skiprows=4` 一定會炸。`_scan_header()` 自動找第一行可解析為時間戳的資料列。
- 原始檔 2021-07 起副檔名改為 `.txt`，`find_raw_files()` 兩種都要吃。
- **缺少 2020-03 與 2021-06**，且有幾個月存在多日停機（2017-10 缺 13.5 天、2020-11 缺 9.3 天），
  跨越缺口的窗會被 `usable=False` 排除。
- Python 3.10 + numpy / pandas / pyarrow / scikit-learn / scipy / matplotlib / pyyaml。不需要 seaborn。

## 一個方法論慣例

規劃書或既有文件中標記為「已實測」的統計，動工前仍應自己重驗一次。
這個專案已經因此修正了三項前提（2020-09 是靜風非故障、2019-08-26 是四通道而非單通道、
時間覆蓋率沒有想像中完整）。相關程式碼的註解都記錄了實測數字與推翻的過程，
修改時請一併更新那些數字，不要讓註解與程式漂移。
