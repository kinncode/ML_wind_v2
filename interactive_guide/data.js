/**
 * WTAD 風塔感測器異常偵測教學網頁 - 資料核心模組 (升級版)
 * 包含專案各階段指標、實測表格、真實事件資料、四大模型演算法機制與互動測驗題庫
 */

const WTAD_DATA = {
  meta: {
    project: "BSMI 測風塔感測器無監督異常偵測 (WTAD)",
    dataPeriod: "2016-03 ~ 2021-10 (66 個月)",
    rawSamples: "167,352,677 筆 (1 Hz)",
    windows: "285,189 個 (10 分鐘窗，97.8% 可用)",
    features: "93 欄特徵 (送進模型 78 欄 robust z)",
    sensors: [
      { name: "WS_100E", type: "風速", height: "100m (東臂)", unit: "m/s", floorPre: 0.241, floorPost: 0.264 },
      { name: "WS_100W", type: "風速", height: "100m (西臂)", unit: "m/s", floorPre: 0.231, floorPost: 0.235 },
      { name: "WS_69W",  type: "風速", height: "69m (西臂)",  unit: "m/s", floorPre: 0.249, floorPost: 0.244 },
      { name: "WS_38W",  type: "風速", height: "38m (西臂)",  unit: "m/s", floorPre: 0.231, floorPost: 0.247 },
      { name: "WD_97",   type: "風向", height: "97m",        unit: "deg", range: "0 ~ 360°" },
      { name: "WD_35",   type: "風向", height: "35m",        unit: "deg", range: "0 ~ 360°" },
      { name: "AT_95",   type: "氣溫", height: "95m",        unit: "°C",  range: "-10 ~ 45°C" },
      { name: "RH_95",   type: "濕度", height: "95m",        unit: "%",   range: "0 ~ 100%" },
      { name: "BP_93",   type: "氣壓", height: "93m",        unit: "hPa", range: "950 ~ 1050 hPa" }
    ]
  },

  // 7 階段流程說明
  stages: [
    {
      id: "stage1",
      num: "01",
      name: "讀取與容錯 (Ingest & IO)",
      script: "scripts/01_ingest.py",
      module: "wtad/io.py",
      input: "66 檔 Campbell TOA5 (.csv, .txt, 約 14 GB)",
      output: "66 檔逐月 Parquet (約 2.8 GB) + ingest_manifest.csv",
      coreIdea: "不信任檔頭，自動掃描定位首筆時間戳；掛載 invalid_row_handler 防止單列損毀炸掉全檔。",
      traps: [
        { title: "4 種檔頭變體", desc: "變體 A (29檔, 4行檔頭加引號)、變體 B (2檔, 檔頭全加引號)、變體 C (33檔, 無引號)、變體 D (2檔, 僅3行檔頭)。硬編 skiprows=4 必死。" },
        { title: "2018-08 殘缺引號", desc: "首列 `2018-08-01 00:00:00\",73818845...` 僅有結尾引號無開頭引號，需字串前處理去除多餘引號。" },
        { title: "2019-05-23 欄位爆開", desc: "BP 欄開了引號沒關，整整吞進下一筆紀錄變成 21 欄（應為 11 欄）。pyarrow 預設噴 ArrowInvalid 中斷，改掛 handler 跳過該列（僅損失 2 秒資料）。" },
        { title: "重複列剔除", desc: "全資料集共剔除 56,094 列重複，其中 2019-05 單月即佔 55,244 列。" }
      ],
      keyStats: "66 個月 100% 成功入庫，建立完整 ingest 稽核軌跡"
    },
    {
      id: "stage2",
      num: "02",
      name: "物理特徵工程 (Feature Extraction & QC)",
      script: "scripts/02_features.py",
      module: "wtad/features.py",
      input: "1 Hz 逐月 Parquet (1.67 億筆)",
      output: "10 分鐘特徵表 tenmin.parquet (285,189 × 93 欄)",
      coreIdea: "風向必用 Circular 向量統計；核心訊號在跨通道物理量；零值與卡值判定必須 Era-Aware 並區分靜風。",
      featuresOverview: [
        { category: "單通道基礎統計", items: "均值 (mean)、標準差 (std)、極值 (min/max)、紊流強度 TI (std/mean)、陣風係數 gust (3秒最大滑動平均 / 均值)" },
        { category: "圓形統計 (Circular)", items: "Yamartino 圓形標準差、向量平均 circ_mean，搭配 _wrap360() 消除 -2.4e-15 取模後變成 360° 產生假第 25 扇區之浮點陷阱" },
        { category: "跨通道物理一致性 (核心訊號)", items: "百米冗餘對差值 (pair_diff)、比值 (pair_ratio)、窗內 1Hz 皮爾森相關係數 (pair_corr)、離散度比 (pair_std_ratio)" },
        { category: "大氣垂直剖面", items: "冪律剪力指數 alpha (38-69m, 69-100m, 38-100m)、剪力殘差 alpha_resid (垂直自洽性檢驗)、上下風向風轉向 (veer)" },
        { category: "1 Hz QC 累計特徵", items: "超界率 (oor_frac)、固定值 run 判定 (maxrun_active 排除靜風)、起動門檻以下比率 (below_floor_frac)、全通道凍結比率 (all_frozen_frac)" }
      ],
      keyStats: "特徵矩陣 285,189 列 × 93 欄，有效樣本率 >= 0.8 之可用窗佔 97.8%"
    },
    {
      id: "stage3",
      num: "03",
      name: "情境分層 Robust Z 標準化 (Stratification)",
      script: "被 scripts/03_train_eval.py / 04_report.py 呼叫",
      module: "wtad/normalize.py",
      input: "93 欄 10 分鐘特徵表",
      output: "78 欄無量綱化 Robust Z 分數",
      coreIdea: "一句話核心哲學：『跟你情況一樣的其他時段比，你有多奇怪？』。組內減中位數除以 MAD，徹底消除塔影、季節與時代背景偏差。",
      designHighlights: [
        { title: "分層網格階梯", desc: "全分層 (era × 15°扇區 × 3風速級 × 2季節) → 去季節 → 去風速級 → 僅分 era → 全域統計兜底（每組最小樣本 n=200）。" },
        { title: "15° 扇區 vs 30°", desc: "塔影在尾流邊緣變化極陡（250° 比值 1.0，280° 跌至 0.895）。30° 扇區殘留偏誤 3.78σ，15° 成功壓至 1.16σ。" },
        { title: "MAD 抗離群值", desc: "標準差會被異常值撐大造成「異常掩蓋自己」；中位數與 MAD（乘 1.4826）不受極端值干擾。" },
        { title: "嚴格防洩漏契約", desc: "比照 sklearn fit/transform 規範：統計量僅自訓練集估計，打分套用到測試集，防止時序穿越。" }
      ],
      keyStats: "塔影尾流方向 (280-290°) 假異常自 -14.03σ 壓降至 -1.16σ，方向偏誤散佈度收斂 89.5%"
    },
    {
      id: "stage4",
      num: "04",
      name: "無監督模型建構 (Model Architecture)",
      script: "wtad/models.py, wtad/eif.py",
      module: "models.py",
      input: "78 欄標準化 Robust Z 特徵",
      output: "各樣本之一維連續異常分數 (越高越異常)",
      coreIdea: "從統計基準線到先進隨機超平面與核空間近似，統一輸出評分介面。",
      modelsList: [
        { name: "RobustZBaseline", type: "統計基準線 (Non-ML)", principle: "取 78 個特徵 robust z 絕對值的最大值 max(|z|)。回答 ML 到底比單純統計好多少的必備對照組。" },
        { name: "Isolation Forest", type: "隨機軸平行切割", principle: "利用異常點易於孤立的特性，隨機特徵與門檻切分。深度調優 max_samples=65536 讓樹深足夠捕捉單特徵訊號。" },
        { name: "Extended IF (EIF)", type: "隨機斜超平面切割", principle: "利用隨機法向量 n 與截距 p 實施 (x-p)·n <= 0 切割。有效處理 78 特徵中 135 對高相關特徵 (|r|>0.7) 形成的低維斜向流形。" },
        { name: "One-Class SVM", type: "線性時間核近似", principle: "針對 285k 列 O(n^2)~O(n^3) 跑不動的困境，採用 Nystroem (300 維 RBF 近似) + SGDOneClassSVM，Spearman 相關達 0.951。" }
      ],
      keyStats: "四個模型各有千秋，無單一絕對統治者，各擅勝場"
    },
    {
      id: "stage5",
      num: "05",
      name: "1Hz 故障注入與事件級評估 (Inject & Evaluate)",
      script: "scripts/03_train_eval.py",
      module: "wtad/inject.py, wtad/evaluate.py",
      input: "2017-2018 乾淨期 1 Hz 原始資料",
      output: "335 段真實注入事件評估指標 (P/R/F1/PR-AUC/延遲/誤報率)",
      coreIdea: "無標籤資料必須用物理真實故障注入才能量化！注入在 1 Hz 層級重算特徵（嚴禁偷看答案），以固定 1% 警報預算公平評估事件層級指標。",
      faults: [
        { type: "卡值凍結 (stuck)", sim: "輸出固定在開始讀值", levels: "持續 10 分鐘 / 30 分鐘 / 2 小時", realMap: "對應 2020-09 四通道固定值 run" },
        { type: "增益漂移 (drift)", sim: "乘性線性斜坡 ramp (1.0 -> 1+sev)", levels: "最終偏移 2% / 5% / 10%", realMap: "對應 2019-08-26 校正變更與儀器老化" },
        { type: "雜訊放大 (noise)", sim: "疊加高斯隨機擾動", levels: "標準差放大 ×1.5 / ×3 / ×6", realMap: "對應 2021-05~09 冗餘對劣化" }
      ],
      eventPhilosophy: "一段 6 小時故障 (36 窗) 只要觸發警報維運即介入（成功）；100 個零散孤立誤報則是災難。故採用事件層級而非逐點計算。",
      keyStats: "335 個合成事件，R1 全體資料訓練 vs R2 乾淨期訓練 F1 差距小於 0.02"
    },
    {
      id: "stage6",
      num: "06",
      name: "真實事件驗收 (Real Event Acceptance)",
      script: "scripts/04_report.py",
      module: "wtad/plots.py",
      input: "全 66 個月 285,189 窗異常分數",
      output: "5 項驗收判準報告 + 15 張高解析圖表",
      coreIdea: "模型在不知情條件下獨立重新發現真實歷史事件。區分 era-aware (正式防淹沒) 與 era-blind (無知獨立發現)。",
      acceptanceResults: [
        { id: 1, event: "2019-08-26 全站重新校正", method: "變更點偵測 (zero_frac 階躍)", expect: "誤差 <= 3 天", result: "命中 2019-08-26 (誤差 0 天)", status: "PASS" },
        { id: 2, event: "2019-08-26 正常吸收", method: "era-aware 異常偵測", expect: "警報倍率 < 3.0x", result: "前後30天警報比 1.29x ~ 1.53x", status: "PASS" },
        { id: 3, event: "2021-05~09 冗餘對劣化", method: "era-aware 異常偵測", expect: "警報倍率 >= 1.5x", result: "月警報率自 0.0095 暴增至 0.0190 (2.0x)", status: "PASS" },
        { id: 4, event: "2021-10 儀器修復回復", method: "era-aware 異常偵測", expect: "警報倍率 <= 1.0x", result: "警報率降回 0.0074 (0.39x)", status: "PASS" },
        { id: 5, event: "2020-09 靜風辨析", method: "QC 物理診斷", expect: "排除靜風後 maxrun < 60s", result: "2,291s 驟降至 28s (佔比 97% 靜風)", status: "PASS" }
      ],
      keyStats: "5/5 全數通過！證明管線具備發現未知真實異常與抵禦偽異常之雙重能力"
    },
    {
      id: "stage7",
      num: "07",
      name: "調參掃描與報告生成 (Tune & Report)",
      script: "scripts/05_tune.py, scripts/06_build_report.py",
      module: "wtad/plots.py",
      input: "reports/tables/*.csv",
      output: "reports/report.html (單一檔案內嵌圖表完整報告)",
      coreIdea: "先量種子隨機雜訊，再斷參數真實效果；所有圖表數據可一鍵重現。",
      sweepInsights: [
        { param: "種子隨機雜訊 (Seed Noise)", result: "固定參數下 PR-AUC 波動 0.011、F1 波動 0.055。任何調參改進必須跨越此線方為真實效應。" },
        { param: "max_samples (樹樣本數)", result: "自 256 擴展至 65536，PR-AUC 自 0.180 暴漲至 0.503 (效應為雜訊的 29 倍！)。解決淺樹無法切到單特徵之死穴。" },
        { param: "max_features (特徵抽樣比例)", result: "調小 (0.2~0.8) 反而惡化 (0.483~0.498)。預設 1.0 最優 (0.503) 且最快 (6.1s)，因不抽樣免除額外開銷。" },
        { param: "n_estimators (樹的數量)", result: "50 棵至 600 棵 PR-AUC 僅在 0.502~0.512 徘徊，完全在雜訊範圍內。加樹買不到準確度，300 棵足矣。" }
      ],
      keyStats: "全流程支援命令列一鍵自動化生成，產出 15 張圖表與 10 份 CSV"
    }
  ],

  // 深入演算法架構詳解 (4 款模型)
  modelArchitectures: [
    {
      id: "baseline_z",
      name: "統計基準線 (RobustZBaseline)",
      category: "Non-ML Statistical Benchmark",
      mathFormula: "S_{\\text{baseline}}(x) = \\max_{j=1..d} \\left| z_j(x) \\right| = \\max_{j=1..d} \\left| \\frac{x_j - \\text{median}_{\\text{strata}}(x_j)}{1.4826 \\times \\text{MAD}_{\\text{strata}}(x_j)} \\right|",
      trainingTime: "0.1 秒 (無須參數估計，直接取 Stage 3 輸出)",
      detectionFlow: [
        "1. 接收 Stage 3 輸出的 78 維情境分層 Robust Z 向量",
        "2. 處理 NaN/Inf（以 0.0 填補中性值）",
        "3. 沿著特徵維度取絕對值最大值",
        "4. 若 S >= 99 百分位門檻（約 3.2~3.5 σ），即標記為異常窗"
      ],
      strengths: "極快、無超參數、卡值與單通道極端離群值 Recall 達 1.0，Precision 高達 66.2%",
      weaknesses: "完全無法捕捉多維特徵間的微弱協同偏離（如 5% 增益漂移僅 2.5% Recall，雜訊放大僅 5%~23%）",
      whyNeeded: "回答『花費大量資源做機器學習，究竟比單純統計標準差好多少？』的必備對照組"
    },
    {
      id: "isolation_forest",
      name: "標準孤立森林 (Isolation Forest)",
      category: "Random Tree Partitioning (Axis-Parallel)",
      mathFormula: "s(x, n) = 2^{-\\frac{E(h(x))}{c(n)}}, \\quad c(n) = 2\\ln(n-1) + 2\\gamma - \\frac{2(n-1)}{n}",
      trainingTime: "5.4 秒 (300 棵樹，max_samples=65536)",
      detectionFlow: [
        "1. 每棵樹隨機抽樣 65,536 個樣本（樹最大深度上限 \\approx \\lceil \\log_2(\\psi) \\rceil = 16）",
        "2. 遞迴建樹：隨機挑選 1 個特徵維度 j，在 [min(x_j), max(x_j)] 間均勻隨機挑選切分點 p（軸平行切割）",
        "3. 推論時：將樣本 x 丟入 300 棵 iTree，記錄從根節點到達孤立葉節點的路徑長度 h(x)",
        "4. 以平均路徑長度 E(h(x)) 代入評分公式，路徑越短者分數越接近 1（越異常）"
      ],
      strengths: "Precision 高 (62.2%)，警報高度集中於真實異常月份，是唯一通過 3 項真實事件驗收的模型",
      weaknesses: "特徵有 78 維時，若故障僅推高 1 個特徵（如卡值只推高 maxrun），大量樹未切到該維度導致訊號被稀釋；需調高 max_samples 至 65536 補足樹深",
      whyNeeded: "表格式無監督異常偵測業界標準；最適合長期維運之低誤報緩慢劣化監控"
    },
    {
      id: "extended_iforest",
      name: "延伸孤立森林 (Extended Isolation Forest)",
      category: "Random Oblique Hyperplane Partitioning",
      mathFormula: "(x - p) \\cdot n \\le 0, \\quad n \\sim \\mathcal{N}(0, I_d), \\quad p \\sim \\text{Uniform}(\\min(X), \\max(X))",
      trainingTime: "372.4 秒 (向量化自研實作，300 棵斜切樹)",
      detectionFlow: [
        "1. 觀察到 78 個特徵中僅 26 個 PCA 主成分即解釋 90% 變異，且存在 135 對 |r| > 0.7 之高相關斜向流形",
        "2. 建樹時不挑單一座標軸，而是產生隨機高斯法向量 n 與隨機截距向量 p，構成隨機斜向超平面 (x-p)·n <= 0",
        "3. 樣本點依投影內積正負分流至左右子節點",
        "4. 計算斜切樹中的平均路徑長度與 c(psi) 期望值，輸出連續異常分數"
      ],
      strengths: "合成故障整體 F1 最高 (0.524)，卡值與雜訊偵測延遲僅 1.2 窗最快響應，一刀即可切開斜向分佈之離群點",
      weaknesses: "純 Python/numpy 向量化建樹耗時較長 (372s)；對增益漂移之捕捉未勝過 OCSVM",
      whyNeeded: "針對風塔高物理相關性特徵流形設計，徹底克服軸平行切割之階梯狀逼近缺陷"
    },
    {
      id: "ocsvm",
      name: "單類別支持向量機 (One-Class SVM with Nystroem)",
      category: "Linear Time Kernel Space Approximation",
      mathFormula: "\\min_{w, \\rho, \\xi} \\frac{1}{2}\\|w\\|^2 + \\frac{1}{\\nu n}\\sum_{i=1}^n \\xi_i - \\rho, \\quad \\text{s.t. } w^T Z(x_i) \\ge \\rho - \\xi_i",
      trainingTime: "4.8 秒 (StandardScaler ➔ Nystroem(300維) ➔ SGDOneClassSVM)",
      detectionFlow: [
        "1. 精確 RBF OCSVM 複雜度 O(n^2)~O(n^3)，在 285k 列規模下無法運算",
        "2. 採用 Nystroem 核近似：隨機挑選 300 個基準點構造低秩核矩陣，將 78 維特徵映射至 300 維近似希爾伯特空間 Z(x)",
        "3. 在 300 維空間使用 SGD (隨機梯度下降) 線性求解最優超平面 (w, rho)，包覆正常資料分佈",
        "4. 異常分數定義為負的決策函數值 -decision_function(Z(x))，離正常邊界越遠分數越高"
      ],
      strengths: "Recall (67.2%) 與 PR-AUC (0.513) 全面最高；增益漂移 (最難故障) 唯一具備 45% 偵測率之模型",
      weaknesses: "Precision 較低 (40.1%)，警報在月度分佈上較為分散",
      whyNeeded: "多維空間包絡能力最強，是唯一能捕捉『多通道細微角度/比例偏移』之增益漂移的神器"
    }
  ],

  // 互動式端到端流程演練情境 (5 款經典範例)
  pipelineScenarios: [
    {
      id: "scen_normal_west",
      title: "情境 A: 正常西風塔影時段 (Wind 285°, 8.5 m/s)",
      desc: "風自西面吹向測風塔。WS_100E 處於塔身尾流中，讀值偏低 10.5%。",
      raw1Hz: { ws100e: 7.6, ws100w: 8.5, ws69w: 7.8, ws38w: 6.9, wd97: 285.0 },
      stage2Feats: { pair_ratio: 0.894, pair_corr: 0.995, maxrun_active: 3, alpha: 0.12 },
      stage3Z: { pair_ratio_raw_z: -14.03, pair_ratio_strat_z: -0.92, maxrun_z: 0.2 },
      modelScores: { baseline: 0.92, iforest: 0.28, eif: 0.31, ocsvm: 0.35 },
      alertResult: "NORMAL (正常未報警)",
      explanation: "情境分層標準化成功將塔影尾流 -14σ 假異常抵銷至 -0.92σ，四個模型全部判定正常！"
    },
    {
      id: "scen_stuck_30m",
      title: "情境 B: WS_100E 感測器凍結卡值 30 分鐘",
      desc: "東臂風速計軸承卡死，數值固定在 7.42 m/s 不動，其餘感測器正常隨風波動。",
      raw1Hz: { ws100e: 7.42, ws100w: 9.1, ws69w: 8.3, ws38w: 7.2, wd97: 45.0 },
      stage2Feats: { pair_ratio: 0.815, pair_corr: 0.04, maxrun_active: 600, alpha: 0.18 },
      stage3Z: { pair_ratio_strat_z: -3.8, maxrun_z: 18.5, pair_corr_z: -8.2 },
      modelScores: { baseline: 18.5, iforest: 0.74, eif: 0.99, ocsvm: 1.0 },
      alertResult: "ALARM (異常警報發出)",
      explanation: "卡值推高 maxrun_active 達 600 秒 (18.5σ) 且 pair_corr 跌至 0.04，EIF 與 OCSVM 瞬間 100% 捕獲！"
    },
    {
      id: "scen_drift_5pct",
      title: "情境 C: WS_100W 增益漂移 +5% (校正跑掉)",
      desc: "西臂風速計因積污校正失準，讀值乘上 1.05 緩慢漂移，單通道自身波動完全正常。",
      raw1Hz: { ws100e: 8.0, ws100w: 8.4, ws69w: 7.4, ws38w: 6.5, wd97: 15.0 },
      stage2Feats: { pair_ratio: 0.952, pair_corr: 0.988, maxrun_active: 2, alpha: 0.14 },
      stage3Z: { pair_ratio_strat_z: -2.85, ws100w_mean_z: 1.2, ws100w_std_z: 0.3 },
      modelScores: { baseline: 2.85, iforest: 0.42, eif: 0.46, ocsvm: 0.88 },
      alertResult: "ALARM (OCSVM 成功捕捉)",
      explanation: "單特徵偏離僅 2.85σ，IF 與 EIF 路徑稀釋未能報警；OCSVM 藉由 300 維空間映射成功識別！"
    },
    {
      id: "scen_noise_3x",
      title: "情境 D: 100m 冗餘對劣化（雜訊放大 3 倍）",
      desc: "2021-08 真實事件模擬，感測器接觸不良導致標準差放大 3 倍，平均值幾乎不變。",
      raw1Hz: { ws100e: 8.2, ws100w: 8.1, ws69w: 7.5, ws38w: 6.6, wd97: 180.0 },
      stage2Feats: { pair_ratio: 1.01, pair_corr: 0.885, pair_std_ratio: 2.9, alpha: 0.13 },
      stage3Z: { pair_std_ratio_z: 5.4, pair_corr_z: -4.8, ti_z: 3.2 },
      modelScores: { baseline: 5.4, iforest: 0.82, eif: 0.78, ocsvm: 0.94 },
      alertResult: "ALARM (全模型警報發出)",
      explanation: "pair_corr 跌落至 0.885、std 比值飆升 5.4σ，IF/EIF/OCSVM 全部順利觸發警報！"
    },
    {
      id: "scen_calm_wind",
      title: "情境 E: 2020-09 自然靜風 (四通道停轉)",
      desc: "海面無風，四支風速計同時停在各自起動門檻（0.000, 0.235, 0.244, 0.247），風向標 360° 亂轉。",
      raw1Hz: { ws100e: 0.000, ws100w: 0.235, ws69w: 0.244, ws38w: 0.247, wd97: 120.0 },
      stage2Feats: { pair_ratio: 0.0, pair_corr: 0.0, maxrun: 600, maxrun_active: 0, calm_frac: 1.0 },
      stage3Z: { maxrun_active_z: 0.0, calm_frac_z: 2.1, usable: false },
      modelScores: { baseline: 0.1, iforest: 0.15, eif: 0.18, ocsvm: 0.2 },
      alertResult: "NORMAL (靜風正確忽略)",
      explanation: "maxrun_active 判定固定值處於起動門檻以下，不計入故障 run，成功杜絕假警報！"
    }
  ],

  // 模型性能對比完整數據 (reports/tables/model_comparison.csv)
  modelComparison: [
    { regime: "R1 (全體資料)", modelKey: "baseline_z", model: "統計基準線 (RobustZBaseline)", precision: 0.662, recall: 0.376, f1: 0.480, prAuc: 0.450, delay: 1.5, falseAlarmRate: 0.0020, trainSec: 0.1, nPred: 210 },
    { regime: "R1 (全體資料)", modelKey: "isolation_forest", model: "Isolation Forest", precision: 0.622, recall: 0.272, f1: 0.378, prAuc: 0.503, delay: 3.5, falseAlarmRate: 0.0015, trainSec: 5.4, nPred: 241 },
    { regime: "R1 (全體資料)", modelKey: "extended_iforest", model: "Extended IF (EIF)", precision: 0.731, recall: 0.409, f1: 0.524, prAuc: 0.466, delay: 1.2, falseAlarmRate: 0.0016, trainSec: 372.4, nPred: 208 },
    { regime: "R1 (全體資料)", modelKey: "ocsvm", model: "One-Class SVM (SGD Nystroem)", precision: 0.401, recall: 0.672, f1: 0.502, prAuc: 0.513, delay: 2.0, falseAlarmRate: 0.0082, trainSec: 4.8, nPred: 646 },
    { regime: "R2 (乾淨期)", modelKey: "baseline_z", model: "統計基準線 (RobustZBaseline)", precision: 0.660, recall: 0.376, f1: 0.479, prAuc: 0.447, delay: 1.5, falseAlarmRate: 0.0020, trainSec: 0.1, nPred: 212 },
    { regime: "R2 (乾淨期)", modelKey: "isolation_forest", model: "Isolation Forest", precision: 0.565, recall: 0.215, f1: 0.311, prAuc: 0.486, delay: 3.0, falseAlarmRate: 0.0015, trainSec: 3.8, nPred: 216 },
    { regime: "R2 (乾淨期)", modelKey: "extended_iforest", model: "Extended IF (EIF)", precision: 0.684, recall: 0.403, f1: 0.507, prAuc: 0.458, delay: 1.3, falseAlarmRate: 0.0018, trainSec: 396.9, nPred: 215 },
    { regime: "R2 (乾淨期)", modelKey: "ocsvm", model: "One-Class SVM (SGD Nystroem)", precision: 0.370, recall: 0.701, f1: 0.485, prAuc: 0.505, delay: 2.0, falseAlarmRate: 0.0095, trainSec: 2.2, nPred: 759 }
  ],

  // 分故障類型與嚴重度之 Recall 表現 (reports/tables/per_fault_detection.csv)
  faultDetectionR1: [
    { fault: "卡值凍結 (stuck)", levelStr: "10 分鐘 (輕)", baseline: 0.744, iforest: 0.051, eif: 1.000, ocsvm: 1.000 },
    { fault: "卡值凍結 (stuck)", levelStr: "30 分鐘 (中)", baseline: 1.000, iforest: 0.162, eif: 1.000, ocsvm: 1.000 },
    { fault: "卡值凍結 (stuck)", levelStr: "2 小時 (重)", baseline: 1.000, iforest: 0.684, eif: 1.000, ocsvm: 1.000 },
    { fault: "雜訊放大 (noise)", levelStr: "×1.5 (輕)", baseline: 0.050, iforest: 0.075, eif: 0.050, ocsvm: 0.350 },
    { fault: "雜訊放大 (noise)", levelStr: "×3.0 (中)", baseline: 0.175, iforest: 0.475, eif: 0.250, ocsvm: 0.900 },
    { fault: "雜訊放大 (noise)", levelStr: "×6.0 (重)", baseline: 0.237, iforest: 0.842, eif: 0.289, ocsvm: 1.000 },
    { fault: "增益漂移 (drift)", levelStr: "2% 偏移 (輕)", baseline: 0.054, iforest: 0.027, eif: 0.027, ocsvm: 0.108 },
    { fault: "增益漂移 (drift)", levelStr: "5% 偏移 (中)", baseline: 0.051, iforest: 0.026, eif: 0.051, ocsvm: 0.179 },
    { fault: "增益漂移 (drift)", levelStr: "10% 偏移 (重)", baseline: 0.025, iforest: 0.025, eif: 0.000, ocsvm: 0.450 }
  ],

  // 分通道冗餘夥伴對漂移/雜訊/卡值偵測率影響
  channelRedundancy: [
    { channel: "WS_100W", hasPair: "是 (配 100E)", driftRecall: 0.417, noiseRecall: 0.708, stuckRecall: 1.000 },
    { channel: "WS_100E", hasPair: "是 (配 100W)", driftRecall: 0.371, noiseRecall: 0.833, stuckRecall: 1.000 },
    { channel: "WS_69W",  hasPair: "否 (無同層配對)", driftRecall: 0.115, noiseRecall: 0.667, stuckRecall: 1.000 },
    { channel: "WS_38W",  hasPair: "否 (無同層配對)", driftRecall: 0.097, noiseRecall: 0.765, stuckRecall: 1.000 }
  ],

  // 專案圖表圖庫對照表
  figures: [
    { file: "01_availability.png", title: "圖 1: 資料可用性熱圖 (Availability Heatmap)", desc: "月 × 通道可用度矩陣。灰底標註 2020-03 與 2021-06 整月缺檔，以及 2017-10 (13.5天)、2020-11 (9.3天) 等多日停機缺口。" },
    { file: "02_tower_shadow.png", title: "圖 2: 塔影校正驗證 (Tower Shadow Mitigation)", desc: "未分層 vs 分層後在同一 Z 尺度下的對比。未分層時 280-290° 偏誤達 -14.03σ，分層後收斂至 -1.16σ，消除方向性假警報。" },
    { file: "03_monthly_pair_ratio.png", title: "圖 3: 月度 E/W 比值 mean ± sd 時序圖", desc: "明確呈現 2019-08-26 校正階躍點與 2021-05~09 離散度膨脹（sd 0.028 飆升至 0.085）與 10 月收斂回復。" },
    { file: "04_pr_curves.png", title: "圖 4: 三模型 × 兩策略 Precision-Recall 曲線", desc: "OCSVM 在全召回區間維持平緩高 PR-AUC (0.513)，IF 則在低召回區間具有極高 Precision。" },
    { file: "05_detection_limit.png", title: "圖 5: 故障偵測極限曲線 (Detection Limits)", desc: "各模型在卡值時間、雜訊倍數、漂移幅度下的 Recall 響應閾值，呈現 OCSVM 在雜訊與漂移上的壓倒性優勢。" },
    { file: "06_event_timeline.png", title: "圖 6: 66 個月月度警報率事件時間軸", desc: "完整呈現 66 個月運維警報率波動，直觀標記 2019 校正點、2020 靜風期與 2021 劣化高峰。" },
    { file: "07_case_2019_recal.png", title: "圖 7: 2019-08-26 全站重新校正個案時序", desc: "1 Hz 細部時序呈現四個通道起動門檻同步躍變與 WS_100E 出現真零之物理過程。" },
    { file: "08_case_2021_degradation.png", title: "圖 8: 2021-05~09 冗餘對劣化個案時序", desc: "1 Hz 原始序列呈現 E/W 比值雜訊散佈放大與皮爾森相關係數 (pair_corr) 明顯跌落。" },
    { file: "09_case_2020_stuck.png", title: "圖 9: 2020-09 最長固定值 Run 靜風個案時序", desc: "四支風速計同時停在各自起動門檻（0.000, 0.235, 0.244, 0.247），風向標 360° 亂轉之真靜風證據。" },
    { file: "10_changepoint_2019.png", title: "圖 10: 2019-08-26 變更點偵測證據 (Changepoint)", desc: "日級 zero_frac 階躍掃描精確鎖定 2019-08-26 當日（零值窗 0 → 1323），誤差為 0 天。" },
    { file: "11_model_comparison.png", title: "圖 11: 三模型 × 兩策略 六大指標長條圖", desc: "橫向對比 Precision、Recall、F1、PR-AUC、平均延遲、訓練耗時。" },
    { file: "12_if_param_sweep.png", title: "圖 12: Isolation Forest max_samples 調參曲線", desc: "展示 max_samples 從 256 到 65536 時 F1 與 PR-AUC 飛躍性提升，超越種子雜訊 29 倍。" },
    { file: "13_channel_redundancy.png", title: "圖 13: 通道冗餘夥伴對偵測率之影響", desc: "直觀長條圖展示有冗餘配對者（100m）漂移偵測率達 37~42%，無冗餘者僅 10~12%。" }
  ],

  // 互動式觀念挑戰題庫 (8 題精選教學考題)
  quizzes: [
    {
      id: 1,
      question: "在處理風向角度平均時，為什麼不能直接使用算術平均 (Arithmetic Mean)？",
      options: [
        "因為算術平均計算速度較慢",
        "350° 與 10° 算術平均會得到 180°（南風），但物理上兩者均為北風（平均應為 0°/360°）",
        "因為風向感測器輸出的是字串而非浮點數",
        "因為風向最大值只有 180°"
      ],
      correctIndex: 1,
      explanation: "風向具有圓形週期性（0° = 360°）。直接算術平均會讓跨越 0° 的北風（如 350° 與 10°）被錯誤平均成 180°（南風）。專案採用向量平均 atan2(mean sin, mean cos) 與 Yamartino 圓形標準差。"
    },
    {
      id: 2,
      question: "如果不做「情境分層標準化」，西風吹拂時測風塔東臂感測器 (WS_100E) 會發生什麼事？",
      options: [
        "風速會暴增 10 倍",
        "處於塔身尾流（塔影效應），風速天然偏低約 10%，會被單一全域標準化判為高達 -14σ 的巨大異常而頻繁誤報",
        "感測器會完全停止運轉並回報 0",
        "模型會自動將其忽略"
      ],
      correctIndex: 1,
      explanation: "塔影是正常的流體力學現象。如果不依風向扇區分層，西風時 WS_100E 讀值偏低會被當成嚴重感測器故障（-14.03σ）。分層後組內相互抵銷，殘留偏誤降至 -1.16σ。"
    },
    {
      id: 3,
      question: "2020-09 出現一段長達 2,291 秒的四通道固定值 run，為什麼追查後確認「不是故障」？",
      options: [
        "因為資料庫記錄損毀",
        "四支風速計剛好同時停在各自的起動門檻上，且風向標在 360° 自由晃動，此為自然靜風（Calm Wind）而非感測器卡死",
        "因為那天是國定假日停機維護",
        "因為數值超過了 75 m/s"
      ],
      correctIndex: 1,
      explanation: "真正的卡值故障會卡在任意隨機數值（軸承卡死）。四支風速計同時停在各自的起動門檻（WS_100E 0.000, WS_100W 0.235, WS_69W 0.244, WS_38W 0.247），加上風向標自由轉動，代表風力小於啟動轉矩，是典型靜風。專案據此加入 maxrun_active 排除起動門檻，最長 run 降至 28 秒。"
    },
    {
      id: 4,
      question: "為什麼本專案評估異常偵測採用「事件層級指標 (Event-Level)」而非傳統的「逐點指標 (Point-Wise)」？",
      options: [
        "因為逐點計算在 Python 裡跑太慢",
        "實務上一段 6 小時故障只要有 1 個窗被抓到，維運人員就會介入排查（算完全成功）；而 100 個孤立的逐點誤報則是維運災難",
        "因為事件層級指標不需要真實標籤",
        "因為 scikit-learn 只支援事件層級指標"
      ],
      correctIndex: 1,
      explanation: "工業現場維運的核心是「及時收到通知並出勤修復」。逐點計算會過度獎勵持續時間長的大故障、懲罰及時響應的短預警。事件層級能真實反映維運價值與誤報負擔。"
    },
    {
      id: 5,
      question: "為什麼增益漂移 (Gain Drift) 是唯一「非有冗餘感測器 (Redundant Pair) 不可」的故障類型？",
      options: [
        "因為漂移只會發生在 100m 高度",
        "因為漂移在任何單一時刻數值都在合理範圍且統計量正常，只有跟同高度的冗餘夥伴比對 (pair_ratio/pair_corr) 才能察覺偏離",
        "因為增益漂移會導致感測器輸出 NaN",
        "因為單通道無法計算標準差"
      ],
      correctIndex: 1,
      explanation: "卡值會推高 maxrun，雜訊會推高 std 與 TI，單通道自己就能被捕捉。但增益漂移只是讓讀值乘上 1.05 或 1.10，單看一支感測器完全符合大氣風速自然波動，唯有比對東西兩臂的冗餘對才能發現 3~4 倍的偵測率差距。"
    },
    {
      id: 6,
      question: "在 285,189 筆樣本的規模下，直接使用標準 OneClassSVM 會有什麼問題？專案如何解決？",
      options: [
        "標準 OCSVM 是 O(n²)~O(n³)，28.5 萬列根本跑不完；專案採用 Nystroem 300 維核近似搭配 SGDOneClassSVM 實現線性時間求解",
        "標準 OCSVM 無法吃負數特徵",
        "標準 OCSVM 只能處理二元分類",
        "專案改用深度學習神經網路取代"
      ],
      correctIndex: 0,
      explanation: "精確核 OCSVM 在大型資料集上的二次/三次時間複雜度會導致記憶體與運算崩潰。專案採用 Nystroem 線性核近似，並以子樣本做 sanity check，確認與精確 RBF 分數之 Spearman 相關係數高達 0.951。"
    },
    {
      id: 7,
      question: "Extended Isolation Forest (EIF) 相比標準 Isolation Forest，最核心的數學改進是什麼？",
      options: [
        "樹的數量從 100 棵增加到 10,000 棵",
        "切分改用隨機法向量與截距的「斜超平面 (x-p)·n <= 0」，有效切開高相關特徵形成的低維斜向流形",
        "改用神經網路梯度下降建樹",
        "將輸入資料自動轉為整數"
      ],
      correctIndex: 1,
      explanation: "標準 IF 只能沿著單一座標軸做垂直/水平切割（軸平行），逼近斜向邊界需要切許多階梯狀刀法。EIF 採用隨機方向超平面，在 78 維中 135 對高相關特徵的資料集上更有效率，合成故障 F1 提升至 0.524。"
    },
    {
      id: 8,
      question: "在真實事件驗收中，為什麼 Isolation Forest 表現出「最適合長週期緩慢劣化監控」的特性？",
      options: [
        "因為 IF 在 1% 警報預算下的 Precision 高 (0.62)，警報集中在 2021-07~09 劣化高峰期（月警報率達 2.0x 基準），且 10 月精確降回正常",
        "因為 IF 訓練秒數最慢",
        "因為 IF 的 Recall 是 100%",
        "因為 IF 不需要任何特徵輸入"
      ],
      correctIndex: 0,
      explanation: "雖然 OCSVM 在合成故障上有最高 Recall，但它的 Precision 較低 (0.40)，警報較分散。IF 的警報非常聚焦於真實異常月份，在 2021 劣化期警報率提升 2.0 倍、10 月迅速回落，是唯一通過全部 3 項模型驗收判準的贏家。"
    }
  ]
};
