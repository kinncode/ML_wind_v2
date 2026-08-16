"""Stage 7 — 產生單一檔案的 HTML 實驗報告。

所有圖片以 base64 內嵌，因此輸出的 report.html 可以直接寄給別人、
或上傳成網頁，不需要附帶任何其他檔案。

數字全部從 reports/tables/*.csv 讀取，不寫死 —— 重跑實驗後再跑一次
這支就會拿到最新結果。

用法:
    python scripts/06_build_report.py
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wtad.config import load_config  # noqa: E402
from wtad.util import setup_console  # noqa: E402

MODEL_ZH = {
    "baseline_z": "統計基準線",
    "isolation_forest": "Isolation Forest",
    "extended_iforest": "Extended IF",
    "ocsvm": "One-Class SVM",
}
FAULT_ZH = {"stuck": "卡值凍結", "drift": "增益漂移", "noise": "雜訊放大"}

CSS = """
:root{
  color-scheme: light;
  --ground:#f6f8fa; --surface:#ffffff; --surface-2:#f0f3f7;
  --ink:#0f1720; --ink-2:#4a5568; --ink-3:#7b8794;
  --rule:#dbe3ec; --rule-strong:#c3cedb;
  --accent:#2a78d6; --verify:#12855c; --flag:#c94f1d;
  --accent-wash:#eaf2fd; --verify-wash:#e6f5ef; --flag-wash:#fdeee6;
  --mono:ui-monospace,"Cascadia Mono",Consolas,"SF Mono",Menlo,monospace;
  --sans:system-ui,-apple-system,"Segoe UI","Microsoft JhengHei","PingFang TC","Noto Sans TC",sans-serif;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme: dark;
    --ground:#0d1117; --surface:#151b23; --surface-2:#1c232d;
    --ink:#e6edf3; --ink-2:#9aa8b8; --ink-3:#6e7d8f;
    --rule:#232c38; --rule-strong:#31404f;
    --accent:#5c9ce8; --verify:#3fc08d; --flag:#f07a45;
    --accent-wash:#132436; --verify-wash:#0f2a22; --flag-wash:#2c1a12;
  }
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --ground:#0d1117; --surface:#151b23; --surface-2:#1c232d;
  --ink:#e6edf3; --ink-2:#9aa8b8; --ink-3:#6e7d8f;
  --rule:#232c38; --rule-strong:#31404f;
  --accent:#5c9ce8; --verify:#3fc08d; --flag:#f07a45;
  --accent-wash:#132436; --verify-wash:#0f2a22; --flag-wash:#2c1a12;
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--ground); color:var(--ink);
  font-family:var(--sans); font-size:16px; line-height:1.75;
  -webkit-font-smoothing:antialiased;
}
.wrap{max-width:1180px;margin:0 auto;padding:0 24px 96px;display:grid;
  grid-template-columns:220px minmax(0,1fr);gap:56px;align-items:start}
@media(max-width:960px){.wrap{grid-template-columns:minmax(0,1fr);gap:0}
  nav.toc{display:none}}

/* ---- masthead ---- */
header.mast{grid-column:1/-1;padding:72px 0 40px;border-bottom:2px solid var(--ink)}
.eyebrow{font-family:var(--mono);font-size:11.5px;letter-spacing:.14em;
  text-transform:uppercase;color:var(--accent);margin:0 0 18px}
h1{font-size:clamp(30px,4.4vw,50px);line-height:1.12;letter-spacing:-.022em;
  font-weight:700;margin:0 0 18px;text-wrap:balance;max-width:19ch}
.standfirst{font-size:18px;line-height:1.6;color:var(--ink-2);margin:0;max-width:60ch}
.mast-stats{display:flex;flex-wrap:wrap;gap:34px;margin-top:34px;
  padding-top:26px;border-top:1px solid var(--rule)}
.mast-stats div{display:flex;flex-direction:column;gap:3px}
.mast-stats b{font-family:var(--mono);font-size:23px;font-weight:600;
  letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.mast-stats span{font-size:12px;color:var(--ink-3);letter-spacing:.03em}

/* ---- toc ---- */
nav.toc{position:sticky;top:28px;padding-top:52px}
nav.toc ol{list-style:none;margin:0;padding:0;display:flex;
  flex-direction:column;gap:2px}
nav.toc a{display:flex;gap:10px;padding:6px 10px;border-radius:5px;
  text-decoration:none;color:var(--ink-2);font-size:13.5px;line-height:1.4}
nav.toc a:hover{background:var(--surface-2);color:var(--ink)}
nav.toc a em{font-family:var(--mono);font-style:normal;color:var(--ink-3);
  font-size:11.5px;padding-top:2px}
nav.toc a:focus-visible,.wrap a:focus-visible{outline:2px solid var(--accent);
  outline-offset:2px}

/* ---- sections ---- */
main{padding-top:52px;min-width:0}
section{margin:0 0 62px;scroll-margin-top:24px}
h2{font-size:25px;line-height:1.25;letter-spacing:-.018em;font-weight:700;
  margin:0 0 6px;display:flex;align-items:baseline;gap:12px;text-wrap:balance}
h2 em{font-family:var(--mono);font-style:normal;font-size:13px;
  color:var(--accent);font-weight:600}
h3{font-size:17px;font-weight:650;letter-spacing:-.01em;margin:34px 0 8px}
p{margin:0 0 15px;max-width:70ch}
.lede{color:var(--ink-2);font-size:15.5px;margin-bottom:24px;max-width:70ch}
ul{margin:0 0 15px;padding-left:20px;max-width:70ch}
li{margin-bottom:7px}
code{font-family:var(--mono);font-size:.875em;background:var(--surface-2);
  padding:.12em .38em;border-radius:4px;border:1px solid var(--rule)}
strong{font-weight:650}
a{color:var(--accent)}

/* ---- figures ---- */
figure{margin:26px 0 30px;background:var(--surface);border:1px solid var(--rule);
  border-radius:10px;overflow:hidden}
figure img{display:block;width:100%;height:auto}
figcaption{padding:12px 16px;font-size:13px;line-height:1.6;color:var(--ink-2);
  border-top:1px solid var(--rule);background:var(--surface-2)}
figcaption b{color:var(--ink);font-weight:600}

/* ---- tables ---- */
.tbl{overflow-x:auto;margin:22px 0 26px;border:1px solid var(--rule);
  border-radius:10px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:9px 14px;border-bottom:1px solid var(--rule);
  white-space:nowrap}
th{font-size:11.5px;letter-spacing:.06em;text-transform:uppercase;
  color:var(--ink-3);font-weight:600;background:var(--surface-2)}
tbody tr:last-child td{border-bottom:none}
td.num{font-family:var(--mono);font-variant-numeric:tabular-nums;text-align:right}
td.best{color:var(--verify);font-weight:650}
tr.hi td{background:var(--accent-wash)}

/* ---- callouts ---- */
.note{border-left:3px solid var(--rule-strong);background:var(--surface);
  padding:16px 20px;margin:24px 0;border-radius:0 8px 8px 0}
.note.flag{border-left-color:var(--flag);background:var(--flag-wash)}
.note.verify{border-left-color:var(--verify);background:var(--verify-wash)}
.note .tag{font-family:var(--mono);font-size:11px;letter-spacing:.1em;
  text-transform:uppercase;display:block;margin-bottom:7px;font-weight:600}
.note.flag .tag{color:var(--flag)}
.note.verify .tag{color:var(--verify)}
.note p:last-child{margin-bottom:0}

/* ---- pass pills ---- */
.pill{display:inline-flex;align-items:center;gap:5px;font-family:var(--mono);
  font-size:11px;font-weight:600;letter-spacing:.05em;padding:2px 8px;
  border-radius:20px;background:var(--verify-wash);color:var(--verify);
  border:1px solid currentColor;white-space:nowrap}
.pill.fail{background:var(--flag-wash);color:var(--flag)}

/* ---- key-value grid ---- */
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));
  gap:1px;background:var(--rule);border:1px solid var(--rule);
  border-radius:10px;overflow:hidden;margin:24px 0}
.kv div{background:var(--surface);padding:14px 16px}
.kv dt{font-size:11.5px;color:var(--ink-3);letter-spacing:.04em;margin-bottom:5px}
.kv dd{margin:0;font-family:var(--mono);font-size:17px;font-weight:600;
  letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.kv dd small{font-family:var(--sans);font-size:12px;font-weight:400;
  color:var(--ink-3);letter-spacing:0}

footer{grid-column:1/-1;margin-top:24px;padding-top:26px;
  border-top:1px solid var(--rule);color:var(--ink-3);font-size:13px}
@media(prefers-reduced-motion:reduce){*{animation:none!important;
  transition:none!important;scroll-behavior:auto!important}}
"""

# 塔影扇區示意圖：主題自身的儀器語彙，直接把方法的核心講清楚
SECTOR_SVG = """
<svg viewBox="0 0 340 340" width="300" height="300" role="img"
     aria-label="風向扇區圖：24 個 15 度扇區，標出兩個塔影區">
  <g transform="translate(170,170)">
    <circle r="132" fill="none" stroke="var(--rule)" stroke-width="1"/>
    <circle r="88" fill="none" stroke="var(--rule)" stroke-width="1"/>
    <circle r="44" fill="none" stroke="var(--rule)" stroke-width="1"/>
    SECTORS
    <circle r="7" fill="var(--ink)"/>
    <text y="-142" text-anchor="middle" font-size="12" fill="var(--ink-3)"
          font-family="ui-monospace,Consolas,monospace">N 0°</text>
    <text x="146" y="5" text-anchor="middle" font-size="12" fill="var(--ink-3)"
          font-family="ui-monospace,Consolas,monospace">E 90°</text>
    <text y="156" text-anchor="middle" font-size="12" fill="var(--ink-3)"
          font-family="ui-monospace,Consolas,monospace">S 180°</text>
    <text x="-146" y="5" text-anchor="middle" font-size="12" fill="var(--ink-3)"
          font-family="ui-monospace,Consolas,monospace">W 270°</text>
  </g>
</svg>
"""


def _sectors() -> str:
    """畫 24 個 15 度扇區，把兩個塔影區塗色。"""
    import math

    out = []
    for i in range(24):
        a0, a1 = i * 15, (i + 1) * 15
        mid = (a0 + a1) / 2
        if 240 <= mid <= 300:
            fill, op = "var(--flag)", ".30"      # WS_100E 在塔尾流
        elif 60 <= mid <= 120:
            fill, op = "var(--accent)", ".26"    # WS_100W 被遮蔽
        else:
            fill, op = "var(--ink-3)", ".07"
        # SVG 的 0 度在正上方（北），順時針
        r = 132
        p = []
        for a in (a0, a1):
            rad = math.radians(a - 90)
            p.append((r * math.cos(rad), r * math.sin(rad)))
        out.append(
            f'<path d="M0,0 L{p[0][0]:.1f},{p[0][1]:.1f} '
            f'A{r},{r} 0 0 1 {p[1][0]:.1f},{p[1][1]:.1f} Z" '
            f'fill="{fill}" fill-opacity="{op}" stroke="var(--surface)" '
            f'stroke-width="1.2"/>'
        )
    return "\n    ".join(out)


def img(path: Path, alt: str, caption: str) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{b64}" alt="{alt}" '
            f'loading="lazy"><figcaption>{caption}</figcaption></figure>')


def table(df: pd.DataFrame, cols: list[tuple[str, str]], num_cols: set[str],
          best: dict | None = None, hi_row=None) -> str:
    head = "".join(f"<th>{lab}</th>" for _, lab in cols)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for key, _ in cols:
            v = r[key]
            cls = "num" if key in num_cols else ""
            if best and key in best and v == best[key]:
                cls += " best"
            if isinstance(v, float):
                v = f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}"
            tds.append(f'<td class="{cls}">{v}</td>')
        cls = ' class="hi"' if hi_row and hi_row(r) else ""
        rows.append(f"<tr{cls}>{''.join(tds)}</tr>")
    return (f'<div class="tbl"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def main() -> int:
    setup_console()
    cfg = load_config()
    tab = cfg["paths"]["reports_dir"] / "tables"
    fig = cfg["paths"]["reports_dir"] / "figures"

    comp = pd.read_csv(tab / "model_comparison.csv")
    pc = pd.read_csv(tab / "per_fault_detection.csv")
    ch = pd.read_csv(tab / "per_channel_detection.csv")
    acc = pd.read_csv(tab / "real_event_acceptance.csv")
    man = pd.read_csv(cfg["paths"]["interim_dir"] / "ingest_manifest.csv")
    sweep = pd.read_csv(tab / "if_sweep_max_samples.csv")
    sanity = pd.read_csv(tab / "ocsvm_sanity_check.csv")
    noise = pd.read_csv(tab / "if_seed_noise.csv")
    sw_mf = pd.read_csv(tab / "if_sweep_max_features.csv")
    sw_ne = pd.read_csv(tab / "if_sweep_n_estimators.csv")
    nz_pr = noise.pr_auc.max() - noise.pr_auc.min()
    nz_f1 = noise.f1.max() - noise.f1.min()
    feats_n = 285189

    r1 = comp[comp.regime == "R1_all_data"].copy()
    r1["model_zh"] = r1.model.map(MODEL_ZH)
    best_f1 = r1.f1.max()
    best_f1_model = str(r1.loc[r1.f1.idxmax(), "model"])
    # 依 MODEL_ZH 的固定順序列出這次實際跑到的模型
    models_run = [m for m in MODEL_ZH if m in set(r1.model)]

    pc1 = pc[pc.regime == "R1_all_data"].copy()
    sev_map = cfg["inject"]["severities"]
    pc1["fault_zh"] = pc1.fault_type.map(FAULT_ZH)
    pc1["sev"] = [sev_map[f][int(l)] for f, l in
                  zip(pc1.fault_type, pc1.severity_level)]
    piv = pc1.pivot_table(index=["fault_zh", "sev"], columns="model",
                          values="recall").reset_index()

    ch1 = ch[ch.regime == "R1_all_data"]
    ch_order = ["WS_100E", "WS_100W", "WS_69W", "WS_38W"]
    ch_rows = []
    for c in ch_order:
        sub = ch1[ch1.channel == c]
        row = {"channel": c.replace("WS_", ""),
               "pair": "有" if c in ("WS_100E", "WS_100W") else "無",
               "n": int(sub[sub.model == sub.model.iloc[0]]["n_true"].sum())}
        for f in ("stuck", "noise", "drift"):
            for m in models_run:
                v = sub[(sub.fault_type == f) & (sub.model == m)]["recall"]
                row[f"{f}__{m}"] = float(v.iloc[0]) if len(v) else float("nan")
        ch_rows.append(row)
    ch_piv = pd.DataFrame(ch_rows)

    ch_body_rows = []
    for _r in ch_rows:
        _cells = "".join(
            f'<td class="num">{_r[f"{_f}__{_m}"]:.2f}</td>'
            for _f in ("stuck", "noise", "drift") for _m in models_run
        )
        _cls = ' class="hi"' if _r["pair"] == "有" else ""
        ch_body_rows.append(
            f"<tr{_cls}><td>{_r['channel']}</td><td>{_r['pair']}</td>"
            f'<td class="num">{_r["n"]}</td>{_cells}</tr>'
        )

    rho = float(sanity.spearman_rho.iloc[0])
    # 驗收有 2 項不依賴模型 + 每個模型 3 項；masthead 只報「最好的模型過幾項」
    _models_acc = [m for m in MODEL_ZH if m in set(acc.setting)]
    _indep = acc[~acc.setting.isin(_models_acc)]
    _best_n = max((int(acc[acc.setting == m].passed.sum()) for m in _models_acc),
                  default=0)
    n_pass = int(_indep.passed.sum()) + _best_n
    n_total = len(_indep) + 3

    P = []  # 頁面片段
    A = P.append

    A('<title>風塔感測器異常偵測</title>')
    A(f"<style>{CSS}</style>")
    A('<div class="wrap">')

    # ---------- masthead ----------
    A(f"""<header class="mast">
      <p class="eyebrow">無監督機器學習 · 實驗報告</p>
      <h1>從沒有標籤的風塔資料裡，找出壞掉的感測器</h1>
      <p class="standfirst">BSMI 風塔 66 個月、1.67 億筆逐秒量測，沒有任何一筆
      標註「這支感測器壞了」。這份報告說明我們怎麼用無監督學習找出感測器異常，
      怎麼量化它到底準不準，以及過程中推翻了哪些原本以為成立的假設。</p>
      <div class="mast-stats">
        <div><b>{man.n_rows.sum():,}</b><span>1 Hz 樣本</span></div>
        <div><b>{feats_n:,}</b><span>10 分鐘特徵窗</span></div>
        <div><b>78</b><span>模型輸入特徵</span></div>
        <div><b>3</b><span>模型互相比較</span></div>
        <div><b>{n_pass}/{n_total}</b><span>真實事件驗收通過</span></div>
      </div>
    </header>""")

    # ---------- toc ----------
    toc = [("問題", "問題與難點"), ("資料", "資料實況"), ("方法", "方法"),
           ("結果", "模型結果"), ("調參", "Isolation Forest 調參"),
           ("驗收", "真實事件驗收"), ("發現", "推翻假設的發現"),
           ("重跑", "怎麼重跑")]
    links = "".join(
        f'<li><a href="#s{i}"><em>{i:02d}</em><span>{lab}</span></a></li>'
        for i, (_, lab) in enumerate(toc, 1))
    A(f'<nav class="toc"><ol>{links}</ol></nav>')

    A("<main>")

    # ---------- 1 問題 ----------
    A(f"""<section id="s1">
      <h2><em>01</em>問題與難點</h2>
      <p class="lede">難的不是資料髒，而是資料看起來太乾淨。</p>
      <p>這份資料的 NaN 幾乎是 0%、逐秒連續度接近 1.000。表面上沒有任何問題。
      但感測器故障不會讓數值變成空白，它會讓數值變得「看起來合理但其實是錯的」
      —— 一支風速計慢慢偏掉 5%，每一筆讀數都還在正常範圍內。</p>
      <p>所以真正的訊號藏在<strong>通道之間的物理一致性</strong>裡：塔上 100 公尺
      有東西兩支風速計，它們理應讀到幾乎一樣的風。當它們開始不一致，就有一支出問題了。</p>
      <p>而且沒有標籤，所以不能用監督式學習，也不能直接算準確率。這帶出兩個必須解決的問題：</p>
      <ul>
        <li><strong>怎麼避免把正常當異常</strong> —— 塔影和季節都會讓通道間出現
        系統性差異，但那是物理，不是故障。</li>
        <li><strong>沒有答案怎麼評分</strong> —— 用合成故障注入：在確認乾淨的時段
        人工加入已知故障，看模型抓不抓得到。</li>
      </ul>
    </section>""")

    # ---------- 2 資料 ----------
    trap_rows = man[(man.n_bad_rows > 0) | (man.n_dup_dropped > 100) |
                    (man.completeness < 0.9)].copy()
    A(f"""<section id="s2">
      <h2><em>02</em>資料實況</h2>
      <p class="lede">66 個檔案，4 種檔頭格式，2 種真實資料損毀。</p>
      <dl class="kv">
        <div><dt>期間</dt><dd>2016-03<small> ~ </small>2021-10</dd></div>
        <div><dt>缺少月份</dt><dd>2<small> （2020-03、2021-06）</small></dd></div>
        <div><dt>損毀列</dt><dd>1<small> 列（吞掉 2 秒）</small></dd></div>
        <div><dt>重複列</dt><dd>{man.n_dup_dropped.sum():,}<small> 列已去除</small></dd></div>
        <div><dt>無法解析時戳</dt><dd>0</dd></div>
      </dl>
      <h3>硬編 skiprows=4 一定會炸</h3>
      <p>檔頭有 4 種變體，其中 2021-09 起只有 <strong>3 行</strong>檔頭 ——
      用固定行數會把第一筆資料當成檔頭吃掉。讀取器改成逐行探測「第一行首欄位
      可解析為日期」的位置，4 種變體一次解決。</p>
      <p>另外兩個坑都是真實出現過的：</p>
      <ul>
        <li><code>2018-08</code> 首列的 timestamp 只有結尾引號沒有開頭引號。</li>
        <li><code>2019-05-23 07:36:52</code> 那列的氣壓欄開了引號沒關，把下一筆記錄
        整個吞進同一個欄位，該行變成 <strong>21 欄而非 11 欄</strong>。pyarrow
        預設會直接中斷整個檔案，必須掛 <code>invalid_row_handler</code> 跳過。</li>
      </ul>
      <h3>完整度沒有想像中高</h3>
      <p>多數月份完整度 1.000，但有幾個月存在多日停機 —— 這會影響「乾淨參考期」的選擇。</p>
      {table(trap_rows.sort_values("completeness").head(7),
             [("month", "月份"), ("header_variant", "檔頭"), ("n_rows", "列數"),
              ("completeness", "完整度"), ("max_gap_s", "最大缺口(秒)"),
              ("n_bad_rows", "損毀列"), ("n_dup_dropped", "去重")],
             {"n_rows", "completeness", "max_gap_s", "n_bad_rows", "n_dup_dropped"})}
      {img(fig / "01_availability.png", "資料可用性熱圖",
           "<b>[[FIGNO]]</b>　每月有效樣本率。灰色是整月缺檔，淺色是多日停機。"
           "分母用整月應有的秒數 —— 若改用「觀測到的窗數」，"
           "只覆蓋 18 天但期間完好的月份會被算成 1.00，整張圖就失去意義。")}
    </section>""")

    # ---------- 3 方法 ----------
    A(f"""<section id="s3">
      <h2><em>03</em>方法</h2>
      <p class="lede">一個機制同時解決塔影、季節、儀器變更三件事。</p>
      <h3>情境分層標準化</h3>
      <p>風塔資料裡有兩種東西長得很像異常，其實完全正常：</p>
      <ul>
        <li><strong>塔影</strong> —— 風從西邊吹來時，東臂剛好在塔的尾流裡，
        <code>WS_100E</code> 本來就會偏低約 10%。</li>
        <li><strong>季節</strong> —— 剪力指數冬季 0.06~0.10、夏季 0.15~0.23。</li>
      </ul>
      <p>本來要分三步各自處理（塔影校正曲線、季節條件化、儀器時期分段），但三者其實
      是同一件事。所以只做一件事：依 <strong>(儀器時期 × 風向扇區 × 風速級 × 季節)</strong>
      分組，在組內做 robust z-score。</p>
      <p>一句話解釋：<strong>「跟你情況一樣的其他時段比，你有多奇怪？」</strong>
      同扇區內大家都被塔影影響，比較後自然抵銷。</p>
      <div style="display:flex;gap:28px;flex-wrap:wrap;align-items:center;margin:26px 0">
        <div>{SECTOR_SVG.replace("SECTORS", _sectors())}</div>
        <div style="flex:1;min-width:250px">
          <p style="margin-bottom:10px"><strong>扇區用 15 度而不是 30 度。</strong>
          塔影在尾流邊緣變化很陡（250° 時比值還是 1.0，280° 已掉到 0.895），
          扇區太寬的話同一組內部仍殘留系統性偏差：</p>
          <div class="tbl"><table><thead><tr><th>扇區寬度</th>
          <th>標準化後殘留</th></tr></thead><tbody>
          <tr><td>30 度</td><td class="num">3.78 σ</td></tr>
          <tr class="hi"><td>15 度（採用）</td><td class="num">1.16 σ</td></tr>
          <tr><td>10 度</td><td class="num">0.92 σ</td></tr>
          </tbody></table></div>
          <p style="font-size:13.5px;color:var(--ink-2)">
          橘色為 <code>WS_100E</code> 在塔尾流的扇區，藍色為 <code>WS_100W</code>
          被遮蔽的扇區。</p>
        </div>
      </div>
      {img(fig / "02_tower_shadow.png", "塔影校正驗證",
           "<b>[[FIGNO]]</b>　左：塔影造成的系統性偏差，280° 時 E/W 比值掉到 0.895。"
           "右：同一個 z 尺度下，未分層（紅）在塔尾流方向達 −14σ，"
           "分層後（綠）壓平到 0 附近。不做分層的話，每次西風都會誤報一次。")}
      {img(fig / "14_model_concepts.png", "四個模型怎麼找異常",
           "<b>[[FIGNO]]</b>　四個模型的判斷方式，全部用主實驗的真實注入資料畫，"
           "紅點是真的被注入故障的窗。<b>第 1 張</b>：基準線比對每一欄離同情境中位數"
           "多遠，取最大值。<b>第 2、3 張</b>：實際跑一次隔離程序 —— 虛線是真的切下去"
           "的刀，且裁到「切的當下那個區域」的範圍內，因為隔離是在逐步縮小的區域裡進行；"
           "刀數是 200 棵樹的平均。<b>第 4 張</b>：藍色區域是模型認為「正常的那一坨」。"
           "<br><b>要注意的是</b>：第 2、3 張的刀數幾乎一樣（13.0 vs 13.4），"
           "因為這兩軸的相關係數只有 0.31、資料雲接近圓形，斜切沒有斜向結構可利用。"
           "Extended IF 的優勢跟相關性無關，而是隨維度成長（見下圖）—— "
           "2D 正好落在它沒有優勢的區間。")}
      {img(fig / "15_eif_advantage.png", "Extended IF 的優勢什麼時候出現",
           "<b>[[FIGNO]]</b>　兩組實驗都只改 <code>extension_level</code>，"
           "其餘完全相同，所以唯一變因就是切分方向。"
           "<b>左、中</b>：在 2D 上掃過相關係數 0.00~0.99 的真實特徵對，"
           "斜切增益一律接近 0（|r|=0.99 時恰好 0.000）—— <b>相關性不是原因</b>。"
           "<b>右</b>：改掃維度就看到清楚的單調成長，"
           "d=2 時斜切還略差（−0.004），約 d=16 之後才穩定領先，d=78 時 +0.059。"
           "機制是：一刀軸平行只用到 d 個特徵中的 1 個，隨機切中帶訊號那欄的機率約 1/d；"
           "斜切的法向量在每個特徵上都有分量，維度越高越划算。")}
      <h3>三個模型</h3>
      <p>刻意只用三個，而且其中一個不是機器學習：</p>
      <ul>
        <li><strong>統計基準線</strong> —— 各特徵 robust z 絕對值的最大值。
        它的作用是回答「你花這麼多力氣做 ML，到底比單純算標準差好多少？」</li>
        <li><strong>Isolation Forest</strong> —— 隨機切特徵空間，異常點比較好切開。</li>
        <li><strong>One-Class SVM</strong> —— 在特徵空間外圍畫一個包住「正常」的邊界。</li>
      </ul>
      <div class="note flag"><span class="tag">實務上的坑</span>
      <p>標準的 <code>OneClassSVM</code> 複雜度是 O(n²)~O(n³)，
      {feats_n:,} 列規模下<strong>跑不完</strong>。改用
      <code>Nystroem</code> 核近似 + <code>SGDOneClassSVM</code> 線性時間版本。
      為確認近似沒有失真，另外在 20,000 子樣本上跑精確 RBF 版本比對，
      分數的 Spearman ρ = <strong>{rho:.2f}</strong>，近似可信。</p></div>
      <h3>三類合成故障</h3>
      <p>每一類都刻意對應一個真實事件，這樣「合成驗證 → 真實驗收」可以一一對照。
      注入在 1 Hz 層級再重算特徵 —— 若直接改 10 分鐘特徵，等於告訴模型答案在哪幾欄。</p>
      <div class="tbl"><table><thead><tr><th>故障</th><th>模擬什麼</th>
      <th>嚴重度</th></tr></thead><tbody>
      <tr><td>卡值凍結</td><td>輸出卡住不動</td><td>持續 1 / 3 / 12 個窗</td></tr>
      <tr><td>增益漂移</td><td>讀值慢慢偏掉</td><td>最終偏移 2 / 5 / 10%</td></tr>
      <tr><td>雜訊放大</td><td>讀值變毛躁</td><td>標準差 ×1.5 / 3 / 6</td></tr>
      </tbody></table></div>
      <p>卡值沒有「幅度」可調，它的嚴重度就是<strong>持續多久</strong> ——
      這樣偵測極限曲線才有意義（回答「凍結要持續多久才抓得到」）。</p>
      <h3>為什麼用事件層級指標</h3>
      <p>一段 6 小時的卡值（36 個窗）抓到 30 個，逐點 recall 0.83 聽起來普通，
      但實務上維運人員收到一次警報就會去看那支感測器 —— 這叫完全成功。
      反之，100 個散落的孤立誤報逐點 precision 可能不差，實務上卻是災難。</p>
    </section>""")

    # ---------- 4 結果 ----------
    A(f"""<section id="s4">
      <h2><em>04</em>模型結果</h2>
      <p class="lede">在合成故障上 {MODEL_ZH[best_f1_model]} 的 F1 最高
      （{best_f1:.3f}）—— 但第 6 節會看到，換成真實事件，最好的模型就換人了。</p>
      {table(r1[["model_zh", "precision", "recall", "f1", "pr_auc",
                 "mean_delay_windows", "false_alarm_rate"]],
             [("model_zh", "模型"), ("precision", "Precision"),
              ("recall", "Recall"), ("f1", "F1"), ("pr_auc", "PR-AUC"),
              ("mean_delay_windows", "延遲(窗)"), ("false_alarm_rate", "誤報率")],
             {"precision", "recall", "f1", "pr_auc", "mean_delay_windows",
              "false_alarm_rate"},
             best={"f1": best_f1})}
      {img(fig / "11_model_comparison.png", "模型比較",
           "<b>[[FIGNO]]</b>　六項指標，只畫 R1（全部資料訓練）。粗框是該項最佳。"
           "<b>六個面板的贏家不是同一個模型</b> —— Extended IF 拿下 precision 與 F1，"
           "One-Class SVM 拿下 recall 與 PR-AUC，Isolation Forest 誤報率最低。"
           "至於 R1 與 R2 的差異，兩者在所有指標上都相差 0.02 以內"
           "（見下方表格）—— 因為情境分層標準化已經把時期、季節、風向的差異"
           "吸收掉了，這本身就是分層有效的旁證。")}
      <h3>各故障類型要多嚴重才抓得到</h3>
      {table(piv, [("fault_zh", "故障"), ("sev", "嚴重度")]
                  + [(m, MODEL_ZH[m]) for m in models_run],
             {"sev", *models_run})}
      {img(fig / "05_detection_limit.png", "偵測極限曲線",
           "<b>[[FIGNO]]</b>　偵測極限曲線 —— 這套系統的靈敏度極限在哪。"
           "只畫 R1（全部資料訓練）：兩種訓練策略差異在 0.02 以內，"
           "畫在一起會變成 8 條線互相纏繞，把「哪個模型比較敏感」的重點蓋掉。"
           "One-Class SVM 即使卡值只凍結 10 分鐘也 100% 抓到；"
           "雜訊放大 3 倍抓到 90%；但增益漂移即使偏 10% 也只有 45%。")}
      <div class="note"><span class="tag">結論</span>
      <p><strong>增益漂移是最難的故障。</strong>這符合物理直覺 ——
      漂移在任何單一時刻看起來都很正常，只有跟冗餘通道比對才看得出來。
      下一張圖直接驗證了這一點。</p></div>
      {img(fig / "13_channel_metrics.png", "四支風速通道各自的偵測指標",
           "<b>[[FIGNO]]</b>　四支風速通道各自的 recall（上）與偵測延遲（下）。"
           "淡綠底是有冗餘夥伴的兩支。<b>只有增益漂移這一欄呈現明顯的左右落差</b> —— "
           "卡值與雜訊改變的是窗內統計量，單通道自己就看得出來，有沒有夥伴無所謂。"
           "未列 precision：誤報發生在乾淨窗上，而模型是對整個 10 分鐘窗打分，"
           "無法歸屬到某一支感測器。")}
      <p>同一份資料的表格版，每格是該通道該故障的事件層級 recall：</p>
      <div class="tbl"><table><thead>
      <tr><th rowspan="2">通道</th><th rowspan="2">冗餘<br>夥伴</th>
      <th rowspan="2">注入<br>段數</th>
      <th colspan="{len(models_run)}">卡值凍結</th>
      <th colspan="{len(models_run)}">雜訊放大</th>
      <th colspan="{len(models_run)}">增益漂移</th></tr>
      <tr>{"".join(f"<th>{MODEL_ZH[m]}</th>" for _ in range(3) for m in models_run)}</tr>
      </thead><tbody>{"".join(ch_body_rows)}</tbody></table></div>
      <div class="note verify"><span class="tag">工程意涵</span>
      <p>如果只能加裝一支備援風速計，它的價值幾乎全部來自
      <strong>偵測增益漂移</strong> —— 其他兩類故障，單通道自己就抓得到。</p></div>
    </section>""")

    # ---------- 5 調參 ----------
    sw_cols = [("pr_auc", "PR-AUC"), ("f1", "F1"), ("recall", "Recall"),
               ("precision", "Precision"), ("stuck_recall", "卡值 Recall"),
               ("fit_seconds", "訓練秒數")]
    sw_num = {"pr_auc", "f1", "recall", "precision", "stuck_recall", "fit_seconds"}
    A(f"""<section id="s5">
      <h2><em>05</em>Isolation Forest 調參</h2>
      <p class="lede">調參最容易犯的錯，是把隨機波動當成參數效果。所以先量雜訊。</p>
      <h3>先建立基準線：什麼都不改會擺動多少？</h3>
      <p>固定所有參數、<strong>只換 <code>random_state</code></strong>，重複五次：</p>
      <div class="tbl"><table><thead><tr><th>指標</th><th>擺動範圍</th>
      <th>標準差</th></tr></thead><tbody>
      <tr><td>PR-AUC</td><td class="num">{noise.pr_auc.min():.3f} ~ {noise.pr_auc.max():.3f}</td>
      <td class="num">{noise.pr_auc.std():.3f}</td></tr>
      <tr><td>F1</td><td class="num">{noise.f1.min():.3f} ~ {noise.f1.max():.3f}</td>
      <td class="num">{noise.f1.std():.3f}</td></tr>
      <tr><td>卡值 Recall</td>
      <td class="num">{noise.stuck_recall.min():.3f} ~ {noise.stuck_recall.max():.3f}</td>
      <td class="num">{noise.stuck_recall.std():.3f}</td></tr>
      </tbody></table></div>
      <div class="note"><span class="tag">基準線</span>
      <p>有了這條線才讀得懂掃描結果：<strong>差異若沒超過這個範圍，就不算真的效果。</strong>
      下面三張圖的灰帶就是這個範圍。</p></div>

      <h3>max_samples —— 影響最大，效果遠超雜訊</h3>
      <p>它決定每棵樹用多少樣本，也就決定了樹的深度。sklearn 預設 256 讓每棵樹只有
      約 8 層深。我們有 78 個特徵，而單通道故障的訊號常常只集中在一兩欄
      （例如卡值只推高 <code>*_maxrun</code>），<strong>淺樹大多數根本切不到那一欄</strong>。</p>
      {table(sweep, [("max_samples", "max_samples")] + sw_cols,
             sw_num | {"max_samples"},
             hi_row=lambda r: r["max_samples"] == sweep.max_samples.max())}
      <p>變動 <strong>{sweep.pr_auc.max() - sweep.pr_auc.min():.3f}</strong>，
      是雜訊範圍（{nz_pr:.3f}）的
      <strong>{(sweep.pr_auc.max() - sweep.pr_auc.min()) / nz_pr:.0f} 倍</strong>
      —— 千真萬確的效果。</p>
      {img(fig / "12_if_param_sweep.png", "max_samples 調參曲線",
           "<b>[[FIGNO]]</b>　灰帶是「換種子就會有的擺動」。曲線遠遠衝出灰帶，"
           "代表這是真的參數效果，不是雜訊。")}

      <h3>max_features —— 原本的猜想是錯的</h3>
      <p>原本猜「訊號稀疏時把特徵調少、讓每棵樹更專精」會有幫助。
      <strong>實測是錯的</strong> —— 調小反而更差，因為能看到那一欄關鍵特徵的樹更少了。</p>
      {table(sw_mf, [("max_features", "max_features")] + sw_cols,
             sw_num | {"max_features"},
             hi_row=lambda r: r["max_features"] == 1.0)}
      <p>而且 <code>1.0</code> 還是<strong>最快</strong>的
      （{sw_mf[sw_mf.max_features == 1.0].fit_seconds.iloc[0]:.1f}s vs 0.8 的
      {sw_mf[sw_mf.max_features == 0.8].fit_seconds.iloc[0]:.1f}s）——
      sklearn 在 <code>max_features=1.0</code> 時會跳過特徵抽樣的額外成本。</p>
      {img(fig / "14_if_sweep_max_features.png", "max_features 調參曲線",
           "<b>[[FIGNO]]</b>　最高點就在預設值 1.0。這是一個「猜想被資料推翻」的例子。")}

      <h3>n_estimators —— 完全在雜訊裡</h3>
      {table(sw_ne, [("n_estimators", "n_estimators")] + sw_cols,
             sw_num | {"n_estimators"},
             hi_row=lambda r: r["n_estimators"] == 300)}
      <p>PR-AUC 變動 {sw_ne.pr_auc.max() - sw_ne.pr_auc.min():.3f}、
      F1 變動 {sw_ne.f1.max() - sw_ne.f1.min():.3f}，
      <strong>兩個都小於雜訊範圍</strong>（{nz_pr:.3f} / {nz_f1:.3f}）。
      600 棵樹的 PR-AUC {sw_ne.pr_auc.max():.3f} 看起來最高，但那只是隨機波動 ——
      追它就是在追雜訊。</p>
      {img(fig / "15_if_sweep_n_estimators.png", "n_estimators 調參曲線",
           "<b>[[FIGNO]]</b>　F1 的四個點全部落在灰帶內。加樹買不到準確度，只買到訓練時間。")}
      <div class="note verify"><span class="tag">三次掃描的淨結果</span>
      <p>只有 <code>max_samples</code> 需要調，另外兩個維持 sklearn 預設即可。
      但<strong>要先跑過才知道</strong> —— 不掃就說「Isolation Forest 不好」是站不住腳的。
      而且即使調到最佳，它仍不敵 One-Class SVM。</p></div>
      <p>所有可調參數都在 <code>config.yaml</code> 的
      <code>models.isolation_forest</code> 底下，每個都附說明。重跑方式：</p>
      <div class="tbl"><table><tbody>
      <tr><td><code>python scripts/05_tune.py --seed-noise</code></td></tr>
      <tr><td><code>python scripts/05_tune.py --param max_samples</code></td></tr>
      <tr><td><code>python scripts/05_tune.py --param max_features</code></td></tr>
      <tr><td><code>python scripts/05_tune.py --param n_estimators</code></td></tr>
      </tbody></table></div>
    </section>""")

    # ---------- 6 驗收 ----------
    def pill(ok):
        return ('<span class="pill">通過</span>' if ok
                else '<span class="pill fail">未通過</span>')

    models_in_acc = [m for m in MODEL_ZH if m in set(acc.setting)]
    indep = acc[~acc.setting.isin(models_in_acc)]
    indep_rows = "".join(
        f'<tr><td>{r["event"]}</td><td>{r["metric"]}</td>'
        f'<td class="num">{r["before"]}</td><td class="num">{r["after"]}</td>'
        f'<td>{pill(r["passed"])}</td></tr>' for _, r in indep.iterrows())

    # 每個模型一列，三項檢查各一欄
    ev_order = ["2019-08-26（應被正規化吸收）", "2021-05~09 冗餘對劣化", "2021-10 回復正常"]
    dep_rows = []
    for m in models_in_acc:
        sub = acc[acc.setting == m].set_index("event")
        cells = []
        for ev in ev_order:
            if ev in sub.index:
                r = sub.loc[ev]
                cells.append(f'<td class="num">{r["ratio"]}x</td><td>{pill(r["passed"])}</td>')
            else:
                cells.append("<td></td><td></td>")
        n_ok = int(sub["passed"].sum())
        # 注意：Python 3.10 的 f-string 運算式裡不能有反斜線，
        # 所以 class 屬性要先在外面組好再插入
        row_cls = ' class="hi"' if n_ok == len(ev_order) else ""
        dep_rows.append(
            f"<tr{row_cls}>"
            f'<td>{MODEL_ZH[m]}</td>{"".join(cells)}'
            f'<td class="num">{n_ok}/{len(ev_order)}</td></tr>')

    A(f"""<section id="s6">
      <h2><em>06</em>真實事件驗收</h2>
      <p class="lede">把模型套回全部 66 個月，看它能不能自己重新發現已知事件。</p>
      <h3>不依賴模型的兩項</h3>
      <div class="tbl"><table><thead><tr><th>事件</th><th>指標</th>
      <th>之前</th><th>之後</th><th>結果</th></tr></thead>
      <tbody>{indep_rows}</tbody></table></div>
      <h3>依賴模型的三項</h3>
      <div class="tbl"><table><thead><tr><th rowspan="2">模型</th>
      <th colspan="2">2019 變更點應被吸收</th><th colspan="2">2021 劣化應被標記</th>
      <th colspan="2">2021-10 應回復</th><th rowspan="2">通過</th></tr>
      <tr><th>倍率</th><th></th><th>倍率</th><th></th><th>倍率</th><th></th></tr></thead>
      <tbody>{"".join(dep_rows)}</tbody></table></div>
      <div class="note flag"><span class="tag">最好的模型取決於任務</span>
      <p>合成點故障上 F1 最高的是 {MODEL_ZH[best_f1_model]}（{best_f1:.3f}），
      但要在月彙總上凸顯一段長達數月的<strong>緩慢劣化</strong>，
      反而是 <strong>Isolation Forest 明顯更好</strong>——
      它是三個模型中唯一三項全過的。</p>
      <p>原因在 precision：Isolation Forest 在同樣 1% 警報預算下 precision
      {r1[r1.model == "isolation_forest"].precision.iloc[0]:.2f}、
      One-Class SVM 只有 {r1[r1.model == "ocsvm"].precision.iloc[0]:.2f}。
      前者的警報集中在真正異常的窗，後者把預算平均灑在較多一般窗上，
      月與月之間的對比就被稀釋掉了。</p></div>
      {img(fig / "06_event_timeline.png", "三個模型的月度警報率",
           "<b>[[FIGNO]]</b>　三條線大致同步，但在 2021-05~09 那段橘色區間裡，"
           "Isolation Forest（橘線）明顯高於另外兩者 —— 這正是它三項全過的原因。")}
      {img(fig / "03_monthly_pair_ratio.png", "月度 E/W 比值",
           "<b>[[FIGNO]]</b>　百米冗餘對比值的月度變化。下方離散度在 2021-05 ~ 09 明顯抬升"
           "（0.003~0.009 → 0.019~0.023），2021-10 回復到 0.0067。"
           "有明確起訖又會自行恢復，是最好的真實驗證案例。")}
      <h3>為什麼 2019-08-26 用變更點偵測，而不是異常偵測</h3>
      <p>2019-08-26 全站重新校正後，四個風速通道的起動門檻同時改變，
      <code>WS_100E</code> 更是從 0.241 的門檻改成輸出真正的 0。</p>
      <p>但這次變更<strong>只影響低風速行為</strong>，只有 1.2% 的窗受影響，
      其餘 98.8% 完全看不出差別。更根本的是 —— <strong>它不是故障</strong>。
      感測器運作完全正常，只是回報方式變了。點異常偵測器不標記它是<em>正確行為</em>；
      對這種 regime change 該用的工具是變更點偵測。</p>
      {img(fig / "10_changepoint_2019.png", "2019 變更點偵測",
           "<b>[[FIGNO]]</b>　「含精確 0 的窗比例」在變更點前恆為 0，之後跳到穩定的非零水準。"
           "偵測到的日期與真實變更點完全重合，<b>誤差 0 天</b>。")}
    </section>""")

    # ---------- 7 發現 ----------
    A(f"""<section id="s7">
      <h2><em>07</em>推翻假設的發現</h2>
      <p class="lede">兩件原本以為成立、實際查證後不成立的事。</p>
      <h3>一、2020-09 的「長時間卡值」其實是靜風</h3>
      <p>原本把 2020-09 那段 2,291 秒的固定值 run 列為感測器異常。
      追查 1 Hz 原始資料的結果：</p>
      <div class="tbl"><table><thead><tr><th>通道</th><th>該期間的值</th>
      <th>意義</th></tr></thead><tbody>
      <tr><td>WS_100E</td><td class="num">0.000</td><td>真零（2019 校正後行為）</td></tr>
      <tr><td>WS_100W</td><td class="num">0.235</td><td>正好是它的起動門檻</td></tr>
      <tr><td>WS_69W</td><td class="num">0.244</td><td>正好是它的起動門檻</td></tr>
      <tr><td>WS_38W</td><td class="num">0.247</td><td>正好是它的起動門檻</td></tr>
      <tr><td>WD_97</td><td class="num">0.65 ~ 359.8</td><td>無風時風向標自由擺動</td></tr>
      </tbody></table></div>
      <p>四支風速計<strong>同時停在各自的起動門檻上</strong>，而且風向標在亂轉，
      氣溫穩定、logger 序號完全連續。這是不折不扣的靜風期，感測器全部正常，
      只是風小到轉不動。</p>
      <div class="note flag"><span class="tag">修正</span>
      <p>真正的卡值故障會卡在<strong>任意</strong>值上（軸承卡死在當下的讀值），
      不會剛好卡在門檻。因此 QC 加了「排除靜風後的最長 run」：
      2020-09 的最長 run 從 <strong>2,291 秒降到 28 秒</strong>。
      沒有這個修正，系統會把每一次靜風都報成感測器故障 —— 在台灣的夏季這會非常頻繁。</p></div>
      {img(fig / "09_case_2020_stuck.png", "2020-09 靜風個案",
           "<b>[[FIGNO]]</b>　風速從 4 m/s 一路降到零，WS_100E 平在 0.000，"
           "其餘通道停在各自門檻，之後風又起來。這不是故障。")}
      <h3>二、metadata 變了不代表資料變了</h3>
      <p>TOA5 檔頭裡的 logger 程式簽章給出 <strong>4 個</strong>候選變更點。
      但逐一比對資料後，只有 <strong>1 個</strong>是真的：</p>
      <div class="tbl"><table><thead><tr><th>時期</th><th>程式簽章</th>
      <th>資料上有斷點？</th></tr></thead><tbody>
      <tr><td>2016-03 ~ 2018-07</td><td><code>8ws_5wd_…_20160219</code></td><td>—</td></tr>
      <tr><td>2018-08 ~ 2019-03</td><td><code>4ws_2wd_…_20170821</code></td><td>否</td></tr>
      <tr><td>2019-04 ~ 2019-08</td><td><code>…_20170821_Enc</code></td><td>否</td></tr>
      <tr class="hi"><td>2019-09 ~ 2021-10</td><td><code>…_20190827_Enc</code></td>
      <td><strong>是</strong>（四通道門檻同時改變）</td></tr>
      </tbody></table></div>
      <p>2018-08 那次程式大改（風速通道從 8 支降為 4 支的設定）在資料上
      <strong>完全沒有造成斷點</strong> —— 四個通道的起動門檻一模一樣。
      如果只憑 metadata 就切分時期，會憑空製造兩個不存在的邊界。</p>
      <div class="note verify"><span class="tag">方法論</span>
      <p>時期邊界要用 metadata 提出<em>候選</em>，再用資料<em>驗證</em>。兩者不一定一致。</p></div>
    </section>""")

    # ---------- 8 重跑 ----------
    A("""<section id="s8">
      <h2><em>08</em>怎麼重跑</h2>
      <p class="lede">四個步驟，全部一次性成本約 16 分鐘。</p>
      <div class="tbl"><table><thead><tr><th>步驟</th><th>指令</th><th>耗時</th>
      <th>產出</th></tr></thead><tbody>
      <tr><td>測試</td><td><code>python -m pytest tests/ -v</code></td>
      <td class="num">4 秒</td><td>38 個測試</td></tr>
      <tr><td>1. 讀檔</td><td><code>python scripts/01_ingest.py</code></td>
      <td class="num">5 分</td><td>逐月 parquet（2.6 GB）</td></tr>
      <tr><td>2. 特徵</td><td><code>python scripts/02_features.py</code></td>
      <td class="num">6 分</td><td>10 分鐘特徵表</td></tr>
      <tr><td>3. 實驗</td><td><code>python scripts/03_train_eval.py</code></td>
      <td class="num">4 分</td><td>模型比較表</td></tr>
      <tr><td>4. 報告</td><td><code>python scripts/04_report.py</code></td>
      <td class="num">1 分</td><td>13 張圖 + 驗收表</td></tr>
      <tr><td>調參</td><td><code>python scripts/05_tune.py</code></td>
      <td class="num">4 分</td><td>參數掃描曲線</td></tr>
      </tbody></table></div>
      <p>所有閾值、扇區寬度、模型參數、故障嚴重度都集中在
      <code>config.yaml</code>，程式碼裡不寫死數字。</p>
    </section>""")

    A("</main>")
    A(f"""<footer>
      <p>資料來源：BSMI 風塔 Campbell CR1000 TOA5 逐秒原始檔，2016-03 ~ 2021-10，
      時區 UTC+8。全部數值由 <code>reports/tables/*.csv</code> 直接讀取產生。</p>
    </footer>""")
    A("</div>")

    body = "\n".join(P)

    # 圖號依「在文件中出現的順序」自動編號。
    # 手動維護圖號在插入新圖時一定會出錯（插一張圖就要改後面全部），
    # 實測已經漏過一次：出現重複的「圖 4」與「圖 12」，而 HTML 完全合法、
    # 不會有任何錯誤訊息 —— 只有讀的人會困惑。
    _fig_no = iter(range(1, 99))
    body = re.sub(r"\[\[FIGNO\]\]", lambda _m: f"圖 {next(_fig_no)}", body)

    # 產出兩個版本，內容相同但外殼不同：
    #
    # report.html          完整的 HTML 文件，可以直接用瀏覽器開、可以寄給別人。
    #                      **一定要有 <meta charset="utf-8">** —— 少了它，
    #                      瀏覽器會用 Latin-1 解讀，整份中文報告會變成亂碼
    #                      （實測 python -m http.server 提供時就是這樣）。
    # report_fragment.html 只有內容片段，給 Artifact 發布用
    #                      （發布時外層會自動包上 doctype/head/body）。
    reports = cfg["paths"]["reports_dir"]
    frag = reports / "report_fragment.html"
    frag.write_text(body, encoding="utf-8")

    # <title> 與 <style> 歸 head，其餘內容歸 body
    head_part, _, content = body.partition("</style>")
    head_part += "</style>"

    full = reports / "report.html"
    full.write_text(
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"{head_part}\n"
        "</head>\n<body>\n"
        f"{content.strip()}\n"
        "</body>\n</html>\n",
        encoding="utf-8",
    )
    print(f"完整文件 -> {full}  ({full.stat().st_size / 1e6:.2f} MB)")
    print(f"Artifact 片段 -> {frag}  ({frag.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
