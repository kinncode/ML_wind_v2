"""Stage 7 — 圖表。

只用 matplotlib（環境沒有 seaborn，也不需要）。
中文字型用 Microsoft JhengHei，否則所有中文標籤會變成豆腐方塊。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from .config import WS_CHANNELS  # noqa: E402

plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "DFKai-SB"],
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.35,
    # 格線與軸線要退到背景，資料才是主角
    "grid.color": "#e1e0d9",
    "axes.edgecolor": "#c3c2b7",
    "xtick.color": "#898781",
    "ytick.color": "#898781",
    "axes.labelcolor": "#52514e",
})

# 分類色：取自 dataviz 參考調色盤。
#
# 前三個 slot（藍/橘/青）在 all-pairs 模式下通過所有門檻。
# 第四個模型**沒有**用調色盤預設的 slot 4（黃 #eda100）—— 實測黃配橘的
# 一般視覺分離度只有 ΔE 13.7，低於 15 的下限，而橘正是 Isolation Forest，
# 恰好是最需要跟 Extended IF 分辨開的那一個。改用 violet #4a3aa7，
# 四色 all-pairs 全部通過（最差 CVD ΔE 9.2、一般視覺 ΔE 16.3）。
#
# 註：這裡只需通過 light 模式 —— 圖表是白底 PNG，不會隨檢視者主題重繪。
MODEL_COLORS = {
    "baseline_z": "#2a78d6",         # slot 1 blue
    "isolation_forest": "#eb6834",   # slot 2 orange
    "ocsvm": "#1baf7a",              # slot 3 aqua
    "extended_iforest": "#4a3aa7",   # slot 7 violet（避開與橘色相撞的黃）
}
MODEL_LABELS = {
    "baseline_z": "統計基準線",
    "isolation_forest": "Isolation Forest",
    "ocsvm": "One-Class SVM",
    "extended_iforest": "Extended IF",
}

# 三個真實事件，供圖上標註
EVENTS = {
    "2019-08-26 全站重新校正": ("2019-08-26", "2019-08-27"),
    "2021-05~09 冗餘對劣化": ("2021-05-01", "2021-10-01"),
    "2020-09 長時間卡值": ("2020-09-01", "2020-10-01"),
}


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_availability(manifest: pd.DataFrame, feats: pd.DataFrame, out):
    """資料可用性熱圖：每月每通道的有效樣本率。

    這張圖一眼看出 2017-10、2020-11 等月份的多日停機，以及缺少的
    2020-03 / 2021-06。
    """
    f = feats.copy()
    f["ymp"] = pd.to_datetime(f["ts"]).dt.to_period("M")

    # 分母一定要用「整個月應有的秒數」，不能用「觀測到的窗數」。
    # 否則像 2016-07 那種只覆蓋 18 天、但那 18 天內完好的月份，會被算成 1.00，
    # 整張圖就看不出多日停機 —— 而那正是這張圖存在的目的。
    rows = {}
    for ch in WS_CHANNELS:
        got = f.groupby("ymp")[f"{ch}_n"].sum()
        expected = pd.Series(
            [p.days_in_month * 86400 for p in got.index], index=got.index, dtype="float64"
        )
        rows[ch] = got / expected
    mat = pd.DataFrame(rows).T

    all_m = pd.period_range(f["ymp"].min(), f["ymp"].max(), freq="M")
    mat = mat.reindex(columns=all_m)
    all_m = all_m.astype(str)
    mat.columns = all_m

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("0.6")  # 整月缺檔畫成灰色
    fig, ax = plt.subplots(figsize=(16, 3.2))
    im = ax.imshow(np.ma.masked_invalid(mat.values), aspect="auto", cmap=cmap,
                   vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.index)
    step = 3
    ax.set_xticks(range(0, len(all_m), step))
    ax.set_xticklabels(all_m[::step], rotation=90, fontsize=7)
    ax.set_title("資料可用性：每月有效樣本率（灰=整月缺檔）")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    return _save(fig, out / "01_availability.png")


def plot_tower_shadow(feats: pd.DataFrame, z: pd.DataFrame, out):
    """塔影曲線：標準化前後對照。

    這是驗證 Stage 3 有沒有做對的關鍵圖。左圖應該看到明顯的塔影凹陷
    （270° 附近 E/W 比值掉到 0.9），右圖標準化後應該被壓平到 0 附近。
    若右圖仍有結構，代表分層不足。
    """
    d = feats.copy()
    d = d[d["usable"] & d["pair_ratio"].notna()]
    wd = d["WD_97_mean"]
    bins = np.arange(0, 361, 10)
    idx = pd.cut(wd, bins, labels=bins[:-1], include_lowest=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    g = d.groupby(idx, observed=True)["pair_ratio"]
    axes[0].plot(g.mean().index.astype(float), g.mean().values, "o-", ms=3)
    axes[0].fill_between(
        g.mean().index.astype(float),
        (g.mean() - g.std()).values, (g.mean() + g.std()).values, alpha=0.2
    )
    axes[0].axhline(1.0, color="k", lw=0.8, ls="--")
    axes[0].axvspan(240, 300, color="tab:red", alpha=0.12, label="WS_100E 在塔尾流")
    axes[0].axvspan(60, 120, color="tab:blue", alpha=0.12, label="WS_100W 被遮蔽")
    axes[0].set_xlabel("風向 WD_97 (度)")
    axes[0].set_ylabel("E/W 比值")
    axes[0].set_title("標準化前：塔影造成系統性偏差")
    axes[0].legend(fontsize=8)

    # 右圖：把「未分層」與「分層後」畫在同一個 z 尺度上比較。
    # 兩者單位相同才是公平對照 —— 左圖是比值單位，不能直接跟 z 比大小。
    zc = "pair_ratio_z"
    pr = d["pair_ratio"]
    med, mad = pr.median(), (pr - pr.median()).abs().median() * 1.4826
    unstrat = ((pr - med) / mad).groupby(idx, observed=True).mean()
    axes[1].plot(unstrat.index.astype(float), unstrat.values, "o-", ms=3,
                 color="tab:red", label="未分層（單一全域 z）")
    if zc in z.columns:
        g2 = z.loc[d.index, zc].groupby(idx, observed=True).mean()
        axes[1].plot(g2.index.astype(float), g2.values, "o-", ms=3,
                     color="tab:green", label="情境分層標準化後")
    axes[1].axhline(0.0, color="k", lw=0.8, ls="--")
    axes[1].axvspan(240, 300, color="tab:red", alpha=0.10)
    axes[1].axvspan(60, 120, color="tab:blue", alpha=0.10)
    axes[1].set_xlabel("風向 WD_97 (度)")
    axes[1].set_ylabel("E/W 比值的 robust z")
    axes[1].set_title("未分層 vs 分層後（同一 z 尺度）")
    axes[1].legend(fontsize=8)

    # 標題裡的數字由資料算出來，不要寫死 —— 它會隨扇區寬度設定而變
    worst = float(unstrat.abs().max())
    fig.suptitle(
        f"塔影校正驗證：不分層的話，塔尾流方向會被判成 {worst:.0f} sigma 的巨大異常",
        y=1.02,
    )
    return _save(fig, out / "02_tower_shadow.png")


def plot_monthly_pair(feats: pd.DataFrame, out):
    """月度 E/W 比值 mean±sd，標註兩個真實事件。

    排除塔影扇區與低風速，讓劣化訊號不被雜訊蓋住。
    """
    d = feats[feats["usable"]].copy()
    wd = d["WD_97_mean"]
    shadow = ((wd >= 240) & (wd <= 300)) | ((wd >= 60) & (wd <= 120))
    hi = d[["WS_100E_mean", "WS_100W_mean"]].min(axis=1) > 4.0
    d = d[~shadow & hi & d["pair_ratio"].notna()]
    d["ym"] = pd.to_datetime(d["ts"]).dt.to_period("M").dt.to_timestamp()

    g = d.groupby("ym")["pair_ratio"]
    m, s = g.mean(), g.std()

    fig, axes = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
    axes[0].plot(m.index, m.values, "o-", ms=3)
    axes[0].fill_between(m.index, m - s, m + s, alpha=0.25)
    axes[0].axhline(1.0, color="k", lw=0.8, ls="--")
    axes[0].set_ylabel("E/W 比值 mean±sd")
    axes[0].set_title("百米冗餘對比值（已排除塔影扇區與低風速）")

    axes[1].plot(s.index, s.values, "o-", ms=3, color="tab:red")
    axes[1].set_ylabel("E/W 比值 sd")
    axes[1].set_xlabel("月份")
    axes[1].set_title("比值離散度 —— 劣化期會明顯抬升")

    for ax in axes:
        for label, (a, b) in EVENTS.items():
            if "卡值" in label:
                continue
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="tab:orange", alpha=0.18)
        ax.axvline(pd.Timestamp("2019-08-26"), color="tab:purple", lw=1.1, ls="--")

    # 用 annotate 的 offset 而非直接畫在資料座標上，避免文字戳出軸外壓到隔壁子圖
    axes[0].annotate("2019-08-26\n全站重新校正", xy=(pd.Timestamp("2019-08-26"), 0.97),
                     xycoords=("data", "axes fraction"), fontsize=7.5,
                     ha="right", va="top", color="tab:purple")
    axes[1].annotate("2021-05~09 劣化", xy=(pd.Timestamp("2021-05-01"), 0.95),
                     xycoords=("data", "axes fraction"), fontsize=8,
                     ha="right", va="top", color="tab:red")
    fig.subplots_adjust(hspace=0.42)
    fig.autofmt_xdate()
    return _save(fig, out / "03_monthly_pair_ratio.png")


def plot_pr_curves(npz, out):
    """三個模型 x 兩種訓練策略的 PR 曲線。"""
    y = npz["labels"]
    keys = [k for k in npz.files if "|" in k]
    regimes = sorted({k.split("|")[0] for k in keys})

    fig, axes = plt.subplots(1, len(regimes), figsize=(6 * len(regimes), 4.4), squeeze=False)
    for ax, reg in zip(axes[0], regimes):
        for k in [k for k in keys if k.startswith(reg + "|")]:
            s = npz[k]
            s = np.nan_to_num(s, nan=np.nanmin(s[np.isfinite(s)]))
            p, r, _ = precision_recall_curve(y, s)
            # 用 sklearn 的 average_precision_score，不要用 np.trapz 自己積分：
            # 梯形法在 PR 空間會系統性偏差，而且會跟比較表裡的 pr_auc 對不起來
            # （同一個模型出現兩個不同的 AP 數字，看報告的人一定會困惑）。
            ap = average_precision_score(y, s)
            ax.plot(r, p, lw=1.6, label=f"{k.split('|')[1]} (AP={ap:.3f})")
        ax.axhline(y.mean(), color="k", ls=":", lw=1, label=f"隨機基準 ({y.mean():.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(reg)
        ax.legend(fontsize=8)
    fig.suptitle("逐窗 PR 曲線（事件層級指標見比較表）", y=1.03)
    return _save(fig, out / "04_pr_curves.png")


def plot_detection_limit(per_cell: pd.DataFrame, cfg: dict, out):
    """偵測極限曲線：每類故障要多嚴重才抓得到。

    這是最有論文價值的一張圖 —— 它回答「這套系統的靈敏度極限在哪」。
    """
    sev = cfg["inject"]["severities"]

    # 只畫 R1（全部資料訓練）。兩種訓練策略的差異在 0.02 以內，
    # 畫在一起會變成 8 條線互相纏繞，把「哪個模型比較敏感」這個重點蓋掉。
    # R1 vs R2 的比較另有模型比較圖負責。
    d = per_cell[per_cell.regime == "R1_all_data"] \
        if "R1_all_data" in set(per_cell.regime) else per_cell

    order = ["stuck", "noise", "drift"]      # 由易到難排列
    faults = [f for f in order if f in set(d.fault_type)]
    models = [m for m in MODEL_COLORS if m in set(d.model)]
    fig, axes = plt.subplots(1, len(faults), figsize=(5.1 * len(faults), 4.4),
                             squeeze=False)

    xlabels = {
        "stuck": "凍結持續多久",
        "drift": "最終偏移量",
        "noise": "雜訊標準差放大倍率",
    }
    titles = {"stuck": "卡值凍結：要凍多久才抓得到",
              "drift": "增益漂移：要偏多少才抓得到",
              "noise": "雜訊放大：要多毛躁才抓得到"}
    # 刻度用看得懂的單位，不要只印裸數字
    ticklab = {
        "stuck": {1: "1 窗\n(10 分)", 3: "3 窗\n(30 分)", 12: "12 窗\n(2 小時)"},
        "drift": {0.02: "2%", 0.05: "5%", 0.10: "10%"},
        "noise": {1.5: "×1.5", 3.0: "×3", 6.0: "×6"},
    }

    for ax, fault in zip(axes[0], faults):
        sub = d[d.fault_type == fault]
        xs = sev[fault]
        pos = np.arange(len(xs))           # 等距擺放，讓三個嚴重度一樣寬
        # 水平微錯開。多個模型常常同時是 1.00（例如卡值），不錯開的話
        # 後畫的線會把前面的完全蓋掉，讀者根本看不出有幾個模型達到滿分。
        # x 軸是等距的類別位置，橫向錯開不會動到 y 值，數值仍然精確。
        dodge = 0.095
        for j, m in enumerate(models):
            g = sub[sub.model == m].sort_values("severity_level")
            if g.empty:
                continue
            off = (j - (len(models) - 1) / 2) * dodge
            xp = np.array([int(i) for i in g["severity_level"]], dtype=float) + off
            ax.plot(xp, g["recall"], "o-", ms=6, lw=2,
                    color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            # 標籤分三層交錯。多個模型同時是 1.00 時，只靠上下兩層仍會擠在一起
            dy = (9, -14, 21, -25)[j % 4]
            for xi, rv in zip(xp, g["recall"]):
                ax.annotate(f"{rv:.2f}", (xi, rv), textcoords="offset points",
                            xytext=(0, dy), ha="center", fontsize=7,
                            color=MODEL_COLORS[m])
        ax.set_xticks(pos)
        ax.set_xticklabels([ticklab.get(fault, {}).get(v, str(v)) for v in xs],
                           fontsize=8.5)
        ax.set_ylim(-0.06, 1.16)
        ax.set_xlim(-0.35, len(xs) - 0.65)
        ax.set_xlabel(xlabels.get(fault, fault))
        ax.set_title(titles.get(fault, fault), fontsize=10.5)
        ax.axhline(0.8, color="#c94f1d", ls="--", lw=1.1)
        ax.annotate("recall 0.8", xy=(0.985, 0.8), xycoords=("axes fraction", "data"),
                    fontsize=7, color="#c94f1d", ha="right", va="bottom")
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("事件層級 Recall")
    axes[0][0].legend(fontsize=8.5, loc="lower right")

    fig.suptitle("偵測極限曲線：故障要多嚴重才抓得到（訓練策略 R1：全部資料）",
                 y=1.03, fontsize=12)
    fig.tight_layout()
    return _save(fig, out / "05_detection_limit.png")


def plot_case_study(df_1hz: pd.DataFrame, title: str, fname: str, out,
                    highlight: tuple[str, str] | None = None):
    """真實事件的 1 Hz 個案時序圖。"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for ch in WS_CHANNELS:
        axes[0].plot(df_1hz["TIMESTAMP"], df_1hz[ch], lw=0.5, label=ch)
    axes[0].set_ylabel("風速 (m/s)")
    axes[0].legend(fontsize=7, ncol=4)
    axes[0].set_title(title)

    ratio = df_1hz["WS_100E"] / df_1hz["WS_100W"].where(df_1hz["WS_100W"] > 1.0)
    axes[1].plot(df_1hz["TIMESTAMP"], ratio, lw=0.4, color="tab:purple")
    axes[1].axhline(1.0, color="k", lw=0.8, ls="--")
    axes[1].set_ylim(0.5, 1.5)
    axes[1].set_ylabel("WS_100E / WS_100W")
    axes[1].set_xlabel("時間")

    if highlight:
        for ax in axes:
            ax.axvspan(pd.Timestamp(highlight[0]), pd.Timestamp(highlight[1]),
                       color="tab:red", alpha=0.15)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    return _save(fig, out / fname)


def plot_model_comparison(comparison: pd.DataFrame, out):
    """四個模型的六項指標對照（只畫 R1：全部資料訓練）。

    只留 R1 的理由：兩種訓練策略的差異在 0.02 以內，畫在一起會讓每個面板
    變成 8 根柱子、還要用斜線再編碼一次「策略」，把「哪個模型比較好」
    這個重點稀釋掉。R1 vs R2 的比較留給表格。

    顏色跟著模型走，且每根柱子直接標數值 —— 後者同時滿足調色盤驗證
    對 aqua 的對比度 relief 要求。
    """
    d = comparison[comparison.regime == "R1_all_data"] \
        if "R1_all_data" in set(comparison.regime) else comparison

    metrics = [
        ("precision", "Precision（抓到的有多少是真的）", False),
        ("recall", "Recall（真的有多少被抓到）", False),
        ("f1", "F1（兩者的調和平均）", False),
        ("pr_auc", "PR-AUC（與門檻無關的整體排序品質）", False),
        ("mean_delay_windows", "偵測延遲（幾個 10 分鐘窗）", True),
        ("false_alarm_rate", "誤報率（乾淨窗被誤標的比例）", True),
    ]
    models = [m for m in MODEL_COLORS if m in set(d["model"])]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    for ax, (col, title, lower_better) in zip(axes.ravel(), metrics):
        vals = []
        for m in models:
            row = d[d.model == m]
            vals.append(float(row[col].iloc[0]) if len(row) else np.nan)
        bars = ax.bar(range(len(models)), vals, 0.62,
                      color=[MODEL_COLORS[m] for m in models],
                      edgecolor="white", linewidth=1.2)

        # 標出這個指標的贏家 —— 六個面板的贏家不同，是本專案的重點結論
        finite = [v for v in vals if np.isfinite(v)]
        if finite:
            best = min(finite) if lower_better else max(finite)
            for b, v in zip(bars, vals):
                if np.isfinite(v) and v == best:
                    b.set_edgecolor("#0f1720")
                    b.set_linewidth(2.0)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                is_best = finite and v == best
                # 位數要隨量級調整。誤報率是 0.0015~0.0082 這種量級，
                # 固定 3 位小數會讓三個模型全部顯示成「0.002」，
                # 讀者看到三個一樣的數字卻只有一個被標成最佳，會覺得莫名其妙。
                txt = (f"{v:.4f}" if abs(v) < 0.01 else
                       f"{v:.3f}" if abs(v) < 1 else f"{v:.2f}")
                ax.annotate(txt, (b.get_x() + b.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=8,
                            fontweight="bold" if is_best else "normal",
                            color="#0f1720" if is_best else "#52514e")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.5)
        ax.set_title(title + ("  ↓越低越好" if lower_better else "  ↑越高越好"),
                     fontsize=9.5)
        ax.margins(y=0.20)
        ax.set_axisbelow(True)

    fig.suptitle("模型比較：1% 警報預算下的事件層級指標"
                 "（訓練策略 R1：全部資料　粗框=該項最佳）",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, out / "11_model_comparison.png")


def _clip_line_to_box(n, c, lo, hi):
    """把直線 n·x = c 裁到 [lo, hi] 這個矩形內，回傳兩個端點。"""
    pts = []
    if abs(n[1]) > 1e-12:
        for x in (lo[0], hi[0]):
            yv = (c - n[0] * x) / n[1]
            if lo[1] - 1e-9 <= yv <= hi[1] + 1e-9:
                pts.append((x, yv))
    if abs(n[0]) > 1e-12:
        for yv in (lo[1], hi[1]):
            x = (c - n[1] * yv) / n[0]
            if lo[0] - 1e-9 <= x <= hi[0] + 1e-9:
                pts.append((x, yv))
    uniq = []
    for p in pts:
        if not any(abs(p[0] - q[0]) < 1e-9 and abs(p[1] - q[1]) < 1e-9 for q in uniq):
            uniq.append(p)
    return uniq[:2]


def _isolation_demo(P, target, rng, oblique=False, max_cuts=60):
    """在 2D 上實際跑一次隔離程序（Isolation Forest / Extended IF）。

    oblique=False：隨機挑一軸 + 隨機門檻  -> 軸平行切分（標準 IF）
    oblique=True ：隨機法向量 + 隨機截距  -> 斜切超平面（Extended IF）

    每一刀都記下「切的當下那個區域的範圍」，畫圖時把線段裁到該範圍內 ——
    真正的隔離是在**逐步縮小的區域**裡進行，畫成貫穿全圖會讓人誤以為
    所有點都被同一刀影響。
    """
    idx = np.arange(len(P))
    cuts = []
    for _ in range(max_cuts):
        if len(idx) <= 1:
            break
        sub = P[idx]
        lo, hi = sub.min(axis=0), sub.max(axis=0)
        if oblique:
            n = rng.standard_normal(2)
            p = lo + (hi - lo) * rng.random(2)
            c = float(n @ p)
            side = (P[idx] @ n <= c)
            keep = idx[side == (target @ n <= c)]
            if len(keep) == len(idx):
                continue
            cuts.append(("obl", n.copy(), c, lo.copy(), hi.copy()))
        else:
            d = int(rng.integers(0, 2))
            if hi[d] - lo[d] < 1e-12:
                d = 1 - d
                if hi[d] - lo[d] < 1e-12:
                    break
            thr = float(rng.uniform(lo[d], hi[d]))
            keep = idx[(P[idx, d] <= thr) == (target[d] <= thr)]
            if len(keep) == len(idx):
                continue
            cuts.append(("ax", d, thr, lo.copy(), hi.copy()))
        idx = keep
    return cuts


def _mean_cuts(P, target, oblique, n_trees=200, seed=0):
    """平均要幾刀才能把 target 孤立出來。

    單獨一棵樹的刀數隨機性很大，拿來下結論不可靠 ——
    IF / EIF 本來就是「對很多棵樹取平均」，這裡照做。
    """
    rng = np.random.default_rng(seed)
    return float(np.mean([len(_isolation_demo(P, target, rng, oblique))
                          for _ in range(n_trees)]))


def plot_model_concepts(npz_path, out, mc_path=None):
    """三個模型「怎麼找異常」的原理圖，全部用真實資料畫。

    左：baseline_z —— 看單一特徵離同情境中位數多遠
    中左：Isolation Forest —— 軸平行切，看要切幾刀才能把它孤立出來
    中右：Extended IF —— 同樣是切，但改成斜切超平面
    右　：One-Class SVM —— 看它落在「大家擠在一起的那一坨」裡面還是外面

    資料是主實驗的注入故障資料集，紅點是真的被注入故障的窗，
    不是為了畫圖捏造的離群點。
    """
    from pathlib import Path as _Path

    from sklearn.svm import OneClassSVM

    if mc_path is None:
        mc_path = _Path(npz_path).parent / "model_comparison.csv"
    d = np.load(npz_path, allow_pickle=True)
    Z, cols, y = d["Z"], list(d["cols"]), d["y"].astype(bool)
    # 選這兩軸的理由：故障讓它們的「離散度」暴增（pair_ratio 18 倍、TI 6 倍），
    # 而不是讓中位數平移 —— 所以故障窗會散在正常核心的外圍，
    # 這正好是三個模型都在利用的結構。兩軸物理意義也互補：
    # pair_ratio 對漂移敏感、TI 對雜訊與卡值敏感。
    fx, fy = cols.index("pair_ratio_z"), cols.index("WS_100E_ti_z")
    P = np.c_[Z[:, fx], Z[:, fy]]
    ok = np.isfinite(P).all(axis=1)
    P, y = P[ok], y[ok]
    # 裁掉極端值只為了讓圖看得清楚，不影響任何統計
    lim = np.percentile(np.abs(P), 99.3, axis=0)
    keep = (np.abs(P) < lim).all(axis=1)
    P, y = P[keep], y[keep]

    rng = np.random.default_rng(3)
    sub = rng.choice(np.flatnonzero(~y), size=min(1400, (~y).sum()), replace=False)
    fpts = np.flatnonzero(y)
    fsub = rng.choice(fpts, size=min(160, len(fpts)), replace=False)
    normal, fault = P[sub], P[fsub]

    NORMAL_C, FAULT_C = "#9aa8b8", "#c94f1d"
    fig, axes = plt.subplots(1, 4, figsize=(21, 5.4))

    # ---------- 左：baseline_z ----------
    #
    # 挑樣本要用「所有特徵的 max|z|」，不能只看畫在右邊兩張圖的那兩軸 ——
    # 只在那兩軸正常的窗，可能在別的特徵上很極端，圖就會自相矛盾。
    ZK = np.nan_to_num(Z[ok][keep], nan=0.0, posinf=0.0, neginf=0.0)
    maxabs = np.abs(ZK).max(axis=1)

    # 取「中位數代表窗」而不是最極端的那個。
    # 最極端的故障窗其 maxrun 的 z 可以到 4800（因為正常窗的 maxrun 幾乎不變，
    # MAD 趨近 0，一除就爆掉），畫出來整條長條圖只剩一根，其他全被壓平。
    # 中位數代表的是「典型」情況，資訊量高得多。
    def _median_rep(mask):
        pool = np.flatnonzero(mask)
        return int(pool[np.argmin(np.abs(maxabs[pool] - np.median(maxabs[pool])))])

    ni, fi = _median_rep(~y), _median_rep(y)
    zn, zf = ZK[ni], ZK[fi]

    # 顯示該故障窗最突出的幾欄，讓「取最大值」這件事看得見
    top = np.argsort(-np.abs(zf))[:8]
    names = [cols[i].replace("_z", "") for i in top]
    yy = np.arange(len(top))
    ax = axes[0]
    ax.barh(yy - 0.2, np.abs(zn[top]), 0.38, color=NORMAL_C, label="一個正常的窗")
    ax.barh(yy + 0.2, np.abs(zf[top]), 0.38, color=FAULT_C, label="一個被注入故障的窗")
    ax.annotate(f"最大 |z| = {abs(zf[top[0]]):.1f}" + "\n→ 這個窗的異常分數",
                xy=(abs(zf[top[0]]), yy[0] + 0.2), xytext=(14, 6),
                textcoords="offset points", fontsize=8.5, color=FAULT_C, va="center",
                arrowprops=dict(arrowstyle="->", color=FAULT_C, lw=1.2))
    # 數字放進標題，不要用 annotate —— 長條圖右下角是圖例的位置，會疊在一起
    ax.set_yticks(yy)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("|robust z|　（離同情境中位數幾個 MAD）")
    ax.set_title("統計基準線：取 78 欄裡最大的 |z|\n"
                 f"典型故障窗 {np.median(maxabs[y]):.1f}　vs　"
                 f"典型正常窗 {np.median(maxabs[~y]):.1f}", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.invert_yaxis()

    # ---------- 中間兩張：Isolation Forest 與 Extended IF ----------
    #
    # 兩者的唯一差別就是切分方向，所以並排畫、用同一個目標點，
    # 差異才看得出來。標的刀數是 200 棵樹的平均 —— 單棵樹的隨機性太大，
    # 拿一次結果下結論會誤導。
    tgt_f = P[fsub[np.argmax(np.abs(fault).sum(axis=1))]]
    tgt_n = P[sub[np.argmin(np.abs(normal).sum(axis=1))]]
    # 把 78 維實驗的真實 F1 標在標題上。
    # 只看這張 2D 圖會得到錯誤結論：這兩軸的相關係數只有 0.31，資料雲接近圓形，
    # 斜切沒有斜向結構可以利用，所以 IF 與 EIF 的刀數幾乎一樣。
    # EIF 真正的優勢來自 78 維空間裡的 85 對高相關特徵 —— 2D 投影看不到。
    f1s = {}
    try:
        _c = pd.read_csv(mc_path)
        _c = _c[_c.regime == "R1_all_data"]
        f1s = dict(zip(_c.model, _c.f1))
    except Exception:
        pass

    def _f1tag(key):
        return f"　78 維實驗 F1 {f1s[key]:.3f}" if key in f1s else ""

    for pi, (oblique, mname) in enumerate(
        [(False, "Isolation Forest（軸平行切）" + _f1tag("isolation_forest")),
         (True, "Extended IF（斜切）" + _f1tag("extended_iforest"))]
    ):
        ax = axes[1 + pi]
        ax.scatter(*normal.T, s=5, c=NORMAL_C, alpha=0.4, linewidths=0)
        ax.scatter(*fault.T, s=14, c=FAULT_C, alpha=0.8, linewidths=0)
        for tgt, colr, tag in [(tgt_f, FAULT_C, "異常窗"), (tgt_n, "#2a78d6", "正常窗")]:
            cuts = _isolation_demo(P, tgt, np.random.default_rng(11), oblique)
            for cut in cuts[:9]:
                if cut[0] == "ax":
                    _, d, thr, lo, hi = cut
                    if d == 0:
                        ax.plot([thr, thr], [lo[1], hi[1]], color=colr, lw=0.9,
                                alpha=0.55, ls="--")
                    else:
                        ax.plot([lo[0], hi[0]], [thr, thr], color=colr, lw=0.9,
                                alpha=0.55, ls="--")
                else:
                    _, n, c, lo, hi = cut
                    seg = _clip_line_to_box(n, c, lo, hi)
                    if len(seg) == 2:
                        ax.plot([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]],
                                color=colr, lw=0.9, alpha=0.55, ls="--")
            avg = _mean_cuts(P, tgt, oblique)
            ax.plot(*tgt, "o", ms=12, mfc="none", mec=colr, mew=2.4)
            ax.annotate(f"{tag}：平均 {avg:.1f} 刀", xy=tgt, xytext=(12, 10),
                        textcoords="offset points", fontsize=8.8, color=colr,
                        fontweight="bold")
        ax.set_xlabel("pair_ratio 的 z（冗餘對比值）")
        if pi == 0:
            ax.set_ylabel("WS_100E_ti 的 z（紊流強度）")
        ax.set_title(mname, fontsize=10.5)

    # ---------- 右：One-Class SVM ----------
    ax = axes[3]
    m = OneClassSVM(kernel="rbf", gamma=0.08, nu=0.05).fit(normal)
    gx, gy = np.meshgrid(np.linspace(P[:, 0].min(), P[:, 0].max(), 300),
                         np.linspace(P[:, 1].min(), P[:, 1].max(), 300))
    zz = m.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    # 填的是「邊界**內**」(decision > 0)，也就是模型認為正常的那一坨
    ax.contourf(gx, gy, zz, levels=[0, zz.max()], colors=["#2a78d6"], alpha=0.13)
    ax.contour(gx, gy, zz, levels=[0], colors=["#2a78d6"], linewidths=2)
    ax.scatter(*normal.T, s=5, c=NORMAL_C, alpha=0.4, linewidths=0, label="正常窗")
    ax.scatter(*fault.T, s=14, c=FAULT_C, alpha=0.8, linewidths=0,
               label="被注入故障的窗")
    out_f = float((m.decision_function(fault) < 0).mean())
    out_n = float((m.decision_function(normal) < 0).mean())
    ax.set_xlabel("pair_ratio 的 z（冗餘對比值）")
    ax.set_title("One-Class SVM：落在藍色區域外就是異常\n"
                 f"故障窗 {out_f:.0%} 在外面，正常窗只有 {out_n:.0%}", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower left")

    for a_ in axes[1:]:
        a_.set_axisbelow(True)
    fig.suptitle(
        "四個模型怎麼找異常 —— 用主實驗的真實注入資料畫，紅點是真的被注入故障的窗\n"
        "注意：中間兩張的刀數幾乎相同，因為這兩軸的相關係數只有 0.31（資料雲接近圓形），"
        "斜切無用武之地；EIF 的優勢在 78 維裡的 85 對高相關特徵，2D 投影看不出來",
        y=1.07, fontsize=11)
    fig.tight_layout()
    return _save(fig, out / "14_model_concepts.png")


def plot_feature_marginals(npz_path, out, n_show=12):
    """每個特徵單獨看的一維分布：正常窗 vs 被注入故障的窗。

    這張圖回答「有沒有哪一欄自己就分得開？」——
    答案是沒有。最強的單一特徵 ROC-AUC 也只有約 0.68（0.5 = 完全沒用），
    而把 78 欄一起丟給模型可以到 PR-AUC 0.41。
    模型的價值不在於找到某個神奇的特徵，而在於**把很多個弱訊號組合起來**。

    橫軸用 |robust z|（離同情境中位數幾個 MAD），與統計基準線的定義一致。
    """
    from sklearn.metrics import roc_auc_score

    d = np.load(npz_path, allow_pickle=True)
    Z, cols, y = d["Z"], list(d["cols"]), d["y"].astype(bool)
    A = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)

    scored = []
    for i, c in enumerate(cols):
        v = np.abs(A[:, i])
        if v.std() < 1e-12:
            continue
        scored.append((roc_auc_score(y, v), i, c))
    scored.sort(reverse=True)
    top = scored[:n_show]

    NORMAL_C, FAULT_C = "#9aa8b8", "#c94f1d"
    ncol = 4
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.1 * nrow))
    axes = np.atleast_1d(axes).ravel()

    for ax, (auc, i, c) in zip(axes, top):
        v = np.abs(A[:, i])
        hi = np.percentile(v, 99.0)
        bins = np.linspace(0, max(hi, 1e-6), 45)
        # density=True 才能比較 —— 正常窗有 97,538 個、故障窗只有 5,290 個，
        # 直接畫次數的話故障那條會被壓成貼地的一條線，什麼都看不到
        ax.hist(np.clip(v[~y], 0, hi), bins=bins, density=True, color=NORMAL_C,
                alpha=0.75, label="正常窗")
        ax.hist(np.clip(v[y], 0, hi), bins=bins, density=True, histtype="step",
                color=FAULT_C, lw=1.8, label="故障窗")
        ax.set_title(f"{c.replace('_z', '')}\nAUC {auc:.3f}", fontsize=9)
        ax.set_yticks([])
        ax.tick_params(labelsize=7.5)
        ax.set_axisbelow(True)
    for ax in axes[len(top):]:
        ax.axis("off")
    axes[0].legend(fontsize=8)

    best = top[0][0]
    fig.suptitle(
        "每個特徵單獨看的分布（依分辨能力排序）—— 沒有哪一欄自己分得開\n"
        f"最強的單一特徵 ROC-AUC 只有 {best:.2f}（0.5 = 完全沒用），"
        "模型的價值在於把 78 個弱訊號組合起來",
        y=1.0, fontsize=11.5)
    fig.supxlabel("|robust z|　（離同情境中位數幾個 MAD）", fontsize=9.5, y=-0.01)
    fig.tight_layout()
    return _save(fig, out / "16_feature_marginals.png")


def plot_eif_advantage(gain_corr: pd.DataFrame, gain_dim: pd.DataFrame, out):
    """Extended IF 的優勢在什麼條件下才出現。

    兩邊都是同一份 EIF 實作，只改 extension_level（0=軸平行、d-1=斜切），
    所以差異純粹來自切分方向，不會混入不同實作的因素。
    """
    AX_C, OB_C = MODEL_COLORS["isolation_forest"], MODEL_COLORS["extended_iforest"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    ax.plot(gain_corr.abs_r, gain_corr.axis_parallel, "o-", ms=6, lw=2,
            color=AX_C, label="軸平行切（標準 IF）")
    ax.plot(gain_corr.abs_r, gain_corr.oblique, "o-", ms=6, lw=2,
            color=OB_C, label="斜切（Extended IF）")
    ax.set_xlabel("兩個特徵的 |相關係數|")
    ax.set_ylabel("PR-AUC")
    ax.set_title("2D：相關性其實沒有幫助", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.set_axisbelow(True)

    ax = axes[1]
    colors = [OB_C if g > 0 else "#c3c2b7" for g in gain_corr.gain]
    ax.bar(range(len(gain_corr)), gain_corr.gain, 0.62, color=colors,
           edgecolor="white", linewidth=1)
    for i, (g, rr) in enumerate(zip(gain_corr.gain, gain_corr.abs_r)):
        ax.annotate(f"{g:+.3f}", (i, g), ha="center",
                    va="bottom" if g >= 0 else "top", fontsize=7.5,
                    color="#52514e")
    ax.axhline(0, color="#52514e", lw=1)
    ax.set_xticks(range(len(gain_corr)))
    ax.set_xticklabels([f"{v:.2f}" for v in gain_corr.abs_r], fontsize=8)
    ax.set_xlabel("兩個特徵的 |相關係數|")
    # 用「減」而不是 U+2212 減號 —— Microsoft JhengHei 沒有那個字元，會變豆腐方塊
    ax.set_ylabel("斜切 減 軸平行（PR-AUC 差）")
    ax.set_title("增益在各相關度都約等於 0", fontsize=10.5)
    ax.set_axisbelow(True)

    ax = axes[2]
    ax.plot(gain_dim.n_features, gain_dim.axis_parallel, "o-", ms=6, lw=2,
            color=AX_C, label="軸平行切")
    ax.plot(gain_dim.n_features, gain_dim.oblique, "o-", ms=6, lw=2,
            color=OB_C, label="斜切")
    if "gain_lo" in gain_dim.columns:
        ax.fill_between(gain_dim.n_features, gain_dim.axis_parallel,
                        gain_dim.oblique, color=OB_C, alpha=0.12)
    for _, r in gain_dim.iterrows():
        ax.annotate(f"{r.gain:+.3f}", (r.n_features, max(r.axis_parallel, r.oblique)),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=7.5, color="#52514e")
    # 交叉點：低維時斜切其實略差，維度夠高才反超
    cross = gain_dim[gain_dim.gain > 0]
    if len(cross) and len(gain_dim[gain_dim.gain <= 0]):
        xc = float(cross.n_features.iloc[0])
        ax.axvline(xc, color="#898781", ls=":", lw=1.2)
        ax.annotate(f"約 d={xc:.0f} 之後\n斜切才開始領先",
                    xy=(xc, 0.06), xycoords=("data", "axes fraction"),
                    fontsize=7.2, color="#6b6a66", ha="left")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("特徵數（維度）")
    ax.set_ylabel("PR-AUC")
    ax.set_title("真正的驅動因素是「維度」", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.set_axisbelow(True)

    fig.suptitle("Extended IF 的優勢什麼時候才出現？只改 extension_level，其餘完全相同\n"
                 "結論：與特徵相關性無關，而是隨維度成長 —— 低維時斜切甚至略差",
                 y=1.06, fontsize=11.5)
    fig.tight_layout()
    return _save(fig, out / "15_eif_advantage.png")


def plot_channel_metrics(per_channel: pd.DataFrame, out):
    """四支風速通道各自的評估指標：recall 與偵測延遲。

    為什麼只有 recall 與延遲、沒有 precision/F1：
    誤報發生在「乾淨窗」上，而 IF / EIF / OCSVM 都是對**整個 10 分鐘窗**打分，
    不是對單一通道打分 —— 一個誤報無法歸屬給某支感測器。所以 per-channel
    precision 沒有定義。recall 可以，因為每段注入的故障都明確屬於某一支。

    背景淡色標出有冗餘夥伴的兩支（100E 配 100W）。
    """
    d = per_channel[per_channel.regime == "R1_all_data"] \
        if "R1_all_data" in set(per_channel.regime) else per_channel
    order = ["WS_100E", "WS_100W", "WS_69W", "WS_38W"]
    has_pair = {"WS_100E": True, "WS_100W": True, "WS_69W": False, "WS_38W": False}
    faults = [("stuck", "卡值凍結"), ("noise", "雜訊放大"), ("drift", "增益漂移")]
    models = [m for m in MODEL_COLORS if m in set(d.model)]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4))
    width = 0.8 / len(models)

    for row, (metric, ylab, lower_better) in enumerate(
        [("recall", "事件層級 Recall", False),
         ("mean_delay_windows", "平均偵測延遲（10 分鐘窗）", True)]
    ):
        for col, (fault, fname) in enumerate(faults):
            ax = axes[row, col]
            sub = d[d.fault_type == fault]
            for j, m in enumerate(models):
                s = sub[sub.model == m].set_index("channel")
                vals, xs = [], []
                for i, c in enumerate(order):
                    vals.append(float(s.loc[c, metric]) if c in s.index else np.nan)
                    xs.append(i + (j - (len(models) - 1) / 2) * width)
                bars = ax.bar(xs, np.nan_to_num(vals, nan=0.0), width * 0.9,
                              color=MODEL_COLORS[m], edgecolor="white", linewidth=0.8,
                              label=MODEL_LABELS[m] if (row == 0 and col == 0) else None)
                for b, v in zip(bars, vals):
                    if np.isfinite(v):
                        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                                    ha="center", va="bottom", fontsize=5.6,
                                    color="#52514e")
                    else:
                        # 完全沒抓到 -> 沒有延遲可言，標示出來免得誤讀成 0
                        ax.annotate("未抓到", (b.get_x() + b.get_width() / 2, 0),
                                    ha="center", va="bottom", fontsize=5.2,
                                    color="#b0453a", rotation=90)
            # 有冗餘夥伴的兩支加底色
            for i, c in enumerate(order):
                if has_pair[c]:
                    ax.axvspan(i - 0.5, i + 0.5, color="#1baf7a", alpha=0.07, zorder=0)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([c.replace("WS_", "") for c in order], fontsize=9)
            ax.set_title(f"{fname}　{'↓越低越好' if lower_better else '↑越高越好'}",
                         fontsize=10)
            ax.set_axisbelow(True)
            ax.margins(y=0.22)
            if col == 0:
                ax.set_ylabel(ylab)
            if not lower_better:
                ax.set_ylim(0, 1.16)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#1baf7a", alpha=0.18, label="有冗餘夥伴（100E 配 100W）"))
    labels.append("有冗餘夥伴（100E 配 100W）")
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.015), fontsize=8.5)
    fig.suptitle("四支風速通道各自的偵測表現（未列 precision：誤報無法歸屬到單一通道）",
                 y=1.055, fontsize=12)
    fig.tight_layout()
    return _save(fig, out / "13_channel_metrics.png")


def plot_channel_redundancy(per_channel: pd.DataFrame, out):
    """分通道 recall —— 證明「有沒有冗餘夥伴」對哪種故障才要緊。

    100E/100W 互為冗餘對，69W/38W 沒有夥伴。
    """
    d = per_channel[per_channel.model == "ocsvm"]
    d = d[d.regime == "R1_all_data"] if "R1_all_data" in set(d.regime) else d
    order = ["WS_100E", "WS_100W", "WS_69W", "WS_38W"]
    has_pair = {"WS_100E": True, "WS_100W": True, "WS_69W": False, "WS_38W": False}
    faults = [("drift", "增益漂移"), ("noise", "雜訊放大"), ("stuck", "卡值凍結")]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, (fault, name) in zip(axes, faults):
        sub = d[d.fault_type == fault].set_index("channel")
        vals = [float(sub.loc[c, "recall"]) if c in sub.index else np.nan for c in order]
        colors = ["#1baf7a" if has_pair[c] else "#c3c2b7" for c in order]
        bars = ax.bar(range(len(order)), vals, 0.66, color=colors,
                      edgecolor="white", linewidth=1.2)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=8, color="#52514e")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([c.replace("WS_", "") for c in order], fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("事件層級 Recall")
    handles = [
        Patch(facecolor="#1baf7a", edgecolor="white", label="有冗餘夥伴（100E 配 100W）"),
        Patch(facecolor="#c3c2b7", edgecolor="white", label="沒有夥伴（69W、38W）"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.suptitle("只有增益漂移非有冗餘不可：卡值與雜訊單通道自己就看得出來", y=1.10)
    fig.tight_layout()
    return _save(fig, out / "13_channel_redundancy.png")


# 各參數的軸標籤、sklearn 預設值、以及該圖要傳達的重點
PARAM_META = {
    "max_samples": dict(
        label="max_samples（每棵樹用多少樣本）", default=256, log=True,
        note="樹太淺就切不到帶訊號的那一欄"),
    "max_features": dict(
        label="max_features（每棵樹可用幾成特徵）", default=1.0, log=False,
        note="限制特徵反而讓多數樹看不到訊號欄"),
    "n_estimators": dict(
        label="n_estimators（樹的數量）", default=100, log=True,
        note="加樹只讓分數更穩，補不了樹太淺的問題"),
}


def plot_param_sweep(sweep: pd.DataFrame, out, param: str = "max_samples",
                     noise: pd.DataFrame | None = None):
    """Isolation Forest 調參曲線（適用任一參數）。

    `noise` 是「什麼參數都沒改、只換 random_state」的重複量測。有了它才畫得出
    灰色雜訊帶 —— 曲線起伏若落在帶內就是隨機波動，不是真的參數效果。
    沒有這條基準線，自動縮放的 y 軸會讓 0.02 的差異看起來像巨大差距。
    """
    meta = PARAM_META.get(param, dict(label=param, default=None, log=False, note=""))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panels = [("pr_auc", "PR-AUC"), ("f1", "F1"), ("fit_seconds", "訓練耗時 (秒)")]
    for ax, (col, name) in zip(axes, panels):
        if noise is not None and col in noise.columns and col != "fit_seconds":
            lo, hi = noise[col].min(), noise[col].max()
            ax.axhspan(lo, hi, color="#898781", alpha=0.16, zorder=0)
            # 標籤放在圖框最下緣，避開資料點與其數值標籤
            ax.annotate(f"灰帶 = 換種子就會有的擺動 ({lo:.3f}~{hi:.3f})",
                        xy=(0.5, 0.015), xycoords="axes fraction",
                        fontsize=6.8, color="#6b6a66", ha="center", va="bottom")
        ax.plot(sweep[param], sweep[col], "o-", ms=6, lw=2,
                color=MODEL_COLORS["isolation_forest"])
        for _, r in sweep.iterrows():
            ax.annotate(f"{r[col]:.3f}" if col != "fit_seconds" else f"{r[col]:.1f}",
                        (r[param], r[col]), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=7, color="#52514e")
        if meta["log"]:
            # 用實際掃過的值當刻度，不要 2^6 / 2^7 這種對讀者沒意義的標示
            ax.set_xscale("log", base=2)
            ax.set_xticks(sweep[param].tolist())
            ax.set_xticklabels([f"{v:g}" for v in sweep[param]], fontsize=8)
            ax.minorticks_off()
        ax.set_xlabel(meta["label"])
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.margins(y=0.22)
        ax.set_axisbelow(True)
        if meta["default"] is not None and sweep[param].min() <= meta["default"] <= sweep[param].max():
            ax.axvline(meta["default"], color="#898781", ls=":", lw=1.2)
            ax.annotate(f"sklearn 預設 {meta['default']:g}",
                        xy=(meta["default"], 0.02), xycoords=("data", "axes fraction"),
                        fontsize=7, color="#898781", rotation=90, ha="right")
    fig.suptitle(f"Isolation Forest 調參 {param}：{meta['note']}", y=1.03)
    fig.tight_layout()
    suffix = {"max_samples": "12_if_param_sweep",
              "max_features": "14_if_sweep_max_features",
              "n_estimators": "15_if_sweep_n_estimators"}.get(param, f"if_sweep_{param}")
    return _save(fig, out / f"{suffix}.png")


def plot_changepoint(daily_zero: pd.Series, detected, out):
    """2019-08-26 全站重新校正的變更點證據。

    用「含精確 0 的窗比例」逐日畫出來。這個統計量在變更點前恆為 0，
    之後跳到穩定的非零水準 —— 是教科書等級的階躍，但它只發生在低風速，
    所以點異常偵測器看不到（也不該看到，因為這不是故障）。
    """
    fig, ax = plt.subplots(figsize=(13, 3.8))
    s = daily_zero[(daily_zero.index >= "2019-05-01") & (daily_zero.index < "2019-12-01")]
    ax.plot(s.index, s.values, lw=0.9, color="tab:purple")
    ax.axvline(pd.Timestamp("2019-08-26"), color="tab:red", ls="--", lw=1.4,
               label="真實變更點 2019-08-26")
    ax.axvline(pd.Timestamp(detected), color="tab:green", ls=":", lw=1.6,
               label=f"偵測到 {pd.Timestamp(detected).date()}")
    ax.set_ylabel("含精確 0 的窗比例")
    ax.set_xlabel("日期")
    ax.set_title("2019-08-26 全站重新校正：WS_100E 由 0.241 floor 改為輸出真零")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    return _save(fig, out / "10_changepoint_2019.png")


def plot_event_timeline(monthly_by_model: dict[str, pd.Series], out):
    """三個模型的月度警報率時序，看誰真的把已知事件頂出來。

    三條線疊在一起才看得出重點：在合成故障上最強的 One-Class SVM，
    到了「數個月的緩慢劣化」這種任務反而不如 Isolation Forest。
    """
    fig, ax = plt.subplots(figsize=(14, 4.4))
    for name, rate in monthly_by_model.items():
        x = rate.index.to_timestamp() if hasattr(rate.index, "to_timestamp") else rate.index
        ax.plot(x, rate.values, "o-", ms=3.2, lw=1.6,
                color=MODEL_COLORS.get(name, "#898781"),
                label=MODEL_LABELS.get(name, name))
    top = max(r.max() for r in monthly_by_model.values())
    for label, (a, b) in EVENTS.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#eda100", alpha=0.20,
                   zorder=0)
        ax.annotate(label, xy=(pd.Timestamp(a), top * 0.98), fontsize=7.5,
                    rotation=90, va="top", ha="right", color="#6b6a66")
    ax.set_ylabel("該月被標為異常的窗比例")
    ax.set_xlabel("月份")
    ax.set_title("真實事件驗收：月度警報率（橘色=已知事件）")
    ax.legend(fontsize=8.5, ncol=3)
    ax.set_axisbelow(True)
    fig.autofmt_xdate()
    return _save(fig, out / "06_event_timeline.png")
