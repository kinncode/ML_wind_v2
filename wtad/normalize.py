"""Stage 3 — 情境分層標準化。

這是整個專案成敗的關鍵，概念卻只有一句話：

    「跟你情況一樣的其他時段比，你有多奇怪？」

風塔資料裡有兩種東西長得很像異常，其實完全正常：

* **塔影** —— 風從西邊吹來時，東臂剛好在塔的尾流裡，WS_100E 本來就會偏低
  約 10%。這不是壞掉。
* **季節** —— 剪力指數 alpha 冬季 0.06~0.10、夏季 0.15~0.23，E/W 比值也
  隨季節微幅變動。模型若不管季節，每年冬天都會整段誤報。

再加上 2019-08-26 全站重新校正造成的 regime change，本來要分三步各自處理
（塔影校正曲線、季節條件化、era 分段）。但三者其實是同一件事：
**先把「情況相同」的時段分在一起，再在組內比較。**

所以這裡只做一件事：依 (era x 風向扇區 x 風速級 x 季節) 分組，組內做
robust z-score（減中位數、除以 MAD）。同扇區內大家都被塔影影響，比較後
自然抵銷；季節與 era 同理。

MAD 而非標準差：標準差本身會被異常值拉大，導致「異常把自己藏起來」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config

# 由粗到細的分層方案。組樣本數不足時往前退一階。
_STRATA_LEVELS = [
    ["era", "wd_sector", "speed_bin", "season"],
    ["era", "wd_sector", "speed_bin"],
    ["era", "wd_sector"],
    ["era"],
]

# 刻意「不分 era」的版本，用於驗收測試。
#
# 正式流程會依 era 分層，把 2019-08-26 全站重新校正的影響normalize 掉 ——
# 這是對的，因為我們已經知道那次校正，不希望它淹沒其他異常。
# 但這樣一來就不能宣稱「模型獨立重新發現了那個變更點」。
# 所以驗收時另外跑一次 era-blind，看模型在**不知情**的情況下會不會自己
# 在 2019-08-26 噴出警報。
_STRATA_LEVELS_ERA_BLIND = [
    ["wd_sector", "speed_bin", "season"],
    ["wd_sector", "speed_bin"],
    ["wd_sector"],
]

_MAD_TO_SIGMA = 1.4826  # 使 MAD 在常態分佈下與標準差同尺度


def _mad(x: pd.Series) -> float:
    med = x.median()
    return float((x - med).abs().median())


class StratifiedRobustScaler:
    """依情境分層的 robust z-score。

    介面刻意做成 sklearn 風格的 fit/transform，因為**標準化參數只能從
    訓練集估計再套用到測試集** —— 這是防止時序洩漏的關鍵。若在全體資料上
    估計中位數與 MAD，測試集的資訊會滲進訓練，評估結果會虛高。
    """

    def __init__(
        self,
        feature_cols: list[str],
        cfg: dict | None = None,
        era_aware: bool = True,
    ):
        self.feature_cols = list(feature_cols)
        self.cfg = cfg or load_config()
        self.min_n = self.cfg["normalize"]["min_group_n"]
        self.levels = _STRATA_LEVELS if era_aware else _STRATA_LEVELS_ERA_BLIND
        self.era_aware = era_aware
        self.stats_: dict[int, pd.DataFrame] = {}
        self.global_: pd.DataFrame | None = None

    def fit(self, df: pd.DataFrame) -> "StratifiedRobustScaler":
        for level, keys in enumerate(self.levels):
            g = df.groupby(keys, dropna=False, observed=True)[self.feature_cols]
            med = g.median()
            mad = g.agg(_mad) * _MAD_TO_SIGMA
            n = g.size()
            # 樣本不足的組留空，transform 時自動退到較粗的層級
            keep = n >= self.min_n
            self.stats_[level] = pd.concat(
                {"med": med[keep], "mad": mad[keep]}, axis=1
            )
        self.global_ = pd.concat(
            {
                "med": df[self.feature_cols].median().to_frame().T,
                "mad": (df[self.feature_cols].apply(_mad) * _MAD_TO_SIGMA).to_frame().T,
            },
            axis=1,
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """回傳每個特徵的 robust z 值，欄名加上 `_z` 後綴。"""
        n_rows = len(df)
        med = pd.DataFrame(np.nan, index=df.index, columns=self.feature_cols)
        mad = pd.DataFrame(np.nan, index=df.index, columns=self.feature_cols)

        for level, keys in enumerate(self.levels):
            missing = med[self.feature_cols[0]].isna()
            if not missing.any():
                break
            stats = self.stats_.get(level)
            if stats is None or stats.empty:
                continue
            idx = pd.MultiIndex.from_frame(df.loc[missing, keys]) if len(keys) > 1 else pd.Index(
                df.loc[missing, keys[0]]
            )
            for kind, target in (("med", med), ("mad", mad)):
                vals = stats[kind].reindex(idx)
                vals.index = df.index[missing]
                target.loc[missing, :] = target.loc[missing, :].combine_first(vals)

        # 還是有缺的（極罕見情境）就用全域統計量兜底
        for col in self.feature_cols:
            med[col] = med[col].fillna(self.global_["med"][col].iloc[0])
            mad[col] = mad[col].fillna(self.global_["mad"][col].iloc[0])

        # MAD 為 0 表示該組內這個特徵完全不變（例如 zero_frac 恆為 0）。
        # 這時任何偏離都是無限大，改用一個小的下限避免產生 inf。
        mad = mad.mask(mad < 1e-9, np.nan)
        floor = self.global_["mad"].iloc[0].replace(0.0, 1.0)
        mad = mad.fillna(floor).clip(lower=1e-6)

        z = (df[self.feature_cols] - med) / mad
        z.columns = [f"{c}_z" for c in self.feature_cols]
        assert len(z) == n_rows
        return z

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """挑出要送進模型的特徵欄。

    刻意排除：
    * 情境欄（era/wd_sector/...）—— 它們是分層的依據，不是異常訊號本身。
    * 原始風向平均 —— 風從哪吹來不代表異常；風向的資訊已經體現在 veer
      與 circular std 上。
    * 絕對風速平均 —— 風大風小是天氣，不是故障。冗餘對的「不一致」才是訊號。
    """
    exclude_exact = {
        "ts", "era", "wd_sector", "speed_bin", "month", "hour", "season",
        "usable", "valid_frac", "WD_97_mean", "WD_35_mean",
    }
    cols = []
    for c in df.columns:
        if c in exclude_exact or c.endswith("_n"):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    return cols
