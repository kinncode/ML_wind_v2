"""Stage 4 — 三個無監督異常偵測模型。

因為資料完全沒有「這支感測器壞了」的標籤，所以只能用無監督方法：
模型自己學「正常長什麼樣」，偏離太多就標為異常。

三個模型由淺到深：

1. **RobustZBaseline（統計基準線，非 ML）**
   就是取各特徵 robust z 的最大絕對值。很笨，但**必要** —— 它回答了
   「你花這麼多力氣做 ML，到底比單純算標準差好多少？」沒有這條線，
   任何審查都會問這個問題。

2. **Isolation Forest**
   隨機切特徵空間，異常點通常比較「好切開」，平均路徑長度就短。
   表格式異常偵測的標準做法，訓練快，而且可以看每個特徵的貢獻。

3. **One-Class SVM**
   在特徵空間外圍畫一個包住「正常」的邊界。

   注意：標準的 sklearn OneClassSVM 是 O(n^2)~O(n^3)，我們有 ~285,000 列，
   直接跑不完。這裡用 sklearn 官方文件建議的線性時間近似：
   Nystroem 核近似 + SGDOneClassSVM。另外提供在小子樣本上跑標準 RBF
   OCSVM 的 sanity check，用來確認近似沒有嚴重失真。

三個模型的 score 一律定義為「越大越異常」，方便統一比較。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .config import load_config
from .eif import ExtendedIsolationForest


def _clean(X: pd.DataFrame) -> np.ndarray:
    """把 inf / NaN 收拾乾淨，sklearn 不吃這些。

    NaN 補 0：因為輸入已經是 robust z 分數，0 正好代表「跟同情境的中位數
    一樣」，是最中性的填補值。
    """
    A = X.to_numpy(dtype="float64", copy=True)
    A[~np.isfinite(A)] = np.nan
    return np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)


class RobustZBaseline:
    """統計基準線：各特徵 robust z 絕對值的最大值。

    不是機器學習，但這正是重點 —— 它是 ML 必須打敗的對照組。
    """

    name = "baseline_z"

    def fit(self, X: pd.DataFrame) -> "RobustZBaseline":
        return self  # 標準化已在 Stage 3 完成，這裡不需要學任何東西

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return np.abs(_clean(X)).max(axis=1)


class IForestModel:
    """Isolation Forest。score 取負的 score_samples，越大越異常。"""

    name = "isolation_forest"

    def __init__(self, cfg: dict | None = None, **overrides):
        """參數全部從 config.yaml 的 models.isolation_forest 讀取。

        `overrides` 讓調參實驗可以臨時覆寫單一參數而不必改 config，
        例如 IForestModel(cfg, max_samples=4096)。
        """
        cfg = cfg or load_config()
        mc = cfg["models"]
        params = dict(mc["isolation_forest"])
        params.update(overrides)
        # random_state 平常來自 models.random_state，但也允許被覆寫
        # （量測種子雜訊時就是只改這一項），所以要從 params 取出來避免重複傳參
        seed = params.pop("random_state", mc["random_state"])
        self.params = dict(params, random_state=seed)
        self.model = IsolationForest(random_state=seed, **params)

    def fit(self, X: pd.DataFrame) -> "IForestModel":
        self.model.fit(_clean(X))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(_clean(X))


class EIForestModel:
    """Extended Isolation Forest。

    切分改用斜超平面，處理相關特徵形成的斜向流形。
    score 已經是「越大越異常」，不需取負號。
    """

    name = "extended_iforest"

    def __init__(self, cfg: dict | None = None, **overrides):
        cfg = cfg or load_config()
        mc = cfg["models"]
        params = dict(mc["extended_isolation_forest"])
        params.update(overrides)
        # 同 IForestModel：random_state 允許被覆寫，先取出以免重複傳參
        seed = params.pop("random_state", mc["random_state"])
        self.params = dict(params, random_state=seed)
        self.model = ExtendedIsolationForest(random_state=seed, **params)

    def fit(self, X: pd.DataFrame) -> "EIForestModel":
        self.model.fit(_clean(X))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.score(_clean(X))


class OCSVMModel:
    """One-Class SVM，用 Nystroem + SGD 做線性時間近似。

    標準 OneClassSVM 在 285k 列的規模下是跑不完的（O(n^2)~O(n^3)），
    這是實務上一定會踩到的坑。
    """

    name = "ocsvm"

    def __init__(self, cfg: dict | None = None, **overrides):
        cfg = cfg or load_config()
        mc = cfg["models"]
        oc = dict(mc["ocsvm"])
        oc.update(overrides)
        # 同 IForestModel：random_state 允許被覆寫
        seed = oc.pop("random_state", mc["random_state"])
        self.params = dict(oc, random_state=seed)
        self.pipe = make_pipeline(
            StandardScaler(),
            Nystroem(
                gamma=oc["gamma"],
                n_components=oc["nystroem_components"],
                random_state=seed,
            ),
            SGDOneClassSVM(
                nu=oc["nu"],
                shuffle=True,
                learning_rate="optimal",
                random_state=seed,
            ),
        )

    def fit(self, X: pd.DataFrame) -> "OCSVMModel":
        self.pipe.fit(_clean(X))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return -self.pipe.decision_function(_clean(X))


def exact_ocsvm_sanity_check(
    X_train: pd.DataFrame, X_test: pd.DataFrame, cfg: dict | None = None
) -> dict:
    """在小子樣本上跑標準 RBF OneClassSVM，確認 Nystroem 近似沒有失真。

    回傳近似版與精確版分數的 Spearman 相關係數。相關夠高就表示近似可信。
    """
    from scipy.stats import spearmanr

    cfg = cfg or load_config()
    oc = cfg["models"]["ocsvm"]
    rng = np.random.default_rng(cfg["models"]["random_state"])
    n = min(oc["sanity_check_subsample"], len(X_train))
    idx = rng.choice(len(X_train), size=n, replace=False)

    scaler = StandardScaler().fit(_clean(X_train.iloc[idx]))
    exact = OneClassSVM(kernel="rbf", gamma=oc["gamma"], nu=oc["nu"])
    exact.fit(scaler.transform(_clean(X_train.iloc[idx])))

    m = min(oc["sanity_check_subsample"], len(X_test))
    tidx = rng.choice(len(X_test), size=m, replace=False)
    Xt = X_test.iloc[tidx]
    s_exact = -exact.decision_function(scaler.transform(_clean(Xt)))

    approx = OCSVMModel(cfg).fit(X_train)
    s_approx = approx.score(Xt)

    rho, p = spearmanr(s_exact, s_approx)
    return {"n_train": n, "n_test": m, "spearman_rho": float(rho), "p_value": float(p)}


def build_models(cfg: dict | None = None) -> list:
    """本專案要比較的模型。"""
    cfg = cfg or load_config()
    return [RobustZBaseline(), IForestModel(cfg), EIForestModel(cfg), OCSVMModel(cfg)]


MODEL_REGISTRY = {
    RobustZBaseline.name: RobustZBaseline,
    IForestModel.name: IForestModel,
    EIForestModel.name: EIForestModel,
    OCSVMModel.name: OCSVMModel,
}


def make_model(name: str, cfg: dict | None = None, **overrides):
    """依名稱建立模型。名稱與 model_comparison.csv 的 model 欄位一致。"""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型 {name!r}，可用：{sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[name]
    if cls is RobustZBaseline:
        return cls()
    return cls(cfg, **overrides)

