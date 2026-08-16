"""Extended Isolation Forest（Hariri, Kind & Brunner, 2018）。

與標準 Isolation Forest 的**唯一**差別在切分方式：

    標準 IF ：隨機挑「一個特徵」+ 隨機門檻  ->  切出軸平行的超平面
    Extended：隨機挑「一個法向量 n」+ 隨機截距 p  ->  切出任意方向的超平面
              判斷式為 (x - p)·n <= 0

**優勢從哪裡來（已實測，不是推論）**

原本推測是「特徵相關 -> 資料呈斜向 -> 斜切有利」。`scripts/07_eif_advantage.py`
把這件事量出來，結果**推翻了這個解釋**：在 2D 上挑相關係數從 0.00 到 0.99 的
真實特徵對，斜切的增益一律接近 0（|r|=0.99 時恰好是 0.000），沒有任何趨勢。

真正的驅動因素是**維度**。固定其他條件、只改特徵數：

    d=2   增益 -0.005      d=16  增益 +0.019
    d=4   增益 -0.002      d=32  增益 +0.041
    d=8   增益 +0.004      d=78  增益 +0.065

低維時斜切甚至略差，約 d=16 之後才穩定領先。原因是：一刀軸平行切分只用到
d 個特徵中的 1 個，隨機切中帶訊號那一欄的機率約 1/d，維度越高越浪費；
斜切的法向量在每個特徵上都有分量，不會整刀白費。

`extension_level` 控制法向量有幾個非零座標（= ex + 1）：
    ex = 0      只有 1 個非零 -> 退化成標準 IF
    ex = d - 1  全部非零     -> 完全延伸（論文的預設）
中間值介於兩者之間，是可調的超參數。

實作全部向量化（逐層而非逐節點遞迴），否則 285,189 x 78 的規模在
純 Python 遞迴下跑不完。
"""
from __future__ import annotations

import numpy as np

_EULER = 0.5772156649015329


def c_factor(n: np.ndarray | int) -> np.ndarray | float:
    """BST 中平均搜尋路徑長度，用來把路徑長度正規化成與樹大小無關。

    IF 與 EIF 共用的公式：c(n) = 2H(n-1) - 2(n-1)/n。

    n == 2 必須特判成 1.0。公式裡的調和數用 H(i) ≈ ln(i) + gamma 近似，
    但這個近似在 i = 1 時是錯的（H(1) 恰好是 1，ln(1)+gamma 卻只有 0.577），
    直接套會讓 size=2 的葉節點得到 0.154 而非 1.0，路徑長度被低估。
    sklearn 的 _average_path_length 也是這樣特判的。
    """
    scalar = np.ndim(n) == 0
    n = np.asarray(n, dtype=np.float64)
    out = np.zeros(n.shape, dtype=np.float64)
    big = n > 2
    if big.any():
        nb = n[big]
        out[big] = 2.0 * (np.log(nb - 1.0) + _EULER) - 2.0 * (nb - 1.0) / nb
    out[n == 2] = 1.0
    # n <= 1 維持 0
    return float(out) if scalar else out


class _Tree:
    """一棵樹的扁平陣列表示。用陣列而非物件，才能向量化走訪。"""

    __slots__ = ("n_vec", "b", "left", "right", "c_size", "depth_limit")

    def __init__(self, n_vec, b, left, right, c_size, depth_limit):
        self.n_vec = n_vec          # (n_nodes, d) 法向量
        self.b = b                  # (n_nodes,)   截距投影 p·n
        self.left = left            # (n_nodes,)   -1 表示葉節點
        self.right = right
        self.c_size = c_size        # (n_nodes,)   葉節點的 c(size) 修正項
        self.depth_limit = depth_limit


class ExtendedIsolationForest:
    """Extended Isolation Forest。

    介面刻意與本專案其他模型一致：`fit(X)` / `score(X)`，
    且 score 一律**越大越異常**。
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_samples: int = 65536,
        extension_level: int | str = "auto",
        random_state: int = 42,
    ):
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.extension_level = extension_level
        self.random_state = random_state
        self.trees_: list[_Tree] = []
        self.c_psi_ = 1.0

    # ---------- 建樹 ----------

    def _build_tree(self, X: np.ndarray, ex: int, rng: np.random.Generator) -> _Tree:
        psi, d = X.shape
        depth_limit = int(np.ceil(np.log2(max(psi, 2))))

        # 節點以 list 累積，最後轉成陣列
        n_vec: list[np.ndarray] = [np.zeros(d, dtype=np.float32)]
        b: list[float] = [0.0]
        left: list[int] = [-1]
        right: list[int] = [-1]
        size: list[int] = [psi]

        assign = np.zeros(psi, dtype=np.int64)  # 每個樣本目前在哪個節點

        for _depth in range(depth_limit):
            # 依節點分組。排序 + reduceat 是向量化的 segmented reduction，
            # 用 Python 迴圈逐節點算 min/max 在深層會有上萬個節點，太慢。
            order = np.argsort(assign, kind="stable")
            sa = assign[order]
            uniq, starts, counts = np.unique(sa, return_index=True, return_counts=True)

            split = counts > 1
            if not split.any():
                break
            Xo = X[order]
            mins = np.minimum.reduceat(Xo, starts, axis=0)[split]
            maxs = np.maximum.reduceat(Xo, starts, axis=0)[split]
            snodes = uniq[split]
            k = len(snodes)

            # 法向量：標準常態；再把 (d - 1 - ex) 個座標隨機歸零
            nv = rng.standard_normal((k, d)).astype(np.float32)
            if ex < d - 1:
                n_zero = d - 1 - ex
                # argsort 隨機矩陣 = 每列一組獨立的隨機排列，取前 n_zero 個歸零
                zero_idx = np.argsort(rng.random((k, d)), axis=1)[:, :n_zero]
                np.put_along_axis(nv, zero_idx, 0.0, axis=1)

            # 截距：在該節點的 bounding box 內均勻取點
            p = mins + (maxs - mins) * rng.random((k, d)).astype(np.float32)
            bb = np.einsum("ij,ij->i", p, nv)

            # 配置左右子節點
            base = len(left)
            child_l = base + 2 * np.arange(k)
            child_r = child_l + 1
            for i, nd in enumerate(snodes):
                n_vec[nd] = nv[i]
                b[nd] = float(bb[i])
                left[nd] = int(child_l[i])
                right[nd] = int(child_r[i])
            for _ in range(2 * k):
                n_vec.append(np.zeros(d, dtype=np.float32))
                b.append(0.0)
                left.append(-1)
                right.append(-1)
                size.append(0)

            # 把樣本推到子節點
            node_to_row = np.full(int(assign.max()) + 1, -1, dtype=np.int64)
            node_to_row[snodes] = np.arange(k)
            row = node_to_row[assign]
            moving = row >= 0
            if not moving.any():
                break
            r = row[moving]
            proj = np.einsum("ij,ij->i", X[moving], nv[r]) - bb[r]
            go_left = proj <= 0
            new_nodes = np.where(go_left, child_l[r], child_r[r])
            assign[moving] = new_nodes

            cnt = np.bincount(new_nodes, minlength=len(size))
            for nd in np.flatnonzero(cnt):
                size[nd] = int(cnt[nd])

        c_size = c_factor(np.asarray(size, dtype=np.float64))
        return _Tree(
            np.asarray(n_vec, dtype=np.float32),
            np.asarray(b, dtype=np.float32),
            np.asarray(left, dtype=np.int64),
            np.asarray(right, dtype=np.int64),
            np.asarray(c_size, dtype=np.float32),
            depth_limit,
        )

    def fit(self, X) -> "ExtendedIsolationForest":
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        n, d = X.shape
        psi = min(int(self.max_samples) if self.max_samples != "auto" else 256, n)
        ex = d - 1 if self.extension_level == "auto" else int(self.extension_level)
        ex = max(0, min(ex, d - 1))
        self.extension_level_ = ex

        rng = np.random.default_rng(self.random_state)
        self.trees_ = [
            self._build_tree(X[rng.choice(n, size=psi, replace=False)], ex, rng)
            for _ in range(self.n_estimators)
        ]
        self.c_psi_ = c_factor(psi) or 1.0
        return self

    # ---------- 打分 ----------

    def _path_length(self, X: np.ndarray, tree: _Tree) -> np.ndarray:
        n = len(X)
        cur = np.zeros(n, dtype=np.int64)
        h = np.zeros(n, dtype=np.float32)
        active = np.ones(n, dtype=bool)

        for depth in range(tree.depth_limit + 2):
            a = np.flatnonzero(active)
            if a.size == 0:
                break
            nd = cur[a]
            is_leaf = tree.left[nd] < 0
            if is_leaf.any():
                la = a[is_leaf]
                h[la] = depth + tree.c_size[nd[is_leaf]]
                active[la] = False
            go = a[~is_leaf]
            if go.size == 0:
                break
            ndg = cur[go]
            proj = np.einsum("ij,ij->i", X[go], tree.n_vec[ndg]) - tree.b[ndg]
            cur[go] = np.where(proj <= 0, tree.left[ndg], tree.right[ndg])

        # 走到迴圈上限還沒到葉節點的（極罕見），以當前深度計
        if active.any():
            h[active] = tree.depth_limit + tree.c_size[cur[active]]
        return h

    def score(self, X) -> np.ndarray:
        """異常分數 s = 2^(-E[h]/c(psi))，範圍 (0,1)，**越大越異常**。"""
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        total = np.zeros(len(X), dtype=np.float64)
        for tree in self.trees_:
            total += self._path_length(X, tree)
        return 2.0 ** (-(total / len(self.trees_)) / self.c_psi_)
