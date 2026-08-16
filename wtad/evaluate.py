"""Stage 5 — 事件層級評估。

**為什麼一定要用事件層級而不是逐點指標？**

假設有一段 6 小時的卡值故障（36 個 10 分鐘窗），模型抓到了其中 30 個窗。
逐點 recall = 30/36 = 0.83，聽起來普通。但實務上這叫「完全成功」——
維運人員收到一次警報就會去看那支感測器，抓到 30 個窗和抓到 36 個窗
對他們沒有差別。

反過來，如果模型在 100 個不相干的時刻各噴一個孤立警報，逐點 precision
可能還不錯，但實務上這是災難 —— 沒有人會理會一直誤報的系統。

所以這裡的定義是：
* 真實事件被偵測到 = 該事件涵蓋的窗中至少有 min_overlap_windows 個被標為異常
* 預測事件 = 連續被標為異常的窗合併成一段
* 預測事件為真陽性 = 它與任何真實事件有重疊

另外報告**偵測延遲**（故障開始後幾個窗才抓到）與**乾淨資料上的誤報率**。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import load_config


def to_events(flags: np.ndarray) -> list[tuple[int, int]]:
    """把布林序列合併成連續區間 [(start, end_exclusive), ...]。"""
    flags = np.asarray(flags, dtype=bool)
    if not flags.any():
        return []
    d = np.diff(flags.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def event_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_overlap: int = 1,
) -> dict:
    """事件層級 precision / recall / F1。"""
    true_ev = to_events(y_true)
    pred_ev = to_events(y_pred)

    if not true_ev and not pred_ev:
        return dict(precision=1.0, recall=1.0, f1=1.0, n_true=0, n_pred=0, tp=0)

    hit_true = sum(
        1 for t in true_ev if any(_overlaps(t, p) >= min_overlap for p in pred_ev)
    )
    hit_pred = sum(
        1 for p in pred_ev if any(_overlaps(p, t) >= min_overlap for t in true_ev)
    )

    recall = hit_true / len(true_ev) if true_ev else np.nan
    precision = hit_pred / len(pred_ev) if pred_ev else np.nan
    if precision and recall and np.isfinite(precision) and np.isfinite(recall):
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    else:
        f1 = 0.0
    return dict(
        precision=precision,
        recall=recall,
        f1=f1,
        n_true=len(true_ev),
        n_pred=len(pred_ev),
        tp=hit_true,
    )


def detection_delay(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, list[float]]:
    """每個真實事件從開始到第一次被標記，經過幾個窗。抓不到記為 NaN。"""
    delays = []
    pred = np.asarray(y_pred, dtype=bool)
    for s, e in to_events(y_true):
        seg = pred[s:e]
        idx = np.flatnonzero(seg)
        delays.append(float(idx[0]) if len(idx) else np.nan)
    finite = [d for d in delays if np.isfinite(d)]
    return (float(np.mean(finite)) if finite else np.nan), delays


def false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """乾淨窗（非故障）中被誤標為異常的比例。"""
    clean = ~np.asarray(y_true, dtype=bool)
    if not clean.any():
        return np.nan
    return float(np.asarray(y_pred, dtype=bool)[clean].mean())


def threshold_at_rate(scores: np.ndarray, rate: float) -> float:
    """取分數的上分位數當門檻。

    rate=0.01 表示「我願意讓 1% 的窗被標為異常」。無監督情境下沒有標籤可以
    調門檻，用固定警報預算是最誠實的做法 —— 而且對應實際維運：每天能處理
    幾則警報是有上限的。
    """
    return float(np.quantile(scores[np.isfinite(scores)], 1.0 - rate))


def evaluate_scores(
    scores: np.ndarray,
    labels: pd.DataFrame,
    alarm_rate: float = 0.01,
    cfg: dict | None = None,
) -> dict:
    """對一組分數做完整評估。

    labels 需含 is_fault / fault_type / severity_level 欄。
    """
    cfg = cfg or load_config()
    min_ov = cfg["evaluate"]["min_overlap_windows"]

    y_true = labels["is_fault"].to_numpy(dtype=bool)
    finite = np.isfinite(scores)
    s = np.where(finite, scores, np.nanmin(scores[finite]) if finite.any() else 0.0)

    thr = threshold_at_rate(s, alarm_rate)
    y_pred = s >= thr

    res = event_metrics(y_true, y_pred, min_ov)
    mean_delay, _ = detection_delay(y_true, y_pred)
    res.update(
        alarm_rate=alarm_rate,
        threshold=thr,
        mean_delay_windows=mean_delay,
        false_alarm_rate=false_alarm_rate(y_true, y_pred),
        pr_auc=float(average_precision_score(y_true, s)) if y_true.any() else np.nan,
    )

    # 分故障類型與嚴重度：這是偵測極限曲線的資料來源。
    #
    # 這裡直接用 episode_id 逐段判定，而不是先用布林遮罩把其他故障的窗濾掉
    # 再算連通區間 —— 濾掉中間的列會讓原本不相鄰的窗變成相鄰，導致兩個獨立
    # 事件被誤併成一個，n_true 與 recall 都會失真。逐 episode 判定是精確的。
    #
    # 另外這裡只報 recall 與延遲，不報 per-cell precision：誤報無法歸屬到
    # 某一個故障格（它們發生在乾淨窗上），硬算出來的 per-cell precision
    # 沒有意義。整體 precision 已在上面報告。
    res["per_cell"] = _per_group_recall(
        labels, y_pred, ["fault_type", "severity_level"]
    )
    if "channel" in labels.columns:
        res["per_channel"] = _per_group_recall(
            labels, y_pred, ["fault_type", "channel"]
        )
    return res


def _per_group_recall(labels: pd.DataFrame, y_pred: np.ndarray, keys: list[str]) -> pd.DataFrame:
    """逐 episode 判定的分組 recall 與偵測延遲。

    一段故障只要有任何一個窗被標記，就算偵測到 —— 與事件層級的定義一致。
    """
    lab = labels.reset_index(drop=True)
    pred = np.asarray(y_pred, dtype=bool)
    rows = []
    fault_rows = lab[lab["episode_id"] >= 0]
    if fault_rows.empty:
        return pd.DataFrame(columns=keys + ["recall", "n_true", "mean_delay_windows"])

    for key_vals, g in fault_rows.groupby(keys, observed=True):
        detected, delays = 0, []
        for eid, ge in g.groupby("episode_id"):
            pos = ge.index.to_numpy()
            hits = np.flatnonzero(pred[pos])
            if len(hits):
                detected += 1
                delays.append(float(hits[0]))
            else:
                delays.append(np.nan)
        n = g["episode_id"].nunique()
        finite = [d for d in delays if np.isfinite(d)]
        row = dict(zip(keys, key_vals if isinstance(key_vals, tuple) else (key_vals,)))
        row.update(
            recall=detected / n if n else np.nan,
            n_true=n,
            mean_delay_windows=float(np.mean(finite)) if finite else np.nan,
        )
        rows.append(row)
    return pd.DataFrame(rows)
