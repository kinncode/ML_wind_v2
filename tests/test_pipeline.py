"""特徵、標準化、注入、評估的單元測試。

重點放在那些「錯了也不會噴錯，只會安靜地給出錯誤結論」的地方：
circular 統計的跨零、事件層級指標的邊界情況、標準化的洩漏防護。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wtad.evaluate import (
    detection_delay,
    event_metrics,
    false_alarm_rate,
    threshold_at_rate,
    to_events,
)
from wtad.features import _run_lengths, circ_diff, circ_mean, circ_std
from wtad.inject import Episode, apply_episodes, label_windows, plan_episodes
from wtad.normalize import StratifiedRobustScaler

# --- circular 統計 ----------------------------------------------------------


def test_circ_mean_handles_wraparound():
    """350° 與 10° 的平均是 0°，不是 180°。

    這是風向資料最經典的坑：算術平均會給出完全相反的方向。
    """
    assert circ_mean(np.array([350.0, 10.0])) == pytest.approx(0.0, abs=1e-6)
    assert np.mean([350.0, 10.0]) == pytest.approx(180.0)  # 錯誤做法的對照


def test_circ_mean_normal_case():
    assert circ_mean(np.array([80.0, 100.0])) == pytest.approx(90.0, abs=1e-6)


def test_circ_std_zero_for_constant():
    assert circ_std(np.full(10, 42.0)) == pytest.approx(0.0, abs=1e-6)


def test_circ_std_grows_with_spread():
    tight = circ_std(np.array([88.0, 90.0, 92.0]))
    loose = circ_std(np.array([60.0, 90.0, 120.0]))
    assert 0 < tight < loose


def test_circ_diff_wraps():
    assert circ_diff(10.0, 350.0) == pytest.approx(20.0)
    assert circ_diff(350.0, 10.0) == pytest.approx(-20.0)
    assert circ_diff(90.0, 80.0) == pytest.approx(10.0)


# --- 卡值 run 長度 ----------------------------------------------------------


def test_run_lengths():
    v = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 3.0])
    assert _run_lengths(v).tolist() == [3, 3, 3, 1, 2, 2]


def test_run_lengths_nan_never_counts_as_stuck():
    """NaN != NaN，所以連續 NaN 不應被當成卡值。"""
    v = np.array([np.nan, np.nan, np.nan])
    assert _run_lengths(v).tolist() == [1, 1, 1]


# --- 事件層級指標 -----------------------------------------------------------


def test_to_events():
    assert to_events([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    assert to_events([0, 0, 0]) == []
    assert to_events([1, 1, 1]) == [(0, 3)]


def test_event_metrics_partial_overlap_counts_as_hit():
    """一個 6 小時故障只抓到其中幾個窗，實務上就叫抓到了。"""
    y_true = np.zeros(50, dtype=bool)
    y_true[10:40] = True          # 一個長事件
    y_pred = np.zeros(50, dtype=bool)
    y_pred[20:23] = True          # 只命中中間一小段
    m = event_metrics(y_true, y_pred)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0


def test_event_metrics_scattered_false_alarms_hurt_precision():
    """散彈打鳥式的誤報必須被懲罰。"""
    y_true = np.zeros(100, dtype=bool)
    y_true[10:20] = True
    y_pred = np.zeros(100, dtype=bool)
    y_pred[10:20] = True
    y_pred[[30, 40, 50, 60]] = True   # 4 個孤立誤報
    m = event_metrics(y_true, y_pred)
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(1 / 5)


def test_event_metrics_no_prediction():
    y_true = np.zeros(20, dtype=bool)
    y_true[5:10] = True
    m = event_metrics(y_true, np.zeros(20, dtype=bool))
    assert m["recall"] == 0.0


def test_detection_delay():
    y_true = np.zeros(30, dtype=bool)
    y_true[10:20] = True
    y_pred = np.zeros(30, dtype=bool)
    y_pred[13:16] = True
    mean_d, delays = detection_delay(y_true, y_pred)
    assert delays == [3.0]
    assert mean_d == 3.0


def test_detection_delay_missed_event_is_nan():
    y_true = np.zeros(30, dtype=bool)
    y_true[10:20] = True
    mean_d, delays = detection_delay(y_true, np.zeros(30, dtype=bool))
    assert np.isnan(delays[0])
    assert np.isnan(mean_d)


def test_false_alarm_rate():
    y_true = np.array([False] * 8 + [True] * 2)
    y_pred = np.array([True] * 2 + [False] * 6 + [True] * 2)
    assert false_alarm_rate(y_true, y_pred) == pytest.approx(2 / 8)


def test_threshold_at_rate():
    s = np.arange(1000, dtype=float)
    # 1% 警報預算 -> 門檻落在 99 百分位，約有 1% 的樣本超過它
    thr = threshold_at_rate(s, 0.01)
    assert (s >= thr).mean() == pytest.approx(0.01, abs=0.002)


# --- 分層標準化 -------------------------------------------------------------


def _toy_frame(n=60_000, seed=0):
    # n 要夠大，才能讓最細的分層（2 era x 12 扇區 x 3 風速級 x 2 季 = 144 組）
    # 每組都超過 min_group_n=200。組太小時 scaler 會自動退回較粗的層級，
    # 那是正確行為，但就測不到「塔影被抵銷」這件事了。
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "era": rng.choice(["pre_2019recal", "post_2019recal"], n),
            "wd_sector": rng.integers(0, 12, n),
            "speed_bin": rng.integers(0, 3, n),
            "season": rng.choice(["w", "s"], n),
        }
    )
    # 讓 feat 的均值隨扇區系統性變化 —— 模擬塔影
    df["feat"] = rng.normal(0, 1, n) + df["wd_sector"] * 2.0
    return df


def test_stratified_scaler_removes_sector_effect():
    """塔影造成的系統性偏移必須被分層標準化吃掉。"""
    df = _toy_frame()
    sc = StratifiedRobustScaler(["feat"])
    z = sc.fit_transform(df)
    # 標準化前各扇區均值差很多，標準化後應該都接近 0
    raw_spread = df.groupby("wd_sector")["feat"].mean().std()
    z_spread = z["feat_z"].groupby(df["wd_sector"]).mean().std()
    assert raw_spread > 5.0
    assert z_spread < 0.5


def test_stratified_scaler_shape_and_no_nan():
    df = _toy_frame()
    sc = StratifiedRobustScaler(["feat"]).fit(df)
    z = sc.transform(df)
    assert len(z) == len(df)
    assert list(z.columns) == ["feat_z"]
    assert np.isfinite(z["feat_z"]).all()


def test_stratified_scaler_transform_on_unseen_group_falls_back():
    """測試集出現訓練時沒看過的情境組合，不能炸掉，要退回較粗的層級。"""
    train = _toy_frame(seed=1)
    sc = StratifiedRobustScaler(["feat"]).fit(train)
    test = train.head(5).copy()
    test["season"] = "unseen_season"
    z = sc.transform(test)
    assert len(z) == 5
    assert np.isfinite(z["feat_z"]).all()


def test_stratified_scaler_is_fit_on_train_only():
    """標準化參數必須只從訓練集估計 —— 這是防時序洩漏的關鍵。"""
    train = _toy_frame(seed=2)
    sc = StratifiedRobustScaler(["feat"]).fit(train)
    shifted = train.copy()
    shifted["feat"] = shifted["feat"] + 100.0   # 測試集整體偏移
    z = sc.transform(shifted)
    # 若參數是從測試集重估的，z 會接近 0；正確行為是明顯偏離
    assert z["feat_z"].abs().mean() > 10.0


# --- 故障注入 ---------------------------------------------------------------


def _toy_1hz(hours=6):
    n = hours * 3600
    ts = pd.date_range("2017-06-01", periods=n, freq="1s")
    rng = np.random.default_rng(0)
    base = 8.0 + rng.normal(0, 0.5, n)
    return pd.DataFrame(
        {
            "TIMESTAMP": ts,
            "WS_100E": base.astype("float32"),
            "WS_100W": (base + rng.normal(0, 0.05, n)).astype("float32"),
            "WS_69W": (base * 0.9).astype("float32"),
            "WS_38W": (base * 0.8).astype("float32"),
        }
    )


def test_inject_stuck_freezes_signal():
    df = _toy_1hz()
    ep = Episode("WS_100E", pd.Timestamp("2017-06-01 01:00"),
                 pd.Timestamp("2017-06-01 02:00"), "stuck", 1.0, 0)
    out, labels = apply_episodes(df, [ep])
    seg = out.loc[(out.TIMESTAMP >= ep.start) & (out.TIMESTAMP < ep.end), "WS_100E"]
    assert seg.nunique() == 1, "卡值期間應該完全不變"
    assert len(labels) == 1


def test_inject_drift_is_multiplicative_ramp():
    df = _toy_1hz()
    ep = Episode("WS_100E", pd.Timestamp("2017-06-01 01:00"),
                 pd.Timestamp("2017-06-01 03:00"), "drift", 0.10, 2)
    out, _ = apply_episodes(df, [ep])
    m = (out.TIMESTAMP >= ep.start) & (out.TIMESTAMP < ep.end)
    ratio = out.loc[m, "WS_100E"].to_numpy() / df.loc[m, "WS_100E"].to_numpy()
    assert ratio[0] == pytest.approx(1.0, abs=1e-3), "開頭沒有偏移"
    assert ratio[-1] == pytest.approx(1.10, abs=1e-3), "結尾偏移 10%"


def test_inject_noise_inflates_std_not_mean():
    """雜訊放大幾乎不改變平均值 —— 這正是只看 mean 抓不到它的原因。"""
    df = _toy_1hz()
    ep = Episode("WS_100E", pd.Timestamp("2017-06-01 01:00"),
                 pd.Timestamp("2017-06-01 03:00"), "noise", 4.0, 2)
    out, _ = apply_episodes(df, [ep])
    m = (out.TIMESTAMP >= ep.start) & (out.TIMESTAMP < ep.end)
    before, after = df.loc[m, "WS_100E"], out.loc[m, "WS_100E"]
    assert after.mean() == pytest.approx(before.mean(), abs=0.05)
    assert after.std() > before.std() * 2.5


def test_inject_leaves_other_channels_untouched():
    """只污染目標通道，其他通道必須原封不動 —— 否則冗餘比較就失去意義。"""
    df = _toy_1hz()
    ep = Episode("WS_100E", pd.Timestamp("2017-06-01 01:00"),
                 pd.Timestamp("2017-06-01 02:00"), "stuck", 1.0, 0)
    out, _ = apply_episodes(df, [ep])
    for ch in ["WS_100W", "WS_69W", "WS_38W"]:
        assert (out[ch].to_numpy() == df[ch].to_numpy()).all()


def test_label_windows_marks_overlapping_windows():
    df = _toy_1hz()
    ep = Episode("WS_100E", pd.Timestamp("2017-06-01 01:00"),
                 pd.Timestamp("2017-06-01 02:00"), "stuck", 1.0, 0)
    _, labels = apply_episodes(df, [ep])
    windows = pd.Series(pd.date_range("2017-06-01", periods=36, freq="10min"))
    lab = label_windows(windows, labels)
    assert lab["is_fault"].sum() == 6, "1 小時 = 6 個 10 分鐘窗"
    assert set(lab.loc[lab.is_fault, "fault_type"]) == {"stuck"}


def test_plan_episodes_is_reproducible():
    idx = pd.date_range("2017-01-01", "2018-12-31", freq="10min")
    a = plan_episodes(idx, seed=7)
    b = plan_episodes(idx, seed=7)
    assert len(a) == len(b) and a[0].start == b[0].start and a[0].channel == b[0].channel


# --- Extended Isolation Forest ---------------------------------------------


def test_c_factor_known_values():
    """c(n) = 2H(n-1) - 2(n-1)/n，是 IF 與 EIF 共用的路徑長度正規化項。"""
    from wtad.eif import c_factor

    assert c_factor(1) == 0.0
    assert c_factor(2) == pytest.approx(1.0, abs=1e-9)
    assert c_factor(256) == pytest.approx(10.2448, abs=1e-3)


def test_eif_extension_level_zero_matches_standard_if():
    """ex=0 只有 1 個非零座標 = 軸平行切分，應該退化成標準 Isolation Forest。

    這是實作正確性最強的一個檢查：如果斜切的數學寫錯了，
    退化情形不會跟 sklearn 對得上。
    """
    from sklearn.ensemble import IsolationForest

    from wtad.eif import ExtendedIsolationForest

    rng = np.random.default_rng(0)
    t = rng.normal(0, 1, 3000)
    X = np.c_[t + rng.normal(0, 0.12, 3000), t + rng.normal(0, 0.12, 3000)]
    probe = np.array([[3.0, -3.0], [-3.0, 3.0], [2.0, 2.0], [0.0, 0.0]])

    s_sk = -IsolationForest(n_estimators=300, max_samples=256,
                            random_state=0).fit(X).score_samples(probe)
    s_ax = ExtendedIsolationForest(n_estimators=300, max_samples=256,
                                   extension_level=0, random_state=0).fit(X).score(probe)
    # 兩者都是隨機演算法，不會逐點相同，但排序與量級必須一致
    assert np.corrcoef(s_sk, s_ax)[0, 1] > 0.98
    assert np.abs(s_sk - s_ax).max() < 0.05


def test_eif_scores_are_valid_probabilities():
    from wtad.eif import ExtendedIsolationForest

    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (2000, 4))
    s = ExtendedIsolationForest(n_estimators=60, max_samples=256,
                                random_state=0).fit(X).score(X)
    assert len(s) == len(X)
    assert np.isfinite(s).all()
    assert (s > 0).all() and (s < 1).all()


def test_eif_flags_obvious_outliers():
    from wtad.eif import ExtendedIsolationForest

    rng = np.random.default_rng(2)
    X = rng.normal(0, 1, (2000, 4))
    out = np.full((5, 4), 12.0)
    m = ExtendedIsolationForest(n_estimators=120, max_samples=256, random_state=0).fit(X)
    assert m.score(out).min() > np.quantile(m.score(X), 0.99)


def test_eif_is_reproducible():
    from wtad.eif import ExtendedIsolationForest

    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (1500, 5))
    kw = dict(n_estimators=40, max_samples=256, random_state=11)
    a = ExtendedIsolationForest(**kw).fit(X).score(X)
    b = ExtendedIsolationForest(**kw).fit(X).score(X)
    assert np.allclose(a, b)


def test_eif_extension_level_is_clamped():
    """extension_level 超出 [0, d-1] 要被夾住，不能炸掉。"""
    from wtad.eif import ExtendedIsolationForest

    rng = np.random.default_rng(4)
    X = rng.normal(0, 1, (800, 3))
    m = ExtendedIsolationForest(n_estimators=20, max_samples=128,
                                extension_level=999, random_state=0).fit(X)
    assert m.extension_level_ == 2  # d - 1


def test_model_registry_covers_all_models():
    """make_model 的名稱要和 model_comparison.csv 的 model 欄位一致。"""
    from wtad.models import MODEL_REGISTRY, build_models

    names = {m.name for m in build_models()}
    assert names == set(MODEL_REGISTRY)
    assert "extended_iforest" in names


def test_seed_override_does_not_collide():
    """--seed-noise 會覆寫 random_state，不能和具名引數撞成 duplicate keyword。"""
    from wtad.models import make_model

    for n in ("isolation_forest", "extended_iforest", "ocsvm"):
        assert make_model(n, None, random_state=99).params["random_state"] == 99
