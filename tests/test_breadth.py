"""新高値・新安値（NH-NL）・RS・乖離・業種RSの単体テスト（ネットワークなし）。

本番の表計算（pandasの一括計算）を、1銘柄ずつ・1日ずつ素朴なループで書いた別実装と突き合わせる。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import breadth as B  # noqa: E402

CFG = B.merge_cfg({"min_industry_members": 3})


def synthetic_universe(seed=3, n_days=430, n_tickers=45):
    rng = np.random.default_rng(seed)
    dates = pd.Index(pd.bdate_range("2024-01-02", periods=n_days).strftime("%Y-%m-%d"))
    close, high, low, vol = {}, {}, {}, {}
    for k in range(n_tickers):
        drift = rng.normal(0.0006, 0.0015)
        sigma = rng.uniform(0.01, 0.025)
        start = rng.uniform(15, 120)
        if k == 0:
            start, drift = 6.0, 0.0  # 低位株（価格条件で母集団から外れる）
        r = rng.normal(drift, sigma, n_days)
        c = start * np.cumprod(1 + r)
        sym = f"T{k:02d}"
        close[sym] = c
        high[sym] = c * (1 + rng.uniform(0.0, 0.02, n_days))
        low[sym] = c * (1 - rng.uniform(0.0, 0.02, n_days))
        vol[sym] = np.full(n_days, 1_000_000.0) * (0.001 if k == 1 else 1.0)  # k=1は売買代金が足りない（株価が数倍になっても届かない）
    mk = lambda d: pd.DataFrame(d, index=dates)  # noqa: E731
    return mk(close), mk(high), mk(low), mk(vol)


def ref_nhnl(close, high, low, vol, cfg, real=None):
    """素朴な別実装。戻り値: (nh, nl, eligible, rs) いずれも ndarray[日, 銘柄]"""
    C, H, L, V = (x.to_numpy() for x in (close, high, low, vol))
    R = None if real is None else real.to_numpy()
    n, m = C.shape
    nh = np.zeros((n, m), bool)
    nl = np.zeros((n, m), bool)
    el = np.zeros((n, m), bool)
    rs = np.full((n, m), np.nan)

    for i in range(n):
        score = [None] * m
        for j in range(m):
            if i >= 252:
                score[j] = sum(w * (C[i, j] / C[i - p, j] - 1.0) for p, w in zip(B.RS_N, B.RS_W))
        for j in range(m):
            dvm = (C[i - 49 : i + 1, j] * V[i - 49 : i + 1, j]).mean() if i >= 49 else None
            el[i, j] = score[j] is not None and C[i, j] >= cfg["min_price"] and dvm is not None and dvm >= cfg["min_dollar_volume"]
        pool = [score[j] for j in range(m) if el[i, j]]
        for j in range(m):
            if el[i, j]:
                less = sum(1 for s_ in pool if s_ < score[j])
                equal = sum(1 for s_ in pool if s_ == score[j])
                rs[i, j] = 1.0 + 98.0 * (less + (equal + 1) / 2.0) / len(pool)
            if el[i, j] and i >= 251 and (R is None or R[i, j]):
                nh[i, j] = H[i, j] >= H[i - 251 : i + 1, j].max()
                nl[i, j] = L[i, j] <= L[i - 251 : i + 1, j].min()
    return nh, nl, el, rs


class MatchesLiteralReference(unittest.TestCase):
    def test_random_universe_matches_loop_implementation(self):
        close, high, low, vol = synthetic_universe()
        core = B.compute_core(close, high, low, vol, CFG)
        nh, nl, el, rs = ref_nhnl(close, high, low, vol, CFG)
        np.testing.assert_array_equal(core["eligible"].to_numpy(), el)
        np.testing.assert_allclose(core["rs"].to_numpy(), rs, equal_nan=True, atol=1e-9)
        np.testing.assert_array_equal(core["nh"].to_numpy(), nh)
        np.testing.assert_array_equal(core["nl"].to_numpy(), nl)
        # 空振りでないこと：新高値・新安値の両方が、ある程度の日数・銘柄で出ている
        self.assertGreater(nh.sum(), 100)
        self.assertGreater(nl.sum(), 30)
        self.assertGreater((el & ~nh & ~nl).sum(), 500)

    def test_other_settings_also_match(self):
        cfg = B.merge_cfg({"min_price": 20, "min_dollar_volume": 20_000_000})
        close, high, low, vol = synthetic_universe(seed=11)
        core = B.compute_core(close, high, low, vol, cfg)
        nh, nl, el, _ = ref_nhnl(close, high, low, vol, cfg)
        np.testing.assert_array_equal(core["nh"].to_numpy(), nh)
        np.testing.assert_array_equal(core["nl"].to_numpy(), nl)
        np.testing.assert_array_equal(core["eligible"].to_numpy(), el)

    def test_real_mask_matches_reference(self):
        close, high, low, vol = synthetic_universe(seed=4)
        real = pd.DataFrame(True, index=close.index, columns=close.columns)
        rng = np.random.default_rng(0)
        real.loc[:, :] = rng.random(real.shape) > 0.1  # 1割の日は取引なし（前日値で埋めた日）の想定
        core = B.compute_core(close, high, low, vol, CFG, real)
        nh, nl, _, _ = ref_nhnl(close, high, low, vol, CFG, real)
        np.testing.assert_array_equal(core["nh"].to_numpy(), nh)
        np.testing.assert_array_equal(core["nl"].to_numpy(), nl)
        plain = B.compute_core(close, high, low, vol, CFG)
        self.assertLess(core["nh"].sum().sum(), plain["nh"].sum().sum())


def scenario(n=420, extra=25):
    """UP=上昇し続ける、DN=下落し続ける、PEAK=250日前に天井をつけて以降は下落。ほかは母集団を厚くする緩やかな銘柄。"""
    dates = pd.Index(pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d"))
    up = 20 * np.cumprod(np.full(n, 1.004))
    down = 80 * np.cumprod(np.full(n, 0.998))
    peak = np.concatenate([20 * np.cumprod(np.full(n - 150, 1.005)), 20 * 1.005 ** (n - 150) * np.cumprod(np.full(150, 0.998))])
    close = pd.DataFrame({"UP": up, "DN": down, "PEAK": peak}, index=dates)
    for k in range(extra):
        close[f"X{k}"] = 30 * np.cumprod(np.full(n, 1.0 + 0.0001 * k))
    high, low = close * 1.005, close * 0.995
    vol = pd.DataFrame(1_000_000.0, index=dates, columns=close.columns)
    return close, high, low, vol


class Behavior(unittest.TestCase):
    def test_ineligible_names_are_excluded_from_universe_and_rs(self):
        close, high, low, vol = synthetic_universe()
        core = B.compute_core(close, high, low, vol, CFG)
        self.assertFalse(core["eligible"]["T00"].any())  # 株価10ドル未満
        self.assertFalse(core["eligible"]["T01"].any())  # 売買代金不足
        self.assertTrue(core["rs"]["T00"].isna().all())
        last = core["rs"].iloc[-1].dropna()
        self.assertGreaterEqual(last.min(), 1.0)
        self.assertLessEqual(last.max(), 99.0)
        self.assertFalse(core["nh"][["T00", "T01"]].to_numpy().any())
        self.assertFalse(core["nl"][["T00", "T01"]].to_numpy().any())

    def test_uptrend_makes_new_highs_and_downtrend_new_lows(self):
        close, high, low, vol = scenario()
        core = B.compute_core(close, high, low, vol, CFG)
        self.assertTrue(core["nh"]["UP"].iloc[-1])
        self.assertFalse(core["nl"]["UP"].iloc[-1])
        self.assertTrue(core["nl"]["DN"].iloc[-1])
        self.assertFalse(core["nh"]["DN"].iloc[-1])

    def test_old_peak_is_not_a_new_high_and_no_new_low_while_above_the_year_low(self):
        close, high, low, vol = scenario()
        core = B.compute_core(close, high, low, vol, CFG)
        self.assertFalse(core["nh"]["PEAK"].iloc[-1])  # 150日前の天井から下落中
        self.assertFalse(core["nl"]["PEAK"].iloc[-1])  # 1年前の水準よりは上
        self.assertTrue(core["nh"]["PEAK"].iloc[-151])  # 天井をつけた日は新高値だった

    def test_tie_with_year_high_counts_and_one_tick_below_does_not(self):
        close, high, low, vol = scenario()
        h = high.copy()
        top = float(h["X3"].iloc[:-1].max()) * 1.0  # 直前までの高値
        h.loc[h.index[-1], "X3"] = top  # 当日の高値がちょうど並ぶ
        self.assertTrue(B.compute_core(close, h, low, vol, CFG)["nh"]["X3"].iloc[-1])
        h.loc[h.index[-1], "X3"] = top - 0.01
        self.assertFalse(B.compute_core(close, h, low, vol, CFG)["nh"]["X3"].iloc[-1])

    def test_new_high_uses_intraday_high_not_close(self):
        close, high, low, vol = scenario()
        h = high.copy()
        h.loc[h.index[-1], "X5"] = float(h["X5"].max()) * 1.2  # 終値は据え置き、ザラ場で高値を更新
        core = B.compute_core(close, h, low, vol, CFG)
        self.assertTrue(core["nh"]["X5"].iloc[-1])

    def test_count_series(self):
        close, high, low, vol = synthetic_universe()
        core = B.compute_core(close, high, low, vol, CFG)
        cs = B.count_series(core)
        self.assertEqual(int(cs["nh"].iloc[-1]), int(core["nh"].iloc[-1].sum()))
        self.assertEqual(int(cs["nl"].iloc[-1]), int(core["nl"].iloc[-1].sum()))
        self.assertEqual(int(cs["net"].iloc[-1]), int(cs["nh"].iloc[-1] - cs["nl"].iloc[-1]))
        self.assertEqual(int(cs["eligible"].iloc[-1]), int(core["eligible"].iloc[-1].sum()))
        self.assertAlmostEqual(cs["net10"].iloc[-1], cs["net"].iloc[-10:].mean())  # 10日単純平均
        self.assertAlmostEqual(cs["cum"].iloc[-1], cs["net"].fillna(0).sum())  # 累積NH-NL
        self.assertAlmostEqual(cs["cum"].iloc[-1] - cs["cum"].iloc[-2], cs["net"].iloc[-1])
        self.assertTrue(np.isnan(cs["net"].iloc[10]))  # 母集団がまだない序盤は空
        self.assertTrue(np.isnan(cs["net10"].iloc[10]))

    def test_money_flow_follows_where_the_close_sits_in_the_range(self):
        close, high, low, vol = scenario()
        h, lo, c = high.copy(), low.copy(), close.copy()
        last = c.index[-1]
        for sym, (hh, ll, cc) in {"X1": (51.0, 49.0, 51.0), "X2": (51.0, 49.0, 49.0), "X3": (51.0, 49.0, 50.0), "X4": (50.0, 50.0, 50.0)}.items():
            h.loc[last, sym], lo.loc[last, sym], c.loc[last, sym] = hh, ll, cc
        core = B.compute_core(c, h, lo, vol, CFG)
        dv = lambda sym: float(c.loc[last, sym] * vol.loc[last, sym])  # noqa: E731
        self.assertAlmostEqual(core["mf_dv"].loc[last, "X1"], dv("X1"))  # 高値引け＝全額流入
        self.assertAlmostEqual(core["mf_dv"].loc[last, "X2"], -dv("X2"))  # 安値引け＝全額流出
        self.assertAlmostEqual(core["mf_dv"].loc[last, "X3"], 0.0)  # 真ん中＝0
        self.assertAlmostEqual(core["mf_dv"].loc[last, "X4"], 0.0)  # 高値＝安値の日は0（ゼロ除算しない）
        self.assertAlmostEqual(core["dv_el"].loc[last, "X1"], dv("X1"))
        self.assertTrue(np.isfinite(core["mf_dv"].to_numpy()).all())

    def test_money_flow_ignores_ineligible_stocks(self):
        close, high, low, vol = synthetic_universe()
        core = B.compute_core(close, high, low, vol, CFG)
        self.assertEqual(float(core["mf_dv"]["T00"].abs().sum()), 0.0)  # 株価10ドル未満
        self.assertEqual(float(core["dv_el"]["T01"].sum()), 0.0)  # 売買代金不足

    def test_universe_funnel_adds_up(self):
        close, high, low, vol = synthetic_universe()
        f = B.compute_core(close, high, low, vol, CFG)["funnel"]
        self.assertEqual(f["all"], close.shape[1])
        self.assertEqual(f["short_history"] + f["low_price"] + f["low_dollar_volume"] + f["eligible"], f["all"])
        self.assertEqual(f["eligible"], int(B.compute_core(close, high, low, vol, CFG)["eligible"].iloc[-1].sum()))
        self.assertGreaterEqual(f["low_price"], 1)  # T00（株価10ドル未満）
        self.assertGreaterEqual(f["low_dollar_volume"], 1)  # T01

    def test_funnel_counts_short_history_first(self):
        close, high, low, vol = scenario()
        c, h, lo = close.copy(), high.copy(), low.copy()
        c.loc[c.index[:-100], "X2"] = np.nan  # 上場して100日しかたっていない銘柄
        h.loc[h.index[:-100], "X2"] = np.nan
        lo.loc[lo.index[:-100], "X2"] = np.nan
        f = B.compute_core(c, h, lo, vol, CFG)["funnel"]
        self.assertEqual(f["short_history"], 1)

    def test_vol_ratio_uses_prior_50_days(self):
        close, high, low, vol = scenario()
        v = vol.copy()
        v.loc[v.index[-1], "X1"] = 3_000_000.0
        core = B.compute_core(close, high, low, v, CFG)
        self.assertAlmostEqual(core["vol_ratio"]["X1"].iloc[-1], 3.0)


class Alignment(unittest.TestCase):
    def test_gaps_are_filled_up_to_limit_and_volume_zero(self):
        cal = pd.Index(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12", "2026-01-13"])
        idx = pd.to_datetime(["2026-01-05", "2026-01-12", "2026-01-13"])
        df = pd.DataFrame({"Close": [10.0, 11.0, 12.0], "High": [10.5, 11.5, 12.5], "Low": [9.5, 10.5, 11.5], "Volume": [100, 200, 300]}, index=idx)
        out = B.align_frames({"AAA": df}, cal, gap_limit=3)
        c = out["close"]["AAA"].tolist()
        self.assertEqual(c[:4], [10.0, 10.0, 10.0, 10.0])  # 3営業日までは前日値で埋める
        self.assertTrue(np.isnan(c[4]))  # それを超えた分は空のまま
        self.assertEqual(c[5:], [11.0, 12.0])
        self.assertEqual(out["volume"]["AAA"].tolist()[1], 0.0)

    def test_empty_or_broken_tickers_are_skipped(self):
        cal = pd.Index(["2026-01-05", "2026-01-06"])
        good = pd.DataFrame({"Close": [1.0, 2.0], "High": [1, 2], "Low": [1, 2], "Volume": [1, 1]}, index=pd.to_datetime(cal))
        out = B.align_frames({"GOOD": good, "EMPTY": pd.DataFrame(), "NONE": None}, cal)
        self.assertEqual(list(out["close"].columns), ["GOOD"])


class HeldBack(unittest.TestCase):
    """最終日の株価が取得元に出そろっていないときは、その日を使わない。"""

    def real(self, counts, n_syms=100):
        dates = pd.bdate_range("2026-11-02", periods=len(counts)).strftime("%Y-%m-%d")
        data = {f"S{i}": [i < c for c in counts] for i in range(n_syms)}
        return pd.DataFrame(data, index=pd.Index(dates))

    def test_normal_day_is_kept(self):
        self.assertIsNone(B.incomplete_last_day(self.real([100, 99, 100, 100, 99, 100, 99, 100])))

    def test_slightly_fewer_stocks_is_still_normal(self):
        self.assertIsNone(B.incomplete_last_day(self.real([100, 100, 100, 100, 100, 100, 96])))  # 96%

    def test_half_filled_last_day_is_held_back(self):
        r = B.incomplete_last_day(self.real([100, 100, 100, 100, 100, 100, 55]))
        self.assertEqual((r["have"], r["expected"]), (55, 100))
        self.assertEqual(r["date"], "2026-11-10")
        self.assertAlmostEqual(r["ratio"], 0.55)

    def test_boundary_is_95_percent(self):
        self.assertIsNone(B.incomplete_last_day(self.real([100] * 6 + [95])))
        self.assertIsNotNone(B.incomplete_last_day(self.real([100] * 6 + [94])))

    def test_a_single_odd_earlier_day_does_not_shift_the_baseline(self):
        # 前の数日のうち1日だけ少なくても、中央値で見るので最終日の判定はぶれない
        self.assertIsNone(B.incomplete_last_day(self.real([100, 100, 60, 100, 100, 100, 100])))

    def test_too_short_history_is_ignored(self):
        self.assertIsNone(B.incomplete_last_day(self.real([100, 10, 10])))


class Divergence(unittest.TestCase):
    def series(self, idx_vals, net_vals):
        d = pd.Index(pd.bdate_range("2025-01-01", periods=len(idx_vals)).strftime("%Y-%m-%d"))
        return pd.Series(idx_vals, index=d, dtype=float), pd.Series(net_vals, index=d, dtype=float)

    def test_flags_when_index_near_high_but_net_highs_faded(self):
        idx, net = self.series(np.linspace(100, 120, 100), [200.0] * 60 + [200 - 3.0 * i for i in range(40)])
        dv = B.divergence(idx, net, CFG)
        self.assertEqual(int(dv["on"].iloc[-1]), 1)  # 指数は高値、NH-NLはピークの約4割
        self.assertEqual(int(dv["on"].iloc[59]), 0)

    def test_not_flagged_when_both_move_together(self):
        idx, net = self.series(np.linspace(100, 120, 100), np.linspace(50, 200, 100))
        self.assertEqual(int(B.divergence(idx, net, CFG)["on"].iloc[-1]), 0)

    def test_not_flagged_when_index_also_fell(self):
        idx, net = self.series(list(np.linspace(100, 130, 60)) + list(np.linspace(130, 105, 40)), [200.0] * 60 + [200 - 3.0 * i for i in range(40)])
        dv = B.divergence(idx, net, CFG)
        self.assertEqual(int(dv["near"].iloc[-1]), 0)
        self.assertEqual(int(dv["on"].iloc[-1]), 0)

    def test_threshold_edge(self):
        idx, net = self.series([100.0] * 80, [200.0] * 60 + [152.0] * 20)  # 24%減 → まだ警戒でない
        self.assertEqual(int(B.divergence(idx, net, CFG)["on"].iloc[-1]), 0)
        idx, net = self.series([100.0] * 80, [200.0] * 60 + [148.0] * 20)  # 26%減 → 警戒
        self.assertEqual(int(B.divergence(idx, net, CFG)["on"].iloc[-1]), 1)

    def test_peak_not_positive_requires_net_not_positive(self):
        idx, net = self.series([100.0] * 80, [-50.0] * 80)  # 60日間ずっとマイナス
        self.assertEqual(int(B.divergence(idx, net, CFG)["on"].iloc[-1]), 1)
        idx, net = self.series([100.0] * 80, [-50.0] * 60 + [10.0] * 20)  # プラスに戻っている
        self.assertEqual(int(B.divergence(idx, net, CFG)["on"].iloc[-1]), 0)

    def test_not_judged_without_enough_history(self):
        idx, net = self.series([100.0] * 30, [100.0] * 30)
        self.assertEqual(int(B.divergence(idx, net, CFG)["on"].sum()), 0)

    def test_reason_text(self):
        idx, net = self.series([100.0] * 80, [200.0] * 60 + [140.0] * 20)
        dv = B.divergence(idx, net, CFG)
        text = B.divergence_reason(100.0, dv.iloc[-1], 140.0)
        self.assertIn("高値圏", text)
        self.assertIn("70%", text)
        self.assertIn("+140", text)
        neg = B.divergence_reason(100.0, B.divergence(*self.series([100.0] * 80, [200.0] * 60 + [-20.0] * 20), CFG).iloc[-1], -20.0)
        self.assertIn("マイナスまで低下", neg)
        self.assertNotIn("-10%", neg)
        calm = B.divergence_reason(100.0, B.divergence(*self.series([100.0] * 80, [200.0] * 80), CFG).iloc[-1], 200.0)
        self.assertIn("揃っている", calm)


def fake_core(n_days=70):
    """3業種×4銘柄の手作りデータ。A=常に強い、B=常に弱い、C=だんだん強くなる。"""
    dates = pd.Index(pd.bdate_range("2025-06-02", periods=n_days).strftime("%Y-%m-%d"))
    cols = [f"A{i}" for i in range(4)] + [f"B{i}" for i in range(4)] + [f"C{i}" for i in range(4)]
    rs = pd.DataFrame(0.0, index=dates, columns=cols)
    rs.loc[:, [c for c in cols if c[0] == "A"]] = 90.0
    rs.loc[:, [c for c in cols if c[0] == "B"]] = 50.0
    # C は長く20のまま、最後の6日で20→80に急上昇し、終盤（直近3日目）でBの50を抜く
    ramp = np.concatenate([np.full(n_days - 6, 20.0), np.linspace(20.0, 80.0, 6)])
    for c in cols:
        if c[0] == "C":
            rs[c] = ramp
    elig = pd.DataFrame(True, index=dates, columns=cols)
    nh = pd.DataFrame(False, index=dates, columns=cols)
    nh.loc[dates[-1], ["A0", "A1", "C0"]] = True  # 今日の新高値
    nl = pd.DataFrame(False, index=dates, columns=cols)
    nl.loc[dates[-1], ["B0", "B1"]] = True  # 今日の新安値
    close = pd.DataFrame(100.0, index=dates, columns=cols)
    hi52 = pd.DataFrame(100.0, index=dates, columns=cols)
    close.loc[dates[-1], ["B0", "B1", "B2", "B3"]] = 80.0  # Bは高値から20%下（高値圏ではない）
    # 資金の向き。売買代金は全銘柄1000。A＝毎日+600（流入）、B＝毎日−300（流出）、Cは長く0で、最後の5日だけ+1000（全額流入）
    dv_el = pd.DataFrame(1000.0, index=dates, columns=cols)
    mf_dv = pd.DataFrame(0.0, index=dates, columns=cols)
    mf_dv.loc[:, [c for c in cols if c[0] == "A"]] = 600.0
    mf_dv.loc[:, [c for c in cols if c[0] == "B"]] = -300.0
    mf_dv.loc[dates[-5:], [c for c in cols if c[0] == "C"]] = 1000.0
    return {"rs": rs, "eligible": elig, "nh": nh, "nl": nl, "close": close, "hi52": hi52, "mf_dv": mf_dv, "dv_el": dv_el}


class Industries(unittest.TestCase):
    def setUp(self):
        self.core = fake_core()
        cols = self.core["rs"].columns
        self.ind = pd.Series({c: {"A": "Alpha", "B": "Beta", "C": "Gamma"}[c[0]] for c in cols})
        self.sec = pd.Series({c: "Sector " + c[0] for c in cols})
        self.en = pd.Series({c: {"A": "Alpha Industry", "B": "Beta Industry", "C": "Gamma Industry"}[c[0]] for c in cols})
        self.out = B.industry_table(self.core, self.ind, self.sec, CFG, 60, self.en)
        self.rows = {r["name"]: r for r in self.out["rows"]}

    def test_money_flow_by_period(self):
        a, b, g = self.rows["Alpha"], self.rows["Beta"], self.rows["Gamma"]
        self.assertEqual(a["flow"], {"5": 0.6, "20": 0.6, "60": 0.6})
        self.assertEqual(b["flow"], {"5": -0.3, "20": -0.3, "60": -0.3})
        self.assertEqual(g["flow"], {"5": 1.0, "20": 0.25, "60": 0.083})  # 最後の5日だけ流入なので、期間が長いほど薄まる
        self.assertEqual(self.out["windows"], [5, 20, 60])
        # 市場全体：1日12000のうち、A・Bで+1200、Cの最後の5日は+4000
        self.assertEqual(self.out["market_flow"]["5"], round(5200 / 12000, 3))
        self.assertEqual(self.out["market_flow"]["20"], round((20 * 1200 + 5 * 4000) / (20 * 12000), 3))

    def test_money_flow_breadth_counts_members_with_inflow(self):
        self.assertEqual(self.rows["Alpha"]["flow_pos"]["20"], 100.0)
        self.assertEqual(self.rows["Beta"]["flow_pos"]["20"], 0.0)
        self.core["mf_dv"].loc[:, "A0"] = -100.0  # 4銘柄のうち1銘柄だけ流出に変える
        out = B.industry_table(self.core, self.ind, self.sec, CFG, 60, self.en)
        alpha = {r["name"]: r for r in out["rows"]}["Alpha"]
        self.assertEqual(alpha["flow_pos"]["5"], 75.0)
        self.assertEqual(alpha["flow"]["5"], round((3 * 600 - 100) / 4000, 3))

    def test_trails_are_weekly_and_end_at_today(self):
        g = self.rows["Gamma"]
        self.assertEqual(len(g["rs_trail"]), 5)
        self.assertEqual(g["rs_trail"][-1], g["rs"])
        self.assertEqual(g["flow_trail"]["5"], [0.0, 0.0, 0.0, 0.0, 1.0])  # 4週間は流入なし、直近の週だけ流入
        self.assertEqual(g["flow_trail"]["5"][-1], g["flow"]["5"])
        self.assertEqual(len(self.out["trail_dates"]), 5)
        self.assertEqual(self.out["trail_dates"][-1], str(self.core["rs"].index[-1]))

    def test_flow_is_empty_when_history_is_shorter_than_the_period(self):
        out = B.industry_table(fake_core(n_days=40), self.ind, self.sec, CFG, 60, self.en)
        a = {r["name"]: r for r in out["rows"]}["Alpha"]
        self.assertEqual(a["flow"]["60"], None)  # 60日ぶんの履歴がない
        self.assertEqual(a["flow"]["20"], 0.6)

    def test_ranks_and_average(self):
        self.assertEqual(self.rows["Alpha"]["rank"], 1)
        self.assertEqual(self.rows["Alpha"]["rs"], 90.0)
        self.assertEqual(self.rows["Gamma"]["rs"], 80.0)
        self.assertEqual(self.rows["Gamma"]["rank"], 2)  # 直近でBを抜いた
        self.assertEqual(self.rows["Beta"]["rank"], 3)
        self.assertEqual([r["name"] for r in self.out["rows"]], ["Alpha", "Gamma", "Beta"])  # 順位順

    def test_rank_changes_are_positive_when_improved(self):
        g = self.rows["Gamma"]
        self.assertEqual(g["d5"], 1)  # 5日前は3位、いまは2位 → 順位が1つ上がった（+1）
        self.assertEqual(g["d20"], 1)
        self.assertEqual(self.rows["Alpha"]["d5"], 0)
        self.assertEqual(self.rows["Alpha"]["d20"], 0)
        self.assertEqual(self.rows["Beta"]["d5"], -1)  # Gammaに抜かれて順位が1つ下がった

    def test_new_high_new_low_counts_and_near_high_rate(self):
        a, b, g = self.rows["Alpha"], self.rows["Beta"], self.rows["Gamma"]
        self.assertEqual((a["nh"], a["nl"]), (2, 0))  # 4銘柄中、今日の新高値2・新安値0
        self.assertEqual((b["nh"], b["nl"]), (0, 2))
        self.assertEqual((g["nh"], g["nl"]), (1, 0))
        self.assertEqual(a["near_rate"], 100.0)  # 高値圏（52週高値の98%以上）にいる割合
        self.assertEqual(b["near_rate"], 0.0)
        self.assertEqual(a["name_en"], "Alpha Industry")

    def test_top_members_and_history(self):
        top = self.rows["Alpha"]["top"]
        self.assertEqual(len(top), 4)
        self.assertEqual({t[0] for t in top}, {"A0", "A1", "A2", "A3"})
        self.assertTrue(all(t[1] == 90.0 for t in top))
        self.assertTrue(next(t for t in top if t[0] == "A0")[2])  # 今日の新高値フラグ
        self.assertFalse(next(t for t in top if t[0] == "A3")[2])
        hist = self.rows["Gamma"]["hist"]
        self.assertEqual(hist[-1], 2)
        self.assertEqual(hist[0], 3)  # 26週前（データ上は最古）はまだ3位
        self.assertEqual(len(hist), len(self.out["dates"]))
        self.assertEqual(self.rows["Alpha"]["sector"], "Sector A")

    def test_small_industries_are_hidden(self):
        cols = list(self.core["rs"].columns)
        ind = self.ind.copy()
        ind["C3"] = "Tiny"  # Gammaが3銘柄に、Tinyが1銘柄に
        out = B.industry_table(self.core, ind, self.sec, B.merge_cfg({"min_industry_members": 4}), 60)
        names = [r["name"] for r in out["rows"]]
        self.assertNotIn("Tiny", names)
        self.assertNotIn("Gamma", names)  # 3銘柄は閾値4に満たない


class Payload(unittest.TestCase):
    def make_info(self, syms):
        return pd.DataFrame(
            {
                "name": [f"Company {s} Inc. Common Stock" for s in syms],
                "sector": ["テック" if i % 2 else "ヘルスケア" for i in range(len(syms))],
                "industry": [f"業種{i % 5}" for i in range(len(syms))],
                "industry_en": [f"Industry {i % 5}" for i in range(len(syms))],
            },
            index=syms,
        )

    def test_end_to_end_payload_is_valid_json_and_consistent(self):
        close, high, low, vol = synthetic_universe(seed=5, n_days=520)
        frames = {"close": close, "high": high, "low": low, "volume": vol}
        index_close = pd.Series(np.linspace(4000, 5200, len(close)), index=close.index)
        syms = list(close.columns)
        info = self.make_info(syms)
        payload = B.build_payload(frames, index_close, info, CFG, {"universe": len(syms), "fetched": len(syms)}, "2026-12-08T00:00:00+00:00")
        text = json.dumps(payload, allow_nan=False)  # NaNが混ざるとここで落ちる
        p = json.loads(text)
        s = p["series"]
        self.assertEqual(len(s["dates"]), 260)
        for key in ("nh", "nl", "net", "net10", "eligible", "index", "div"):
            self.assertEqual(len(s[key]), 260)
        self.assertEqual(p["summary"]["nh"], s["nh"][-1])
        self.assertEqual(p["summary"]["nl"], s["nl"][-1])
        self.assertEqual(p["summary"]["net"], s["nh"][-1] - s["nl"][-1])
        self.assertEqual(p["summary"]["net"], s["net"][-1])
        self.assertEqual(len(s["cum"]), 260)
        self.assertEqual(s["cum"][0], 0)  # 累積は表示の先頭を0にそろえる
        self.assertEqual(s["cum"][-1] - s["cum"][-2], s["net"][-1])
        f = p["meta"]["funnel"]
        self.assertEqual(f["all"], len(syms))
        self.assertEqual(f["short_history"] + f["low_price"] + f["low_dollar_volume"] + f["eligible"], f["all"])
        self.assertEqual(f["eligible"], p["summary"]["eligible"])
        r0 = p["industries"]["rows"][0]
        self.assertEqual(set(r0["flow"]), {"5", "20", "60"})
        self.assertEqual(len(r0["flow_trail"]["20"]), 5)
        self.assertEqual(p["industries"]["windows"], [5, 20, 60])
        self.assertEqual(p["summary"]["nh"], len(p["highs"]))  # 一覧は当日の新高値すべて（上限未満のとき）
        self.assertEqual(p["summary"]["nl"], len(p["lows"]))
        self.assertGreater(p["summary"]["nh"] + p["summary"]["nl"], 0)
        hs = [x[3] for x in p["highs"]]
        self.assertEqual(hs, sorted(hs, reverse=True))  # 新高値はRSの強い順
        ls = [x[3] for x in p["lows"]]
        self.assertEqual(ls, sorted(ls))  # 新安値はRSの弱い順
        row = (p["highs"] or p["lows"])[0]
        self.assertEqual(len(row), 8)
        self.assertTrue(row[1].startswith("Company "))
        self.assertNotIn("Common Stock", row[1])
        self.assertTrue(row[2].startswith("業種"))
        self.assertEqual(p["asof"], s["dates"][-1])
        self.assertIn("reason", p["summary"]["divergence"])
        self.assertGreater(len(p["industries"]["rows"]), 0)
        self.assertTrue(p["industries"]["rows"][0]["name"].startswith("業種"))
        self.assertTrue(p["industries"]["rows"][0]["name_en"].startswith("Industry"))
        self.assertEqual(p["schema"], 2)
        self.assertNotIn("count", p["summary"])  # 旧版の項目は残らない

    def test_list_is_capped(self):
        close, high, low, vol = synthetic_universe(seed=5, n_days=520)
        frames = {"close": close, "high": high, "low": low, "volume": vol}
        index_close = pd.Series(np.linspace(4000, 5200, len(close)), index=close.index)
        info = self.make_info(list(close.columns))
        with mock.patch.dict(B.LIST_MAX, {"highs": 2, "lows": 1}):
            p = B.build_payload(frames, index_close, info, CFG, {}, "2026-12-08T00:00:00+00:00")
        self.assertLessEqual(len(p["highs"]), 2)
        self.assertLessEqual(len(p["lows"]), 1)

    def test_zero_price_and_infinite_values_do_not_break_the_payload(self):
        close, high, low, vol = synthetic_universe(seed=6, n_days=520)
        close.loc[close.index[-30:], "T05"] = 0.0  # データ異常：株価0
        frames = {"close": close, "high": high, "low": low, "volume": vol}
        index_close = pd.Series(np.linspace(4000, 5200, len(close)), index=close.index)
        syms = list(close.columns)
        info = pd.DataFrame({"name": syms, "sector": ["S"] * len(syms), "industry": [f"Ind{i % 5}" for i in range(len(syms))]}, index=syms)  # industry_en なしでも動く
        payload = B.build_payload(frames, index_close, info, CFG, {}, "2026-12-08T00:00:00+00:00")
        json.dumps(payload, allow_nan=False)  # 例外にならない
        self.assertFalse(B.compute_core(close, high, low, vol, CFG)["eligible"]["T05"].iloc[-1])

    def test_sanitize(self):
        self.assertEqual(B.sanitize({"a": [1.5, float("nan"), float("inf")], "b": {"c": float("-inf")}, "d": "x"}), {"a": [1.5, None, None], "b": {"c": None}, "d": "x"})

    def test_clean_name(self):
        self.assertEqual(B.clean_name("Apple Inc. - Common Stock"), "Apple Inc.")
        self.assertEqual(B.clean_name("Alibaba Group Holding Limited American Depositary Shares"), "Alibaba Group Holding Limited")
        self.assertEqual(B.clean_name(""), "")

    def test_unknown_cfg_key_is_rejected(self):
        with self.assertRaises(ValueError):
            B.merge_cfg({"nope": 1})
        cfg = json.loads((Path(__file__).resolve().parent.parent / "config.json").read_text(encoding="utf-8"))
        B.merge_cfg(cfg["breadth"])  # 本物の設定ファイルが受理される
        B.merge_cfg({"rs_min": 70, "ma_trend_days": 21})  # 旧版の項目が残っていても受理（無視）される


if __name__ == "__main__":
    unittest.main()
