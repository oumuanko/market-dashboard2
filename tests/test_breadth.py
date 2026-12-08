"""トレンドテンプレート・RS・乖離・業種RSの単体テスト（ネットワークなし）。

本番の表計算（pandasの一括計算）を、1銘柄ずつ・1日ずつ素朴なループで書いた別実装と突き合わせる。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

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


def ref_tt(close, high, low, vol, cfg):
    """素朴な別実装。戻り値: (tt, eligible, rs) いずれも ndarray[日, 銘柄]"""
    C, H, L, V = (x.to_numpy() for x in (close, high, low, vol))
    n, m = C.shape
    tt = np.zeros((n, m), bool)
    el = np.zeros((n, m), bool)
    rs = np.full((n, m), np.nan)

    def mean(a, i, k):
        return a[i - k + 1 : i + 1].mean() if i >= k - 1 else None

    for i in range(n):
        score = [None] * m
        for j in range(m):
            if i >= 252:
                score[j] = sum(w * (C[i, j] / C[i - p, j] - 1.0) for p, w in zip(B.RS_N, B.RS_W))
        for j in range(m):
            dvm = mean(C[:, j] * V[:, j], i, 50)
            el[i, j] = score[j] is not None and C[i, j] >= cfg["min_price"] and dvm is not None and dvm >= cfg["min_dollar_volume"]
        pool = [score[j] for j in range(m) if el[i, j]]
        for j in range(m):
            if el[i, j]:
                less = sum(1 for s in pool if s < score[j])
                equal = sum(1 for s in pool if s == score[j])
                rs[i, j] = 1.0 + 98.0 * (less + (equal + 1) / 2.0) / len(pool)
    for i in range(n):
        for j in range(m):
            if not el[i, j]:
                continue
            c = C[i, j]
            m50, m150, m200 = mean(C[:, j], i, 50), mean(C[:, j], i, 150), mean(C[:, j], i, 200)
            prev = mean(C[:, j], i - cfg["ma_trend_days"], 200) if i - cfg["ma_trend_days"] >= 0 else None
            hi = H[i - 251 : i + 1, j].max() if i >= 251 else None
            lo = L[i - 251 : i + 1, j].min() if i >= 251 else None
            if None in (m50, m150, m200, prev, hi, lo):
                continue
            tt[i, j] = (
                c > m150 and c > m200 and m150 > m200 and m200 > prev and m50 > m150 and m50 > m200
                and c > m50 and c >= lo * 1.30 and c >= hi * 0.75 and rs[i, j] >= cfg["rs_min"]
            )
    return tt, el, rs


class MatchesLiteralReference(unittest.TestCase):
    def test_random_universe_matches_loop_implementation(self):
        close, high, low, vol = synthetic_universe()
        core = B.compute_core(close, high, low, vol, CFG)
        tt, el, rs = ref_tt(close, high, low, vol, CFG)
        np.testing.assert_array_equal(core["eligible"].to_numpy(), el)
        np.testing.assert_allclose(core["rs"].to_numpy(), rs, equal_nan=True, atol=1e-9)
        np.testing.assert_array_equal(core["tt"].to_numpy(), tt)
        # 空振りでないこと：該当する日・しない日の両方がある
        self.assertGreater(tt.sum(), 50)
        self.assertGreater((el & ~tt).sum(), 50)

    def test_other_settings_also_match(self):
        cfg = B.merge_cfg({"min_price": 20, "min_dollar_volume": 20_000_000, "rs_min": 80, "ma_trend_days": 10})
        close, high, low, vol = synthetic_universe(seed=11)
        core = B.compute_core(close, high, low, vol, cfg)
        tt, el, rs = ref_tt(close, high, low, vol, cfg)
        np.testing.assert_array_equal(core["tt"].to_numpy(), tt)
        np.testing.assert_array_equal(core["eligible"].to_numpy(), el)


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
        self.assertFalse(core["tt"][["T00", "T01"]].to_numpy().any())

    def test_clean_uptrend_passes_and_downtrend_fails(self):
        n = 420
        dates = pd.Index(pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d"))
        up = 20 * np.cumprod(np.full(n, 1.004))
        down = 80 * np.cumprod(np.full(n, 0.998))
        flat = np.full(n, 40.0)
        close = pd.DataFrame({"UP": up, "DN": down, "FL": flat}, index=dates)
        for extra in range(25):  # 母集団を厚くして順位を意味のあるものにする
            close[f"X{extra}"] = 30 * np.cumprod(np.full(n, 1.0 + 0.0001 * extra))
        high, low = close * 1.005, close * 0.995
        vol = pd.DataFrame(1_000_000.0, index=dates, columns=close.columns)
        core = B.compute_core(close, high, low, vol, CFG)
        self.assertTrue(core["tt"]["UP"].iloc[-1])
        self.assertFalse(core["tt"]["DN"].iloc[-1])
        self.assertFalse(core["tt"]["FL"].iloc[-1])

    def test_each_condition_can_block(self):
        """8条件のうち1つだけ崩れたときに外れること（52週高値から25%超の下落）"""
        n = 420
        dates = pd.Index(pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d"))
        base = 20 * np.cumprod(np.full(n, 1.004))
        drop = base.copy()
        drop[-3:] = drop[-4] * 0.60  # 直近で急落（高値の75%を割る）
        close = pd.DataFrame({"OK": base, "DROP": drop}, index=dates)
        for extra in range(25):
            close[f"X{extra}"] = 30 * np.cumprod(np.full(n, 1.0 + 0.0001 * extra))
        high, low = close * 1.002, close * 0.998
        vol = pd.DataFrame(1_000_000.0, index=dates, columns=close.columns)
        core = B.compute_core(close, high, low, vol, CFG)
        self.assertTrue(core["tt"]["OK"].iloc[-1])
        self.assertFalse(core["conds"]["c7"]["DROP"].iloc[-1])
        self.assertFalse(core["tt"]["DROP"].iloc[-1])

    def test_count_series(self):
        close, high, low, vol = synthetic_universe()
        core = B.compute_core(close, high, low, vol, CFG)
        cs = B.count_series(core)
        self.assertEqual(int(cs["count"].iloc[-1]), int(core["tt"].iloc[-1].sum()))
        self.assertEqual(int(cs["eligible"].iloc[-1]), int(core["eligible"].iloc[-1].sum()))
        self.assertAlmostEqual(cs["pct"].iloc[-1], cs["count"].iloc[-1] / cs["eligible"].iloc[-1] * 100.0)
        self.assertTrue(np.isnan(cs["pct"].iloc[10]))  # 履歴が足りない序盤は空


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


class Divergence(unittest.TestCase):
    def series(self, idx_vals, pct_vals):
        d = pd.Index(pd.bdate_range("2025-01-01", periods=len(idx_vals)).strftime("%Y-%m-%d"))
        return pd.Series(idx_vals, index=d, dtype=float), pd.Series(pct_vals, index=d, dtype=float)

    def test_flags_when_index_near_high_but_breadth_fell(self):
        idx, pct = self.series(np.linspace(100, 120, 100), [30.0] * 60 + [30 - 0.5 * i for i in range(40)])
        dv = B.divergence(idx, pct, CFG)
        self.assertEqual(int(dv["on"].iloc[-1]), 1)  # 指数は高値、該当率はピークの約3分の2
        self.assertEqual(int(dv["on"].iloc[59]), 0)

    def test_not_flagged_when_both_move_together(self):
        idx, pct = self.series(np.linspace(100, 120, 100), np.linspace(20, 30, 100))
        self.assertEqual(int(B.divergence(idx, pct, CFG)["on"].iloc[-1]), 0)

    def test_not_flagged_when_index_also_fell(self):
        idx, pct = self.series(list(np.linspace(100, 130, 60)) + list(np.linspace(130, 105, 40)), [30.0] * 60 + [30 - 0.5 * i for i in range(40)])
        dv = B.divergence(idx, pct, CFG)
        self.assertEqual(int(dv["near"].iloc[-1]), 0)
        self.assertEqual(int(dv["on"].iloc[-1]), 0)

    def test_threshold_edge(self):
        peak = 40.0
        idx, pct = self.series([100.0] * 80, [peak] * 60 + [peak * 0.76] * 20)  # 24%減 → まだ警戒でない
        self.assertEqual(int(B.divergence(idx, pct, CFG)["on"].iloc[-1]), 0)
        idx, pct = self.series([100.0] * 80, [peak] * 60 + [peak * 0.74] * 20)  # 26%減 → 警戒
        self.assertEqual(int(B.divergence(idx, pct, CFG)["on"].iloc[-1]), 1)

    def test_reason_text(self):
        idx, pct = self.series([100.0] * 80, [40.0] * 60 + [28.0] * 20)
        dv = B.divergence(idx, pct, CFG)
        text = B.divergence_reason(100.0, dv.iloc[-1], 28.0)
        self.assertIn("高値圏", text)
        self.assertIn("70%", text)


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
    tt = pd.DataFrame(False, index=dates, columns=cols)
    tt.loc[:, ["A0", "A1", "C0"]] = True
    close = pd.DataFrame(100.0, index=dates, columns=cols)
    hi52 = pd.DataFrame(100.0, index=dates, columns=cols)
    hi52.loc[:, ["A0", "A1", "A2"]] = 100.0
    close.loc[dates[-1], ["B0", "B1", "B2", "B3"]] = 80.0  # Bは高値から20%下（高値圏ではない）
    return {"rs": rs, "eligible": elig, "tt": tt, "close": close, "hi52": hi52}


class Industries(unittest.TestCase):
    def setUp(self):
        self.core = fake_core()
        cols = self.core["rs"].columns
        self.ind = pd.Series({c: {"A": "Alpha", "B": "Beta", "C": "Gamma"}[c[0]] for c in cols})
        self.sec = pd.Series({c: "Sector " + c[0] for c in cols})
        self.out = B.industry_table(self.core, self.ind, self.sec, CFG, 60)
        self.rows = {r["name"]: r for r in self.out["rows"]}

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

    def test_tt_rate_and_new_high_rate(self):
        self.assertEqual(self.rows["Alpha"]["tt_rate"], 50.0)  # 4銘柄中2
        self.assertEqual(self.rows["Gamma"]["tt_rate"], 25.0)
        self.assertEqual(self.rows["Beta"]["tt_rate"], 0.0)
        self.assertEqual(self.rows["Alpha"]["nh_rate"], 100.0)
        self.assertEqual(self.rows["Beta"]["nh_rate"], 0.0)

    def test_top_members_and_history(self):
        top = self.rows["Alpha"]["top"]
        self.assertEqual(len(top), 4)
        self.assertEqual({t[0] for t in top}, {"A0", "A1", "A2", "A3"})
        self.assertTrue(all(t[1] == 90.0 for t in top))
        self.assertTrue(next(t for t in top if t[0] == "A0")[2])  # TT該当フラグ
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
    def test_end_to_end_payload_is_valid_json_and_consistent(self):
        close, high, low, vol = synthetic_universe(seed=5, n_days=520)
        frames = {"close": close, "high": high, "low": low, "volume": vol}
        index_close = pd.Series(np.linspace(4000, 5200, len(close)), index=close.index)
        syms = list(close.columns)
        info = pd.DataFrame(
            {
                "name": [f"Company {s} Inc. Common Stock" for s in syms],
                "sector": ["Tech" if i % 2 else "Health" for i in range(len(syms))],
                "industry": [f"Ind{i % 5}" for i in range(len(syms))],
            },
            index=syms,
        )
        payload = B.build_payload(frames, index_close, info, CFG, {"universe": len(syms), "fetched": len(syms)}, "2026-12-08T00:00:00+00:00")
        text = json.dumps(payload, allow_nan=False)  # NaNが混ざるとここで落ちる
        p = json.loads(text)
        s = p["series"]
        self.assertEqual(len(s["dates"]), 260)
        for key in ("count", "eligible", "pct", "index", "div"):
            self.assertEqual(len(s[key]), 260)
        self.assertEqual(p["summary"]["count"], s["count"][-1])
        self.assertEqual(p["summary"]["count"], len(p["stocks"]))
        rs_list = [x[3] for x in p["stocks"]]
        self.assertEqual(rs_list, sorted(rs_list, reverse=True))
        self.assertTrue(all(x[3] >= CFG["rs_min"] for x in p["stocks"]))
        self.assertTrue(all(x[8] >= 1 for x in p["stocks"]))  # 継続日数は最低1
        self.assertTrue(p["stocks"][0][1].startswith("Company "))
        self.assertNotIn("Common Stock", p["stocks"][0][1])
        self.assertEqual(p["asof"], s["dates"][-1])
        self.assertIn("reason", p["summary"]["divergence"])
        self.assertGreater(len(p["industries"]["rows"]), 0)

    def test_zero_price_and_infinite_values_do_not_break_the_payload(self):
        close, high, low, vol = synthetic_universe(seed=6, n_days=520)
        close.loc[close.index[-30:], "T05"] = 0.0  # データ異常：株価0
        frames = {"close": close, "high": high, "low": low, "volume": vol}
        index_close = pd.Series(np.linspace(4000, 5200, len(close)), index=close.index)
        syms = list(close.columns)
        info = pd.DataFrame({"name": syms, "sector": ["S"] * len(syms), "industry": [f"Ind{i % 5}" for i in range(len(syms))]}, index=syms)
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


if __name__ == "__main__":
    unittest.main()
