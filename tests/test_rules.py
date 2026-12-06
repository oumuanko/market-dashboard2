"""判定ロジックの単体テスト。実行: python -m unittest discover tests"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rules import analyze, merge_rules  # noqa: E402

RULES = merge_rules()


def make_df(closes, vols=None, spread=0.4, highs=None, lows=None):
    closes = np.asarray(closes, float)
    n = len(closes)
    vols = np.full(n, 100.0) if vols is None else np.asarray(vols, float)
    highs = closes * (1 + spread / 100) if highs is None else np.asarray(highs, float)
    lows = closes * (1 - spread / 100) if lows is None else np.asarray(lows, float)
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(
        {"date": dates, "open": closes, "high": highs, "low": lows, "close": closes, "volume": vols}
    )


def flat_then(tail_closes, tail_vols=None, head=80):
    """先頭に緩やかな上昇（60本以上必要）を置き、その後にテスト対象の値動きをつなぐ。"""
    head_c = list(np.linspace(100, 110, head))
    closes = head_c + list(tail_closes)
    vols = [100.0] * head + (list(tail_vols) if tail_vols is not None else [100.0] * len(tail_closes))
    return make_df(closes, vols)


def rows_by_date(res):
    return {r["d"]: r for r in res["rows"]}


class DistributionDayTests(unittest.TestCase):
    def test_dd_needs_decline_and_higher_volume(self):
        base = 110.0
        # -0.3%で出来高増 → DD / -0.3%で出来高減 → DDでない / -0.1%で出来高増 → DDでない
        df = flat_then([base * 0.997, base * 0.997 * 0.997, base * 0.997 * 0.997 * 0.999],
                       [150, 90, 200])
        res = analyze(df, RULES)
        r = res["rows"]
        self.assertEqual([x["dd"] for x in r[-3:]], [1, 0, 0])

    def test_dd_expires_after_25_sessions(self):
        base = 110.0
        dd_close = base * 0.99
        tail = [dd_close] + [dd_close * (1 + 0.0001 * i) for i in range(1, 40)]
        vols = [150] + [100] * 39
        df = flat_then(tail, vols)
        full = analyze(df, RULES, display_sessions=500)["rows"]
        j = 80  # DD当日
        self.assertEqual(full[j]["dd"], 1)
        self.assertEqual(full[j + 24]["nd"], 1)  # 24営業日後もまだ有効
        self.assertEqual(full[j + 25]["nd"], 0)  # 25営業日後に失効

    def test_dd_removed_by_5pct_rally(self):
        base = 110.0
        dd_close = base * 0.99
        tail = [dd_close, dd_close * 1.02, dd_close * 1.04, dd_close * 1.0501]
        df = flat_then(tail, [150, 100, 100, 100])
        rows = analyze(df, RULES, display_sessions=500)["rows"]
        self.assertEqual(rows[80]["nd"], 1)
        self.assertEqual(rows[82]["nd"], 1)  # +4%ではまだ有効
        self.assertEqual(rows[83]["nd"], 0)  # +5%超で除外


class StallDayTests(unittest.TestCase):
    def test_stall_needs_small_gain_higher_volume_lower_half_close(self):
        base = 110.0
        c1 = base * 1.002
        # 日足の下半分で引ける: high=c1*1.01, low=c1*0.999 → 終値は下の方
        closes = [c1]
        highs = [c1 * 1.01]
        lows = [c1 * 0.999]
        base_df = flat_then([])
        df = pd.concat(
            [
                base_df,
                make_df(closes, [200], highs=highs, lows=lows).assign(
                    date=(pd.bdate_range("2024-01-02", periods=len(base_df) + 1)[-1]).strftime("%Y-%m-%d")
                ),
            ],
            ignore_index=True,
        )
        res = analyze(df, RULES)
        self.assertEqual(res["rows"][-1]["st"], 1)
        self.assertEqual(res["rows"][-1]["dd"], 0)


class FollowThroughTests(unittest.TestCase):
    def correction_series(self):
        # 高値120 → 108（-10%）まで下落して底。その後に反発試行。
        up = list(np.linspace(110, 120, 20))
        down = list(np.linspace(120, 108, 12)[1:])
        return up + down

    def build(self, rally_closes, rally_vols):
        up_down = self.correction_series()
        closes = up_down + rally_closes
        vols = [100.0] * len(up_down) + list(rally_vols)
        return flat_then(closes, vols)

    def test_ftd_on_day4_with_gain_and_volume(self):
        low = 108.0
        r = [low * 1.005, low * 1.005 * 1.003, low * 1.005 * 1.003 * 0.998]
        r.append(r[-1] * 1.015)  # 4日目 +1.5%
        df = self.build(r, [100, 100, 100, 200])
        res = analyze(df, RULES, display_sessions=500)
        flags = [x["ft"] for x in res["rows"]]
        self.assertEqual(sum(flags), 1)
        self.assertEqual(res["rows"][-1]["ft"], 1)
        self.assertEqual(res["summary"]["phase"], "uptrend")
        self.assertTrue(res["summary"]["last_ftd"]["valid"])

    def test_no_ftd_before_day4(self):
        low = 108.0
        r = [low * 1.005, low * 1.005 * 1.02, low * 1.005 * 1.02 * 1.015]  # 3日目に+1.5%
        df = self.build(r, [100, 150, 200])
        res = analyze(df, RULES, display_sessions=500)
        self.assertEqual(sum(x["ft"] for x in res["rows"]), 0)
        self.assertEqual(res["summary"]["phase"], "correction")
        self.assertEqual(res["summary"]["color"], "red")

    def test_no_ftd_without_volume_increase(self):
        low = 108.0
        r = [low * 1.005, low * 1.006, low * 1.007, low * 1.007 * 1.015]
        df = self.build(r, [100, 100, 100, 90])
        res = analyze(df, RULES, display_sessions=500)
        self.assertEqual(sum(x["ft"] for x in res["rows"]), 0)

    def test_undercutting_low_restarts_attempt(self):
        low = 108.0
        r = [low * 1.005, low * 1.01]  # 1,2日目
        r.append(low * 0.99)  # 安値割れ → 試行やり直し
        r += [low * 0.99 * 1.004, low * 0.99 * 1.006, low * 0.99 * 1.007]  # 新1,2,3日目
        r.append(r[-1] * 1.02)  # 新4日目に+2%
        df = self.build(r, [100] * 6 + [250])
        res = analyze(df, RULES, display_sessions=500)
        # 安値割れ後の新試行は「やり直し」イベントに記録される
        kinds = [e["type"] for e in res["events"]]
        self.assertIn("attempt_failed", kinds)
        # 末尾はちょうど新試行の4日目で、FTDが付く
        self.assertEqual(res["rows"][-1]["ft"], 1)


class SignalTests(unittest.TestCase):
    def test_blue_in_clean_uptrend(self):
        closes = list(np.linspace(100, 140, 120))
        res = analyze(make_df(closes), RULES)
        self.assertEqual(res["summary"]["color"], "blue")
        self.assertEqual(res["summary"]["dd_count"], 0)

    def test_yellow_when_five_dds_pile_up(self):
        closes = list(np.linspace(100, 140, 100))
        vols = [100.0] * 100
        # 直近に下落＋出来高増の日を5回入れる（上昇の勢いを差し引いても約-0.5%の下げになる）
        for k in range(5):
            idx = 80 + k * 3
            closes[idx:] = [c * 0.992 for c in closes[idx:]]
            vols[idx] = 150
        res = analyze(make_df(closes, vols), RULES)
        self.assertEqual(res["summary"]["dd_count"], 5)
        self.assertEqual(res["summary"]["color"], "yellow")

    def test_correction_is_red_even_with_no_dds(self):
        closes = list(np.linspace(100, 140, 100)) + list(np.linspace(140, 120, 12))
        res = analyze(make_df(closes), RULES)
        self.assertEqual(res["summary"]["phase"], "correction")
        self.assertEqual(res["summary"]["color"], "red")


if __name__ == "__main__":
    unittest.main()
