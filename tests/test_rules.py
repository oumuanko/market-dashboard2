"""判定ロジックの単体テスト。実行: python -m unittest discover tests

moomoo式を一行ずつそのまま書き写した「素朴な別実装」(ref_formula) と、本番の rules.compute を
乱数データで突き合わせる。あわせて、分配日・FTD・色の個別の振る舞いを手作りデータで確かめる。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from rules import FTD_HOLD, analyze, compute, merge_rules  # noqa: E402

R = merge_rules()


def make_df(closes, vols=None, spread=0.4):
    closes = np.asarray(closes, float)
    n = len(closes)
    vols = np.full(n, 100.0) if vols is None else np.asarray(vols, float)
    dates = pd.bdate_range("2023-01-02", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": closes * (1 + spread / 100),
            "low": closes * (1 - spread / 100),
            "close": closes,
            "volume": vols,
        }
    )


# --------------------------------------------------------------------------------------
# moomoo式の素朴な書き写し（ループだけで書く。numpy/pandasの高速化は使わない）
# --------------------------------------------------------------------------------------
def ref_formula(df, P):
    C, H, L, V = (df[k].tolist() for k in ("close", "high", "low", "volume"))
    n = len(C)

    is_dd = [0] * n
    for i in range(1, n):
        is_dd[i] = 1 if (C[i] < C[i - 1] * (1 - P["DD_DROP"]) and V[i] > V[i - 1]) else 0

    dd_count = [0] * n
    for i in range(n):
        s = 0
        for k in range(25):  # DA0..DA24
            if i - k < 0:
                continue
            if is_dd[i - k] == 1 and max(C[i - k : i + 1]) < C[i - k] * (1 + P["ROLL_OFF"]):
                s += 1
        dd_count[i] = s

    low_roll = [min(L[max(0, i - P["LOW_N"] + 1) : i + 1]) for i in range(n)]
    new_low = [1 if L[i] <= low_roll[i] else 0 for i in range(n)]
    dsl, last = [0] * n, None
    for i in range(n):
        if new_low[i]:
            last = i
        dsl[i] = i - last if last is not None else 10**9
    corr_ok = [1 if low_roll[i] <= max(H[max(0, i - 59) : i + 1]) * (1 - P["CORR_DEPTH"]) else 0 for i in range(n)]

    is_ftd = [0] * n
    for i in range(1, n):
        if (
            P["FTD_MIN"] <= dsl[i] <= P["FTD_MAX"]
            and C[i] >= C[i - 1] * (1 + P["FTD_GAIN"])
            and V[i] > V[i - 1]
            and corr_ok[i]
        ):
            is_ftd[i] = 1

    ftd_valid = [0] * n
    for i in range(n):
        s = 0
        for k in range(21):  # HA0..HA20
            if i - k < 0 or is_ftd[i - k] != 1:
                continue
            if k > 0:
                if not (min(C[i - k : i + 1]) >= low_roll[i - k]):
                    continue
                if not (sum(is_dd[i - k + 1 : i + 1]) < P["DD_FAIL"]):
                    continue
            s += 1
        ftd_valid[i] = s

    ema, a = [C[0]], 2.0 / (21 + 1)
    for i in range(1, n):
        ema.append(a * C[i] + (1 - a) * ema[-1])
    ma50 = [sum(C[i - 49 : i + 1]) / 50 if i >= 49 else None for i in range(n)]
    ma200 = [sum(C[i - 199 : i + 1]) / 200 if i >= 199 else None for i in range(n)]

    def lt(x, y):
        return x is not None and y is not None and x < y

    def gt(x, y):
        return x is not None and y is not None and x > y

    colors = []
    for i in range(n):
        hold = ftd_valid[i] > 0
        red = (not hold) and (lt(C[i], ma200[i]) or (lt(C[i], ma50[i]) and dd_count[i] >= P["DD_FAIL"]))
        blue = hold or (gt(C[i], ema[i]) and gt(C[i], ma50[i]) and dd_count[i] <= P["DD_WARN"] and not red)
        colors.append("b" if blue else ("r" if red else "y"))
    return {"is_dd": is_dd, "dd_count": dd_count, "is_ftd": is_ftd, "ftd_valid": ftd_valid, "color": colors}


def random_market(seed, n=650):
    """上昇→急落→反発→再下落を含む乱数列。分配日・FTD・3色がひと通り出るようにしてある。"""
    rng = np.random.default_rng(seed)
    drift = np.full(n, 0.0005)
    sigma = np.full(n, 0.008)
    for a, b, dr in ((250, 290, -0.006), (290, 330, 0.004), (450, 500, -0.005), (500, 540, 0.003)):
        drift[a:b] = dr
        sigma[a:b] = 0.014
    ret = rng.normal(drift, sigma)
    close = 4000 * np.cumprod(1 + ret)
    spread = np.abs(rng.normal(0.005, 0.002, n)) + 0.001
    high = close * (1 + spread * rng.uniform(0.2, 1.0, n))
    low = close * (1 - spread * rng.uniform(0.2, 1.0, n))
    vol = rng.lognormal(18.0, 0.3, n) * (1 + 4 * np.abs(ret))
    dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": close, "high": high, "low": low, "close": close, "volume": vol})


class MatchesMoomooFormula(unittest.TestCase):
    def test_random_series_match_literal_transcription(self):
        seen = {"dd": 0, "ftd": 0, "valid": 0, "b": 0, "y": 0, "r": 0}
        for seed in range(1, 9):
            df = random_market(seed)
            ref = ref_formula(df, R)
            got = compute(df, R)
            with self.subTest(seed=seed):
                self.assertEqual(got["is_dd"].astype(int).tolist(), ref["is_dd"])
                self.assertEqual(got["dd_count"].tolist(), ref["dd_count"])
                self.assertEqual(got["is_ftd"].astype(int).tolist(), ref["is_ftd"])
                self.assertEqual(got["ftd_valid"].tolist(), ref["ftd_valid"])
                self.assertEqual(got["color"].tolist(), ref["color"])
            seen["dd"] += sum(ref["is_dd"])
            seen["ftd"] += sum(ref["is_ftd"])
            seen["valid"] += sum(1 for x in ref["ftd_valid"] if x > 0)
            for ch in "byr":
                seen[ch] += ref["color"].count(ch)
        # 比較が空振りになっていないこと（ひと通りの場面が出ている）
        for key, count in seen.items():
            self.assertGreater(count, 0, f"テストデータに {key} の場面が1つもない")

    def test_other_thresholds_also_match(self):
        P = merge_rules({"DD_DROP": 0.003, "DD_WARN": 2, "DD_FAIL": 5, "LOW_N": 10, "FTD_GAIN": 0.01, "FTD_MIN": 3, "FTD_MAX": 9})
        df = random_market(21)
        ref, got = ref_formula(df, P), compute(df, P)
        self.assertEqual(got["dd_count"].tolist(), ref["dd_count"])
        self.assertEqual(got["ftd_valid"].tolist(), ref["ftd_valid"])
        self.assertEqual(got["color"].tolist(), ref["color"])


# --------------------------------------------------------------------------------------
# 個別の振る舞い
# --------------------------------------------------------------------------------------
class DistributionDays(unittest.TestCase):
    def head(self):
        return list(np.linspace(100, 130, 260))

    def test_needs_decline_beyond_threshold_and_higher_volume(self):
        base = self.head()[-1]
        c1 = base * 0.997  # -0.3% 出来高増 → 分配日
        c2 = c1 * 0.997  # -0.3% 出来高減 → 分配日でない
        c3 = c2 * 0.999  # -0.1% 出来高増 → 分配日でない（-0.2%未満の下げ）
        df = make_df(self.head() + [c1, c2, c3], [100.0] * 260 + [150, 90, 200])
        got = compute(df, R)["is_dd"][-3:].tolist()
        self.assertEqual(got, [True, False, False])

    def test_expires_after_25_sessions(self):
        base = self.head()[-1]
        dd_close = base * 0.99
        tail = [dd_close * (1 + 0.0001 * i) for i in range(40)]
        df = make_df(self.head() + tail, [100.0] * 260 + [150] + [100] * 39)
        nd = compute(df, R)["dd_count"]
        j = 260
        self.assertEqual(nd[j], 1)
        self.assertEqual(nd[j + 24], 1)  # 24営業日後まで数える
        self.assertEqual(nd[j + 25], 0)  # 25営業日後に外れる

    def test_removed_when_close_rises_5pct(self):
        base = self.head()[-1]
        d = base * 0.99
        df = make_df(self.head() + [d, d * 1.02, d * 1.04, d * 1.0501], [100.0] * 260 + [150, 100, 100, 100])
        nd = compute(df, R)["dd_count"]
        self.assertEqual(nd[262], 1)  # +4%ではまだ数える
        self.assertEqual(nd[263], 0)  # +5%を超えたら外す


def correction_case(rally_pcts, rally_vols, drop_to=117.0, after=None, after_vols=None):
    """上昇260本 → 12本で下落 → 底 → 反発。底の足は index 271。"""
    head = list(np.linspace(100, 130, 260))
    down = list(np.linspace(130, drop_to, 13)[1:])
    closes = head + down
    vols = [100.0] * len(closes)
    price = closes[-1]
    for g, vv in zip(rally_pcts, rally_vols):
        price *= 1 + g
        closes.append(price)
        vols.append(vv)
    for g, vv in zip(after or [], after_vols or [100.0] * len(after or [])):
        price *= 1 + g
        closes.append(price)
        vols.append(vv)
    return make_df(closes, vols)


class FollowThroughDays(unittest.TestCase):
    B = 271  # 底の足

    def ftd_indices(self, df):
        return np.flatnonzero(compute(df, R)["is_ftd"]).tolist()

    def test_ftd_on_day4_with_gain_and_volume(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200])
        self.assertEqual(self.ftd_indices(df), [self.B + 4])

    def test_no_ftd_on_day3(self):
        df = correction_case([0.002, 0.002, 0.015], [100, 100, 200])
        self.assertEqual(self.ftd_indices(df), [])

    def test_no_ftd_without_volume_increase(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 90])
        self.assertEqual(self.ftd_indices(df), [])

    def test_no_ftd_if_gain_below_1_25pct(self):
        df = correction_case([0.002, 0.002, 0.002, 0.011], [100, 100, 100, 200])
        self.assertEqual(self.ftd_indices(df), [])

    def test_no_ftd_after_day12(self):
        df = correction_case([0.0005] * 12 + [0.02], [100] * 12 + [200])
        self.assertEqual(self.ftd_indices(df), [])  # 13日目は対象外
        df = correction_case([0.0005] * 11 + [0.02], [100] * 11 + [200])
        self.assertEqual(self.ftd_indices(df), [self.B + 12])  # 12日目はOK

    def test_no_ftd_without_5pct_correction(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200], drop_to=130 * 0.97)
        self.assertEqual(self.ftd_indices(df), [])

    def test_ftd_valid_for_20_sessions_then_expires(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200], after=[0.0005] * 25)
        out = compute(df, R)
        f = self.B + 4
        self.assertEqual(out["ftd_valid"][f], 1)
        self.assertEqual(out["ftd_valid"][f + FTD_HOLD], 1)  # 20営業日後も有効
        self.assertEqual(out["ftd_valid"][f + FTD_HOLD + 1], 0)  # 21営業日後に失効
        self.assertTrue(all(c == "b" for c in out["color"][f : f + FTD_HOLD + 1]))

    def test_ftd_fails_when_close_breaks_rally_low(self):
        # FTD後に、FTD当日時点の15日安値を終値で割る
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200], after=[0.0, -0.03, -0.03, 0.0, 0.0, 0.0])
        out = compute(df, R)
        f = self.B + 4
        self.assertEqual(out["ftd_valid"][f], 1)
        self.assertEqual(out["ftd_valid"][f + 3], 0)  # 終値が反発の起点を割った日から失効

    def test_ftd_fails_after_4_distribution_days(self):
        after = [-0.003, -0.003, -0.003, -0.003, 0.0, 0.0]
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200], after=after, after_vols=[250, 260, 270, 280, 100, 100])  # FTD当日(200)より多い出来高が前提
        out = compute(df, R)
        f = self.B + 4
        self.assertEqual(out["ftd_valid"][f + 3], 1)  # 分配日3本まではまだ有効
        self.assertEqual(out["ftd_valid"][f + 4], 0)  # 4本目で失敗


class Colors(unittest.TestCase):
    def test_blue_in_clean_uptrend(self):
        df = make_df(np.linspace(100, 160, 300))
        out = compute(df, R)
        self.assertEqual(out["color"][-1], "b")
        self.assertEqual(out["dd_count"][-1], 0)

    def test_yellow_when_below_50ma_but_above_200ma(self):
        up = list(np.linspace(100, 160, 300))
        pull = list(np.linspace(160, 160 * 0.95, 15)[1:])  # 5%弱の押し（50日線の下、200日線の上）
        out = compute(make_df(up + pull), R)
        self.assertEqual(out["color"][-1], "y")
        self.assertGreater(out["ma200"][-1], 0)
        self.assertLess(out["ma50"][-1] > 0 and (up + pull)[-1] / out["ma50"][-1], 1.0)

    def test_red_below_200ma_without_ftd(self):
        up = list(np.linspace(100, 160, 300))
        down = list(np.linspace(160, 112, 80)[1:])
        out = compute(make_df(up + down), R)
        self.assertEqual(out["color"][-1], "r")
        self.assertEqual(out["ftd_valid"][-1], 0)

    def test_red_below_50ma_with_4_distribution_days(self):
        up = list(np.linspace(100, 160, 300))
        closes, vols = up[:], [100.0] * 300
        price = closes[-1]
        for k in range(4):  # 分配日を4本つくる（各-0.5%、間は横ばい）
            price *= 0.995
            closes.append(price)
            vols.append(150 + 10 * k)
            closes.append(price)
            vols.append(100)
        for _ in range(10):
            price *= 0.996
            closes.append(price)
            vols.append(100)
        out = compute(make_df(closes, vols), R)
        self.assertGreaterEqual(out["dd_count"][-1], 4)
        self.assertLess(closes[-1], out["ma50"][-1])
        self.assertGreater(closes[-1], out["ma200"][-1])  # 200日線の上でも赤になる
        self.assertEqual(out["color"][-1], "r")

    def test_blue_wins_while_ftd_holds_even_below_200ma(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200])
        out = compute(df, R)
        f = 271 + 4
        self.assertEqual(out["color"][f], "b")


class Analyze(unittest.TestCase):
    def test_summary_matches_compute_and_is_consistent(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200], after=[0.0005] * 6)
        res = analyze(df, R)
        s = res["summary"]
        out = compute(df, R)
        self.assertEqual(s["color"], {"b": "blue", "y": "yellow", "r": "red"}[out["color"][-1]])
        self.assertTrue(s["hold_on"])
        self.assertEqual(s["ftd_valid"], 1)
        self.assertEqual(s["hold_left"], FTD_HOLD - 6)
        self.assertTrue(s["last_ftd"]["valid"])
        self.assertEqual(s["last_ftd"]["sessions_ago"], 6)
        self.assertIn("FTD有効", s["reason"])
        self.assertEqual(len(res["rows"]), 260)
        self.assertEqual(res["rows"][-1]["col"], out["color"][-1])

    def test_old_ftd_is_not_shown_as_valid(self):
        df = correction_case([0.002, 0.002, 0.002, 0.015], [100, 100, 100, 200], after=[0.0005] * 60)
        s = analyze(df, R)["summary"]
        self.assertFalse(s["last_ftd"]["valid"])
        self.assertFalse(s["hold_on"])
        self.assertEqual(s["ftd_valid"], 0)

    def test_every_color_has_a_reason(self):
        for seed in (1, 2, 3):
            res = analyze(random_market(seed), R)
            for e in res["events"]:
                self.assertTrue(e["detail"])
            self.assertTrue(res["summary"]["reason"])


class Config(unittest.TestCase):
    def test_repo_config_is_accepted(self):
        cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(merge_rules(cfg["rules"]), R)

    def test_old_style_config_is_rejected_with_a_clear_message(self):
        with self.assertRaises(ValueError) as cm:
            merge_rules({"dd": {"min_decline_pct": 0.2}})
        self.assertIn("config.json", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
