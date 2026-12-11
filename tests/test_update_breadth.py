"""取得処理のテスト（ネットワークなし。偽の取得元を差し込む）。"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import universe as U  # noqa: E402
import update_breadth as UB  # noqa: E402

NASDAQ = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N
QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N
ZTST|Test Co - Common Stock|Q|Y|N|100|N|N
ABCDW|Abc Corp - Warrant|S|N|N|100|N|N
BADC|Bad Co - Common Stock|S|N|D|100|N|N
UAL|United Airlines Holdings, Inc. - Common Stock|Q|N|N|100|N|N
TSM|Taiwan Semiconductor Manufacturing Company Ltd. American Depositary Shares|Q|N|N|100|N|N
PREF|Foo Corp - 6% Cumulative Preferred Stock|Q|N|N|100|N|N
File Creation Time: 1206202621:00|||||||
"""
OTHER = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
JPM|JPMorgan Chase & Co. Common Stock|N|JPM|N|100|N|JPM
BRK.B|Berkshire Hathaway Inc. Class B Common Stock|N|BRK.B|N|100|N|BRK$B
SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY
GHF|Some Income Fund|N|GHF|N|100|N|GHF
FOO$A|Foo Corp Depositary Shares|N|FOO$A|N|100|N|FOO$A
File Creation Time: 1206202621:00|||||||
"""


class Universe(unittest.TestCase):
    def setUp(self):
        self.old = U.MIN_DIRECTORY
        U.MIN_DIRECTORY = 3

    def tearDown(self):
        U.MIN_DIRECTORY = self.old

    def test_norm_symbol(self):
        self.assertEqual(U.norm_symbol("BRK.B"), "BRK-B")
        self.assertEqual(U.norm_symbol("brk/b"), "BRK-B")
        self.assertIsNone(U.norm_symbol("ABC$D"))
        self.assertIsNone(U.norm_symbol(""))

    def test_directory_filters(self):
        get = lambda url: NASDAQ if "nasdaqlisted" in url else OTHER  # noqa: E731
        d = U.load_directory(get)
        self.assertEqual(sorted(d), ["AAPL", "BRK-B", "JPM", "TSM", "UAL"])
        # ETF・テスト銘柄・ワラント・財務不良・優先株・ファンド・$付きは除く。ADRと "United" で始まる会社は残す

    def test_directory_failure_is_clear(self):
        def boom(url):
            raise OSError("blocked")

        with self.assertRaises(RuntimeError) as cm:
            U.load_directory(boom)
        self.assertIn("銘柄一覧", str(cm.exception))

    def test_directory_too_small_is_error(self):
        U.MIN_DIRECTORY = 100
        with self.assertRaises(RuntimeError):
            U.load_directory(lambda url: NASDAQ if "nasdaqlisted" in url else OTHER)

    def test_screener_prefers_bigger_result_and_survives_failure(self):
        small = json.dumps({"data": {"rows": [{"symbol": "AAPL", "name": "Apple", "sector": "Technology", "industry": "Computer Manufacturing"}]}})
        big = json.dumps({"data": {"rows": [
            {"symbol": "AAPL", "name": "Apple", "sector": "Technology", "industry": "Computer Manufacturing"},
            {"symbol": "BRK/B", "name": "Berkshire", "sector": "Finance", "industry": "Property-Casualty Insurers"},
        ]}})
        old = U.MIN_SCREENER
        U.MIN_SCREENER = 1000
        try:
            res = U.load_screener(lambda url: big if "limit=10000" in url else small)
            self.assertEqual(sorted(res), ["AAPL", "BRK-B"])
            self.assertEqual(res["BRK-B"]["industry"], "Property-Casualty Insurers")

            def boom(url):
                raise OSError("blocked")

            self.assertEqual(U.load_screener(boom), {})
            self.assertEqual(U.load_screener(lambda url: "not json"), {})
        finally:
            U.MIN_SCREENER = old

    def test_build_info_joins_and_tolerates_missing_industry(self):
        info = U.build_info({"AAPL": "Apple Inc. - Common Stock", "ZZZ": "Zed"}, {"AAPL": {"name": "x", "sector": "Technology", "industry": "Computer Manufacturing"}})
        self.assertEqual(info.loc["AAPL", "industry"], "コンピューター製造")  # 日本語に直る
        self.assertEqual(info.loc["AAPL", "industry_en"], "Computer Manufacturing")  # 原語も残る
        self.assertEqual(info.loc["AAPL", "sector"], "テクノロジー")
        self.assertEqual(info.loc["ZZZ", "industry"], "")
        self.assertEqual(info.loc["AAPL", "name"], "Apple Inc. - Common Stock")

    def test_unknown_industry_stays_english_and_is_reported(self):
        scr = {
            "A": {"name": "", "sector": "Technology", "industry": "Quantum Basket Weaving"},
            "B": {"name": "", "sector": "Technology", "industry": "Quantum Basket Weaving"},
            "C": {"name": "", "sector": "Mystery Sector", "industry": "Another New One"},
            "D": {"name": "", "sector": "Finance", "industry": "Major Banks"},
            "E": {"name": "", "sector": "n/a", "industry": "n/a"},
        }
        info = U.build_info({k: k for k in scr}, scr)
        self.assertEqual(info.loc["A", "industry"], "Quantum Basket Weaving")  # 英語のまま表示
        self.assertEqual(info.loc["C", "sector"], "Mystery Sector")
        self.assertEqual(info.loc["D", "industry"], "大手銀行")
        self.assertEqual(info.loc["E", "industry"], "")  # n/a は空
        self.assertEqual(U.untranslated(info), ["Quantum Basket Weaving", "Another New One"])  # 銘柄数の多い順

    def test_spacs_are_dropped_by_name_or_industry(self):
        directory = {
            "AAA": "Alpha Acquisition Corp. - Class A Ordinary Shares",
            "BBB": "Beta Holdings Inc. - Common Stock",
            "CCC": "Gamma Capital Corp - Common Stock",
            "DDD": "Delta Co - Common Stock",
        }
        screener = {"CCC": {"name": "", "sector": "Finance", "industry": "Blank Checks"}, "DDD": {"name": "", "sector": "Technology", "industry": "Semiconductors"}}
        self.assertEqual(sorted(U.drop_spacs(directory, screener)), ["BBB", "DDD"])
        self.assertFalse(U.is_spac("Acquisition Strategies Group Inc", ""))  # 名前に acquisition があるだけでは除かない


def walk(n, seed, start=40.0, drift=0.0005, vol=1_000_000.0):
    rng = np.random.default_rng(seed)
    c = start * np.cumprod(1 + rng.normal(drift, 0.015, n))
    return pd.DataFrame({"Close": c, "High": c * 1.01, "Low": c * 0.99, "Volume": np.full(n, vol)})


def multi(frames: dict[str, pd.DataFrame], dates) -> pd.DataFrame:
    parts = {}
    for s, df in frames.items():
        d = df.copy()
        d.index = dates[-len(d):]
        parts[s] = d
    out = pd.concat(parts, axis=1)
    return out.reindex(dates)


class SplitDownload(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2024-01-02", periods=300)

    def test_keeps_only_usable_tickers(self):
        data = multi({"GOOD": walk(300, 1), "SHORT": walk(100, 2), "EMPTY": walk(300, 3)}, self.dates)
        data[("EMPTY", "Close")] = np.nan
        out = UB.split_download(data, ["GOOD", "SHORT", "EMPTY", "MISSING"])
        self.assertEqual(list(out), ["GOOD"])
        self.assertEqual(list(out["GOOD"].columns), UB.FIELDS)

    def test_swapped_levels_and_single_ticker(self):
        data = multi({"A": walk(300, 1), "B": walk(300, 2)}, self.dates).swaplevel(axis=1)
        self.assertEqual(sorted(UB.split_download(data, ["A", "B"])), ["A", "B"])
        flat = walk(300, 4)
        flat.index = self.dates
        self.assertEqual(list(UB.split_download(flat, ["ONE"])), ["ONE"])
        self.assertEqual(UB.split_download(pd.DataFrame(), ["A"]), {})
        self.assertEqual(UB.split_download(None, ["A"]), {})


class FetchPrices(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2024-01-02", periods=300)
        self.quiet = lambda msg: None

    def downloader_for(self, calls, fail_first=False, always_fail_for=()):
        def dl(chunk, years):
            calls.append(list(chunk))
            if fail_first and len(calls) == 1:
                raise ConnectionError("temporary")
            if any(s in always_fail_for for s in chunk):
                raise ConnectionError("down")
            return multi({s: walk(300, hash(s) % 1000) for s in chunk}, self.dates)

        return dl

    def test_retries_once_then_succeeds(self):
        calls = []
        got, st = UB.fetch_prices(["A", "B", "C", "D"], 3, 2, time.time() + 60, self.downloader_for(calls, fail_first=True), sleep=0, log=self.quiet)
        self.assertEqual(sorted(got), ["A", "B", "C", "D"])
        self.assertEqual(st["failed_chunks"], 0)
        self.assertEqual(len(calls), 3)  # 1回失敗＋再試行成功＋次のまとまり

    def test_chunk_failing_twice_is_counted_and_others_survive(self):
        calls = []
        got, st = UB.fetch_prices(["A", "B", "C", "D"], 3, 2, time.time() + 60, self.downloader_for(calls, always_fail_for=("A",)), sleep=0, log=self.quiet)
        order = ["A", "B", "C", "D"]
        random.Random(20260101).shuffle(order)  # 本番と同じ並べ替え
        chunks = [order[i : i + 2] for i in range(0, 4, 2)]
        bad = next(c for c in chunks if "A" in c)
        self.assertEqual(st["failed_chunks"], 1)
        self.assertEqual(sorted(got), sorted(s for s in order if s not in bad))

    def test_deadline_stops_early_but_keeps_what_was_fetched(self):
        calls = []
        got, st = UB.fetch_prices(["A", "B", "C", "D"], 3, 2, time.time() - 1, self.downloader_for(calls), sleep=0, log=self.quiet)
        self.assertTrue(st["timed_out"])
        self.assertEqual(got, {})
        self.assertEqual(calls, [])


def make_world(n_syms=60, n_days=530):
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    syms = [f"S{i:03d}" for i in range(n_syms)]
    nas = "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n" + "\n".join(
        f"{s}|{s} Corp - Common Stock|Q|N|N|100|N|N" for s in syms) + "\nFile Creation Time: 1206202621:00|||||||\n"
    oth = "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\nFile Creation Time: 1206202621:00|||||||\n"
    inds = ["Semiconductors", "Major Banks", "Biotechnology: Pharmaceutical Preparations", "Totally New Industry"]
    rows = [{"symbol": s, "name": f"{s} Corp", "sector": "Technology" if i % 2 else "Health Care", "industry": inds[i % 4]} for i, s in enumerate(syms)]
    # SPAC（名前で除かれるもの・業種「Blank Checks」で除かれるもの）。株価は取りに行かない
    nas = nas.replace("File Creation Time", "ZSPA|Zed Acquisition Corp. - Class A Ordinary Shares|Q|N|N|100|N|N\nZSPB|Zed Capital Holdings - Common Stock|Q|N|N|100|N|N\nFile Creation Time", 1)
    rows.append({"symbol": "ZSPB", "name": "Zed Capital", "sector": "Finance", "industry": "Blank Checks"})
    scr = json.dumps({"data": {"rows": rows}})

    def get(url):
        if "nasdaqlisted" in url:
            return nas
        if "otherlisted" in url:
            return oth
        return scr

    def downloader(chunk, years):
        return multi({s: walk(n_days, int(s[1:]) + 10, start=30 + int(s[1:]), drift=0.0008) for s in chunk}, dates)

    idx = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": np.linspace(4000, 5000, n_days)})
    return get, downloader, (lambda symbol, years: idx), syms


class RunEndToEnd(unittest.TestCase):
    def setUp(self):
        self.old = (U.MIN_DIRECTORY, U.MIN_SCREENER)
        U.MIN_DIRECTORY, U.MIN_SCREENER = 10, 10
        self.cfg = {"breadth": {"min_industry_members": 3, "chunk_size": 25}}
        self.now = datetime(2026, 12, 8, 22, 30, tzinfo=timezone.utc)

    def tearDown(self):
        U.MIN_DIRECTORY, U.MIN_SCREENER = self.old

    def test_full_run_produces_valid_payload(self):
        get, dl, idx, syms = make_world()
        payload = UB.run(self.cfg, self.now, downloader=dl, get=get, index_fetcher=idx, sleep=0, log=lambda m: None)
        text = json.dumps(payload, allow_nan=False)
        p = json.loads(text)
        self.assertEqual(p["meta"]["universe"], len(syms))
        self.assertEqual(p["meta"]["fetched"], len(syms))
        self.assertEqual(p["meta"]["industry_known"], len(syms))
        self.assertFalse(p["meta"]["timed_out"])
        self.assertEqual(len(p["series"]["dates"]), 260)
        self.assertEqual(p["summary"]["eligible"], len(syms))
        self.assertGreater(len(p["industries"]["rows"]), 0)
        self.assertEqual(p["summary"]["nh"], len(p["highs"]))
        self.assertEqual(p["meta"]["untranslated"], ["Totally New Industry"])  # 日本語にできなかった業種名は残る
        names = {r["name"] for r in p["industries"]["rows"]}
        self.assertTrue({"半導体", "大手銀行", "バイオ・医薬品", "Totally New Industry"} <= names)
        self.assertNotIn("ZSPA", [x[0] for x in p["highs"] + p["lows"]])
        self.assertEqual(p["industries"]["rows"][0]["sector"] in ("テクノロジー", "ヘルスケア"), True)

    def blank_last_close(self, dl, keep):
        """最終日の終値を、keep(番号) が False の銘柄だけ空にする（取得元がまだ入れ終えていない状態）。"""
        def wrapped(chunk, years):
            data = dl(chunk, years)
            for s in chunk:
                if not keep(int(s[1:])):
                    data.loc[data.index[-1], (s, "Close")] = np.nan
            return data
        return wrapped

    def test_half_filled_last_day_is_not_used_and_is_reported(self):
        get, dl, idx, syms = make_world()
        slow = self.blank_last_close(dl, lambda i: i % 10 >= 7)  # 7割の銘柄で最終日の値がまだない
        logs = []
        payload = UB.run(self.cfg, self.now, downloader=slow, get=get, index_fetcher=idx, sleep=0, log=logs.append)
        full = UB.run(self.cfg, self.now, downloader=dl, get=get, index_fetcher=idx, sleep=0, log=lambda m: None)
        hb = payload["meta"]["held_back"]
        self.assertEqual(hb["date"], full["asof"])
        self.assertEqual(payload["asof"], full["series"]["dates"][-2])  # 前日までで集計する
        self.assertLess(hb["ratio"], 0.5)
        self.assertIsNone(full["meta"]["held_back"])
        self.assertTrue(any("反映待ち" in m for m in logs))
        json.dumps(payload, allow_nan=False)  # 空の値が残っていない

    def test_one_missing_stock_does_not_hold_the_day_back(self):
        get, dl, idx, syms = make_world()
        one = self.blank_last_close(dl, lambda i: i != 5)
        payload = UB.run(self.cfg, self.now, downloader=one, get=get, index_fetcher=idx, sleep=0, log=lambda m: None)
        self.assertIsNone(payload["meta"]["held_back"])

    def test_too_few_prices_is_error_not_silent_garbage(self):
        get, dl, idx, syms = make_world()
        with self.assertRaises(RuntimeError) as cm:
            UB.run(self.cfg, self.now, downloader=lambda c, y: pd.DataFrame(), get=get, index_fetcher=idx, sleep=0, log=lambda m: None)
        self.assertIn("少なすぎる", str(cm.exception))

    def test_main_writes_error_json_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "breadth.json"
            cfg = Path(d) / "config.json"
            cfg.write_text("{}", encoding="utf-8")
            with mock.patch.object(UB, "run", side_effect=RuntimeError("取得元が止まっている")), mock.patch.object(sys, "argv", ["x", "--config", str(cfg), "--out", str(out)]):
                self.assertEqual(UB.main(), 0)
            body = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("取得元が止まっている", body["error"])
            self.assertNotIn("series", body)


if __name__ == "__main__":
    unittest.main()
