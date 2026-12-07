"""取得テストの銘柄一覧の読み取り（ネットワークなし。サンプル文字列で確認）。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import probe_universe as pu  # noqa: E402

NASDAQ = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N
QQQ|Invesco QQQ Trust|G|N|N|100|Y|N
ZTST|Test Co - Common Stock|Q|Y|N|100|N|N
ABCDW|Abc Corp - Warrant|S|N|N|100|N|N
MSFT|Microsoft Corporation - Common Stock|Q|N|N|100|N|N
File Creation Time: 1206202621:00|||||||
"""
OTHER = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
JPM|JPMorgan Chase & Co. Common Stock|N|JPM|N|100|N|JPM
BRK.B|Berkshire Hathaway Inc. Class B|N|BRK.B|N|100|N|BRK$B
SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY
XOM|Exxon Mobil Corporation Common Stock|N|XOM|N|100|N|XOM
File Creation Time: 1206202621:00|||||||
"""


class Probe(unittest.TestCase):
    def test_parse_and_filter(self):
        orig = pu.http_get
        pu.http_get = lambda url, timeout=25: NASDAQ if "nasdaqlisted" in url else OTHER
        try:
            res, syms = pu.probe_symbol_directory()
        finally:
            pu.http_get = orig
        self.assertTrue(res["ok"])
        self.assertEqual(res["nasdaqlisted_rows"], 5)
        self.assertEqual(res["otherlisted_rows"], 4)
        self.assertEqual(syms, ["AAPL", "JPM", "MSFT", "XOM"])  # ETF・テスト銘柄・ワラント・ドット付きは除外

    def test_failure_is_reported_not_raised(self):
        orig = pu.http_get

        def boom(url, timeout=25):
            raise OSError("blocked")

        pu.http_get = boom
        try:
            res, syms = pu.probe_symbol_directory()
        finally:
            pu.http_get = orig
        self.assertFalse(res["ok"])
        self.assertEqual(syms, [])


if __name__ == "__main__":
    unittest.main()
