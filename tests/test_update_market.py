"""指数の更新処理（確定待ちの足の扱い）のテスト。ネットワークなし。"""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import update_market as M  # noqa: E402


def frame(last_date: str) -> pd.DataFrame:
    dates = ["2026-12-07", "2026-12-08", last_date] if last_date != "2026-12-08" else ["2026-12-04", "2026-12-07", "2026-12-08"]
    return pd.DataFrame({"date": dates, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0})


class UnfinishedBar(unittest.TestCase):
    def test_run_18_minutes_after_the_close_does_not_use_todays_bar(self):
        # 日本時間 12/10 6:18 ＝ 米国東部 12/9 16:18（冬時間）。引けの18分後なのでまだ使わない
        now = datetime(2026, 12, 9, 21, 18, tzinfo=timezone.utc)
        df = frame("2026-12-09")
        self.assertEqual(M.unfinished_date(df, now), "2026-12-09")
        self.assertEqual(M.drop_unfinished_bar(df, now).iloc[-1]["date"], "2026-12-08")

    def test_safety_run_at_7_30_jst_uses_it(self):
        now = datetime(2026, 12, 9, 22, 30, tzinfo=timezone.utc)  # 日本時間 12/10 7:30 ＝ 米国東部 17:30
        df = frame("2026-12-09")
        self.assertIsNone(M.unfinished_date(df, now))
        self.assertEqual(M.drop_unfinished_bar(df, now).iloc[-1]["date"], "2026-12-09")

    def test_summer_time_is_handled(self):
        df = frame("2026-07-15")
        df.loc[:, "date"] = ["2026-07-13", "2026-07-14", "2026-07-15"]
        early = datetime(2026, 7, 15, 20, 20, tzinfo=timezone.utc)  # 夏時間の米国東部 16:20
        late = datetime(2026, 7, 15, 21, 30, tzinfo=timezone.utc)  # 17:30
        self.assertEqual(M.unfinished_date(df, early), "2026-07-15")
        self.assertIsNone(M.unfinished_date(df, late))

    def test_scheduled_run_40_minutes_after_the_close_uses_it_in_both_seasons(self):
        winter = datetime(2026, 12, 9, 21, 41, tzinfo=timezone.utc)  # 米国東部 16:41（冬）＝日本時間 6:41
        self.assertIsNone(M.unfinished_date(frame("2026-12-09"), winter))
        df = frame("2026-07-15")
        df.loc[:, "date"] = ["2026-07-13", "2026-07-14", "2026-07-15"]
        summer = datetime(2026, 7, 15, 20, 41, tzinfo=timezone.utc)  # 米国東部 16:41（夏）＝日本時間 5:41
        self.assertIsNone(M.unfinished_date(df, summer))

    def test_settle_boundary_is_exactly_30_minutes(self):
        df = frame("2026-12-09")
        self.assertEqual(M.unfinished_date(df, datetime(2026, 12, 9, 21, 29, 59, tzinfo=timezone.utc)), "2026-12-09")  # 16:29:59
        self.assertIsNone(M.unfinished_date(df, datetime(2026, 12, 9, 21, 30, 0, tzinfo=timezone.utc)))  # 16:30:00

    def test_during_the_session_todays_bar_is_not_used(self):
        self.assertEqual(M.unfinished_date(frame("2026-12-09"), datetime(2026, 12, 9, 18, 0, tzinfo=timezone.utc)), "2026-12-09")  # 13:00 ET

    def test_old_last_bar_is_never_pending(self):
        now = datetime(2026, 12, 9, 21, 18, tzinfo=timezone.utc)
        self.assertIsNone(M.unfinished_date(frame("2026-12-08"), now))  # 最後の足が前日までなら、何も落とさない


if __name__ == "__main__":
    unittest.main()
