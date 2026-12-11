"""自動実行の振り分け（夏時間・冬時間）のテスト。ネットワークなし。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gate as G  # noqa: E402


def utc(y, mo, d, h, mi):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


class Decide(unittest.TestCase):
    def test_manual_and_push_always_run(self):
        for ev in ("workflow_dispatch", "push", ""):
            self.assertTrue(G.decide(ev, "", utc(2026, 12, 9, 21, 10))[0])

    def test_winter_cron_runs_in_winter_only(self):
        self.assertTrue(G.decide("schedule", G.WINTER, utc(2026, 12, 9, 21, 41))[0])
        self.assertFalse(G.decide("schedule", G.WINTER, utc(2026, 7, 15, 21, 41))[0])

    def test_summer_cron_runs_in_summer_only(self):
        self.assertTrue(G.decide("schedule", G.SUMMER, utc(2026, 7, 15, 20, 41))[0])
        self.assertFalse(G.decide("schedule", G.SUMMER, utc(2026, 12, 9, 20, 41))[0])

    def test_exactly_one_early_cron_runs_every_weekday_of_the_year(self):
        # 夏時間への切り替え（3月第2日曜）・冬時間への切り替え（11月第1日曜）の前後を含め、毎日ちょうど1本だけ通る
        from datetime import date, timedelta

        d = date(2026, 1, 1)
        while d.year == 2026:
            if d.weekday() < 5:
                n = sum(
                    G.decide("schedule", cron, utc(d.year, d.month, d.day, h, 41))[0]
                    for cron, h in ((G.WINTER, 21), (G.SUMMER, 20))
                )
                self.assertEqual(n, 1, d)
            d += timedelta(days=1)

    def test_the_run_that_passes_is_40_minutes_after_the_close(self):
        # 通った実行は、米国東部の16:40（＝引けの40分後）になっている
        from zoneinfo import ZoneInfo

        for now in (utc(2026, 12, 9, 21, 40), utc(2026, 7, 15, 20, 40), utc(2026, 3, 9, 20, 40), utc(2026, 11, 2, 20, 40), utc(2026, 11, 2, 21, 40)):
            cron = G.WINTER if now.hour == 21 else G.SUMMER
            if G.decide("schedule", cron, now)[0]:
                et = now.astimezone(ZoneInfo("America/New_York"))
                self.assertEqual((et.hour, et.minute), (16, 40), now)

    def test_safety_run_always_runs(self):
        for now in (utc(2026, 12, 9, 22, 31), utc(2026, 7, 15, 22, 31)):
            self.assertTrue(G.decide("schedule", G.SAFETY, now)[0])

    def test_unknown_schedule_runs(self):
        self.assertTrue(G.decide("schedule", "0 0 * * *", utc(2026, 12, 9, 0, 0))[0])


class Main(unittest.TestCase):
    def test_writes_github_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.txt"
            env = {"EVENT": "workflow_dispatch", "SCHEDULE": "", "GITHUB_OUTPUT": str(out)}
            with mock.patch.dict(os.environ, env):
                self.assertEqual(G.main(), 0)
            self.assertEqual(out.read_text(encoding="utf-8").strip(), "run=true")

    def test_cron_strings_match_the_workflow_file(self):
        text = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "update.yml").read_text(encoding="utf-8")
        for cron in (G.WINTER, G.SUMMER, G.SAFETY):
            self.assertIn(f'cron: "{cron}"', text)


if __name__ == "__main__":
    unittest.main()
