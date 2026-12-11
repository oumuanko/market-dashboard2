"""更新の監査（前回公開との比較・Summary出力）のテスト。ネットワークなし。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import audit as A  # noqa: E402


def frames(vol=1000.0, close=100.0):
    df = pd.DataFrame(
        {
            "date": ["2026-12-07", "2026-12-08", "2026-12-09"],
            "open": 1.0, "high": 1.0, "low": 1.0,
            "close": [98.0, 99.0, close],
            "volume": [900.0, 950.0, vol],
        }
    )
    return {"spx": df}


def prev_payload(vol=1000, close=100.0):
    return {"indices": [{"key": "spx", "name": "S&P 500", "rows": [
        {"d": "2026-12-07", "c": 98.0, "v": 900},
        {"d": "2026-12-08", "c": 99.0, "v": 950},
        {"d": "2026-12-09", "c": close, "v": vol},
    ]}]}


class CompareIndex(unittest.TestCase):
    def test_same_numbers_means_no_diff(self):
        r = A.compare_index(prev_payload(), frames())
        self.assertEqual(r["compared"], 3)
        self.assertEqual(r["diffs"], [])

    def test_volume_revision_is_reported(self):
        r = A.compare_index(prev_payload(vol=1000), frames(vol=1100.0))
        self.assertEqual([(x["field"], x["date"]) for x in r["diffs"]], [("出来高", "2026-12-09")])

    def test_tiny_volume_change_is_ignored_but_close_change_is_not(self):
        self.assertEqual(A.compare_index(prev_payload(vol=1000), frames(vol=1000.5))["diffs"], [])
        r = A.compare_index(prev_payload(close=100.0), frames(close=100.5))
        self.assertEqual([x["field"] for x in r["diffs"]], ["終値"])

    def test_no_previous_or_garbage_previous_means_nothing_compared(self):
        for prev in (None, {}, {"indices": "x"}, {"indices": [{"key": "zzz", "rows": []}]}):
            r = A.compare_index(prev, frames())
            self.assertEqual((r["compared"], r["diffs"]), (0, []))

    def test_only_recent_bars_are_compared(self):
        rows = [{"d": f"2026-01-{i:02d}", "c": 1.0, "v": 1} for i in range(1, 20)]
        r = A.compare_index({"indices": [{"key": "spx", "name": "x", "rows": rows}]}, frames())
        self.assertEqual(r["compared"], 0)  # 新しい足に同じ日付がなければ比べない


class CompareBreadth(unittest.TestCase):
    def payload(self, nh, nl, date="2026-12-09"):
        return {"series": {"dates": ["2026-12-08", date], "nh": [10, nh], "nl": [5, nl], "eligible": [2000, 2001]}}

    def test_same_day_same_counts(self):
        r = A.compare_breadth(self.payload(40, 7), self.payload(40, 7))
        self.assertTrue(r["same_day"])
        self.assertEqual(r["diffs"], [])

    def test_same_day_different_counts(self):
        r = A.compare_breadth(self.payload(40, 7), self.payload(43, 7))
        self.assertEqual(r["diffs"], [{"field": "新高値", "old": 40, "new": 43}])

    def test_different_day_is_not_compared(self):
        r = A.compare_breadth(self.payload(40, 7, "2026-12-08"), self.payload(43, 7, "2026-12-09"))
        self.assertFalse(r["same_day"])
        self.assertEqual(r["diffs"], [])

    def test_missing_previous(self):
        for prev in (None, {}, {"error": "x"}):
            self.assertFalse(A.compare_breadth(prev, self.payload(1, 1))["same_day"])


class Lines(unittest.TestCase):
    now = datetime(2026, 12, 9, 21, 41, tzinfo=timezone.utc)  # 米国東部 16:41・日本時間 12/10 6:41

    def test_minutes_after_close(self):
        self.assertEqual(A.minutes_after_close("2026-12-09", self.now), 41)
        self.assertEqual(A.minutes_after_close("2026-07-15", datetime(2026, 7, 15, 20, 41, tzinfo=timezone.utc)), 41)  # 夏時間でも同じ

    def test_index_lines_show_time_and_diff(self):
        cmp = A.compare_index(prev_payload(vol=1000), frames(vol=1100.0))
        text = "\n".join(A.index_lines(self.now, frames(vol=1100.0), {"spx": "S&P 500"}, None, 30, cmp))
        self.assertIn("2026-12-10 06:41（日本時間）", text)
        self.assertIn("引けから41分後", text)
        self.assertIn("差あり 1件", text)
        self.assertIn("1,000 → 1,100（+10.00%）", text)

    def test_index_lines_without_previous_and_with_pending(self):
        text = "\n".join(A.index_lines(self.now, frames(), {"spx": "S&P 500"}, "2026-12-09", 30, None))
        self.assertIn("比較なし", text)
        self.assertIn("確定待ち", text)

    def test_breadth_lines_with_held_back(self):
        held = {"date": "2026-12-09", "have": 3000, "expected": 5000, "ratio": 0.6}
        text = "\n".join(A.breadth_lines("2026-12-08", {"same_day": False}, held))
        self.assertIn("60%", text)
        self.assertIn("集計の最終日は 2026-12-08", text)


class Files(unittest.TestCase):
    def test_load_json_is_forgiving(self):
        with tempfile.TemporaryDirectory() as d:
            ok, bad, arr = Path(d) / "ok.json", Path(d) / "bad.json", Path(d) / "arr.json"
            ok.write_text(json.dumps({"a": 1}), encoding="utf-8")
            bad.write_text("{oops", encoding="utf-8")
            arr.write_text("[1]", encoding="utf-8")
            self.assertEqual(A.load_json(ok), {"a": 1})
            for p in (bad, arr, Path(d) / "missing.json", None):
                self.assertIsNone(A.load_json(p))

    def test_prev_path(self):
        self.assertIsNone(A.prev_path("market.json", {}))
        self.assertEqual(A.prev_path("market.json", {"PREV_DIR": "prev"}), Path("prev/market.json"))

    def test_step_summary_is_appended_and_missing_target_is_harmless(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "summary.md"
            A.write_step_summary(["## a"], {"GITHUB_STEP_SUMMARY": str(f)})
            A.write_step_summary(["## b"], {"GITHUB_STEP_SUMMARY": str(f)})
            self.assertEqual(f.read_text(encoding="utf-8").split(), ["##", "a", "##", "b"])
            A.write_step_summary(["x"], {})
            A.write_step_summary(["x"], {"GITHUB_STEP_SUMMARY": str(Path(d) / "no" / "such" / "dir" / "f.md")})


if __name__ == "__main__":
    unittest.main()
