#!/usr/bin/env python3
"""自動実行のうち「いま実行すべきもの」だけを通す。

GitHub Actions の定期実行（cron）は世界標準時（UTC）で書くので、米国の夏時間・冬時間で
引けの時刻がずれる。そこで引けの約40分後になる時刻を夏用・冬用の2本置き、季節に合わないほうは
ここで見送る。日本時間 7:30 の実行は「保険」なので、季節に関係なく毎回通す。
手動実行・コードの更新（push）は常に通す。

標準出力と GITHUB_OUTPUT に  run=true / run=false  を書く。
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# update.yml の cron と同じ文字列。ここを変えたら update.yml も変えること
WINTER = "40 21 * * 1-5"  # 冬時間（東部標準時 EST＝UTC-5）の16:40
SUMMER = "40 20 * * 1-5"  # 夏時間（東部夏時間 EDT＝UTC-4）の16:40
SAFETY = "30 22 * * 1-5"  # 日本時間 7:30（保険・季節に関係なく実行）


def is_dst(now_utc: datetime) -> bool:
    return now_utc.astimezone(ET).utcoffset() == timedelta(hours=-4)


def decide(event: str, schedule: str, now_utc: datetime) -> tuple[bool, str]:
    if event != "schedule":
        return True, f"{event or '手動'}実行なので実行する"
    if schedule == WINTER:
        if is_dst(now_utc):
            return False, "冬時間用の定期実行だが、いまは夏時間なので見送る（夏時間用が別にある）"
        return True, "冬時間の引け後の定期実行"
    if schedule == SUMMER:
        if not is_dst(now_utc):
            return False, "夏時間用の定期実行だが、いまは冬時間なので見送る（冬時間用が別にある）"
        return True, "夏時間の引け後の定期実行"
    return True, "保険の定期実行（日本時間 7:30）"


def main() -> int:
    run, reason = decide(os.environ.get("EVENT", ""), os.environ.get("SCHEDULE", ""), datetime.now(timezone.utc))
    print(f"[gate] run={'true' if run else 'false'}：{reason}")
    out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"run={'true' if run else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
