#!/usr/bin/env python3
"""指数の日足を取得し、moomoo式でDD/FTD/色を判定して site/data/market.json を作る。

実行: python scripts/update_market.py [--no-breadth]
指数の取得に失敗したときは終了コード1で止まる（GitHub Actionsが失敗メールを送る）。
古いデータのまま公開しないための仕様。
そのあと全米国株の集計（update_breadth.py）を別プロセスで実行する。こちらは失敗しても指数ページの更新には影響しない。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit  # noqa: E402
from rules import FIXED, analyze, merge_rules  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIN_ROWS = 400
MAX_STALE_DAYS = 6  # 3連休＋予備。これより古い最終日なら取得失敗とみなす
SETTLE_MIN = 30  # 米国の引け（東部時間16:00）から何分たつまで、その日の足を確定扱いにしないか


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.reset_index()
    date_col = df.columns[0]
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d"),
            "open": df["Open"],
            "high": df["High"],
            "low": df["Low"],
            "close": df["Close"],
            "volume": df["Volume"],
        }
    )
    out = out.dropna(subset=["open", "high", "low", "close", "volume"])
    out = out[out["volume"] > 0]
    out = out.drop_duplicates(subset="date", keep="last").sort_values("date").reset_index(drop=True)
    return out


def fetch_history(symbol: str, years: int, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf  # 取得時だけ読み込む（テストでは不要）

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.Ticker(symbol).history(period=f"{years}y", interval="1d", auto_adjust=False)
            if raw is not None and len(raw) > 0:
                return normalize(raw)
            last_err = RuntimeError("空のデータが返ってきた")
        except Exception as e:  # noqa: BLE001 - 取得系の例外は種類が多いので全て再試行する
            last_err = e
        print(f"[retry {attempt}/{retries}] {symbol}: {last_err}", file=sys.stderr)
        time.sleep(5 * attempt)
    raise RuntimeError(f"{symbol}: 取得に失敗した（{last_err}）")


def unfinished_date(df: pd.DataFrame, now_utc: datetime) -> str | None:
    """最後の足が「まだ確定扱いにしない足」ならその日付を返す。

    米国の引け（現地16:00）から SETTLE_MIN 分（30分）たつまでは、取得元の終値・出来高が確定していないことが
    あるので使わない。日本時間では、冬は6:30、夏は5:30より前。
    自動実行は引けの約40分後（冬は6:40ごろ・夏は5:40ごろ）なので、通常は引っかからない。
    引っかかるのは、引けの直後に手動実行したときや、コードを更新した（push）ときだけ。
    """
    et = now_utc.astimezone(ZoneInfo("America/New_York"))
    last = str(df.iloc[-1]["date"])
    if last != et.strftime("%Y-%m-%d"):
        return None
    settled_at = et.replace(hour=16, minute=0, second=0, microsecond=0) + timedelta(minutes=SETTLE_MIN)
    return last if et < settled_at else None


def drop_unfinished_bar(df: pd.DataFrame, now_utc: datetime) -> pd.DataFrame:
    """場中や引け直後に実行された場合、その日の足は使わない（確定した終値だけで判定する）。"""
    if unfinished_date(df, now_utc):
        return df.iloc[:-1].reset_index(drop=True)
    return df


def validate(name: str, df: pd.DataFrame, now_utc: datetime) -> None:
    if len(df) < MIN_ROWS:
        raise RuntimeError(f"{name}: データが{len(df)}本しかない（{MIN_ROWS}本以上必要）")
    last = datetime.strptime(df.iloc[-1]["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    age = (now_utc - last).days
    if age > MAX_STALE_DAYS:
        raise RuntimeError(f"{name}: 最終日が{df.iloc[-1]['date']}で{age}日前のまま。取得元が止まっている可能性")


def build_payload(frames: dict[str, pd.DataFrame], cfg: dict, now_utc: datetime, pending: str | None = None) -> dict:
    rules = merge_rules(cfg.get("rules"))
    display = int(cfg.get("display_sessions", 260))
    indices = []
    for spec in cfg["indices"]:
        result = analyze(frames[spec["key"]], rules, display_sessions=display)
        indices.append({"key": spec["key"], "name": spec["name"], "symbol": spec["symbol"], **result})
    return {
        "schema": 2,
        "generated_at": now_utc.isoformat(timespec="seconds"),
        "asof": max(i["summary"]["date"] for i in indices),
        "pending": pending,  # 確定待ちのため使わなかった足の日付（なければ None）
        "rules": {**rules, "fixed": dict(FIXED)},
        "indices": indices,
    }


def run_breadth(timeout: int = 660) -> None:
    """全米国株の新高値・新安値（NH-NL）集計・業種RS。失敗・遅延しても指数ページは止めない。"""
    script = Path(__file__).resolve().parent / "update_breadth.py"
    try:
        subprocess.run([sys.executable, str(script)], timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        print(f"[breadth] {timeout}秒で打ち切った（指数ページには影響なし）", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"[breadth] 実行できなかった: {e}（指数ページには影響なし）", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--out", default=str(ROOT / "site" / "data" / "market.json"))
    parser.add_argument("--no-breadth", action="store_true", help="全米国株の集計を実行しない")
    parser.add_argument("--prev-dir", default=os.environ.get("PREV_DIR", ""), help="前回公開したデータの置き場（監査用。なくてもよい）")
    args = parser.parse_args()
    if args.prev_dir:
        os.environ["PREV_DIR"] = args.prev_dir  # 全米国株の集計（別プロセス）にも渡る

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    now_utc = datetime.now(timezone.utc)

    frames: dict[str, pd.DataFrame] = {}
    pending: str | None = None
    for spec in cfg["indices"]:
        df = fetch_history(spec["symbol"], int(cfg.get("history_years", 5)))
        pending = unfinished_date(df, now_utc) or pending
        df = drop_unfinished_bar(df, now_utc)
        validate(spec["name"], df, now_utc)
        frames[spec["key"]] = df
        print(f"{spec['name']}: {len(df)}本 最終日 {df.iloc[-1]['date']}")

    payload = build_payload(frames, cfg, now_utc, pending)
    try:  # 監査（記録だけ。失敗しても更新は止めない）
        cmp = audit.compare_index(audit.load_json(audit.prev_path("market.json")), frames)
        names = {spec["key"]: spec["name"] for spec in cfg["indices"]}
        audit.write_step_summary(audit.index_lines(now_utc, frames, names, pending, SETTLE_MIN, cmp))
    except Exception as e:  # noqa: BLE001
        print(f"[audit] 記録できなかった: {type(e).__name__}: {e}", file=sys.stderr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for i in payload["indices"]:
        s = i["summary"]
        print(f"{i['name']}: {s['date']} {s['label']} / DD {s['dd_count']} FTD有効 {s['ftd_valid']} / {s['reason']}")
    if not args.no_breadth:
        run_breadth()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
