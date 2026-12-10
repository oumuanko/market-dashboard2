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
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import FIXED, analyze, merge_rules  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIN_ROWS = 400
MAX_STALE_DAYS = 6  # 3連休＋予備。これより古い最終日なら取得失敗とみなす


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

    米国の引け（現地16:00）から30分たつまでは、取得元の終値・出来高が確定していないことがあるので使わない。
    日本時間では、冬は6:30、夏は5:30より前。毎朝7:30の自動実行はこの後なので、通常は引っかからない。
    """
    et = now_utc.astimezone(ZoneInfo("America/New_York"))
    if df.iloc[-1]["date"] == et.strftime("%Y-%m-%d") and (et.hour, et.minute) < (16, 30):
        return str(df.iloc[-1]["date"])
    return None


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
    args = parser.parse_args()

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
