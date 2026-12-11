#!/usr/bin/env python3
"""全米国株の日足を取得し、新高値・新安値（NH-NL）・乖離・業種別RSを site/data/breadth.json に書く。

実行: python scripts/update_breadth.py
何が起きても終了コード0で終わる（指数ページの更新を止めないため）。失敗したときは
breadth.json に error を書き、ページ側に理由が出る。
時間切れ（time_budget_sec）のときは、取れた銘柄だけで計算して続行する。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit  # noqa: E402
import breadth  # noqa: E402
import universe  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIN_BARS = 253  # RSに252営業日前の値が要る。これ未満の銘柄は集計に入らないので捨てる
MIN_COVERAGE = 0.5  # 銘柄一覧のうち取得できた割合がこれ未満なら失敗扱い
FIELDS = ["Close", "High", "Low", "Volume"]


def yf_download(symbols: list[str], years: int) -> pd.DataFrame:
    import yfinance as yf  # 取得時だけ読み込む

    return yf.download(symbols, period=f"{years}y", interval="1d", auto_adjust=True, group_by="ticker", threads=True, progress=False)


def split_download(data: pd.DataFrame, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """yf.download の戻り値を {ティッカー: 日足} に分ける。取れなかった銘柄・履歴が短い銘柄は含めない。"""
    out: dict[str, pd.DataFrame] = {}
    if data is None or len(data) == 0:
        return out
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in set(data.columns.get_level_values(0)):  # 階層が逆（項目が上）の場合
            data = data.swaplevel(axis=1)
        top = set(data.columns.get_level_values(0))
        for s in symbols:
            if s not in top:
                continue
            df = data[s]
            if not all(f in df.columns for f in FIELDS):
                continue
            df = df[FIELDS].dropna(subset=["Close"])
            if len(df) >= MIN_BARS:
                out[s] = df
    elif all(f in data.columns for f in FIELDS) and len(symbols) == 1:
        df = data[FIELDS].dropna(subset=["Close"])
        if len(df) >= MIN_BARS:
            out[symbols[0]] = df
    return out


def fetch_prices(
    symbols: list[str],
    years: int,
    chunk_size: int,
    deadline: float,
    downloader: Callable[[list[str], int], pd.DataFrame] = yf_download,
    sleep: float = 1.0,
    log: Callable[[str], None] = print,
) -> tuple[dict[str, pd.DataFrame], dict]:
    order = list(symbols)
    random.Random(20260101).shuffle(order)  # 時間切れでも偏らないよう順番を混ぜる
    got: dict[str, pd.DataFrame] = {}
    failed_chunks = 0
    timed_out = False
    chunks = [order[i : i + chunk_size] for i in range(0, len(order), chunk_size)]
    for n, chunk in enumerate(chunks, 1):
        if time.time() > deadline:
            timed_out = True
            log(f"[breadth] 時間切れ：{n - 1}/{len(chunks)}まとまりで打ち切る")
            break
        ok = False
        for attempt in (1, 2):
            try:
                got.update(split_download(downloader(chunk, years), chunk))
                ok = True
                break
            except Exception as e:  # noqa: BLE001 - 取得系の例外は種類が多い
                log(f"[breadth] {n}/{len(chunks)} 取得失敗（{attempt}回目）: {type(e).__name__}: {e}")
                time.sleep(3 * attempt if sleep else 0)
        failed_chunks += 0 if ok else 1
        if n % 5 == 0 or n == len(chunks):
            log(f"[breadth] {n}/{len(chunks)}まとまり完了・累計{len(got)}銘柄")
        if sleep:
            time.sleep(sleep)
    return got, {"timed_out": timed_out, "failed_chunks": failed_chunks, "chunks": len(chunks)}


def run(
    cfg: dict,
    now_utc: datetime,
    downloader: Callable[[list[str], int], pd.DataFrame] = yf_download,
    get: Callable[[str], str] = universe.http_get,
    index_fetcher: Callable[[str, int], pd.DataFrame] | None = None,
    sleep: float = 1.0,
    log: Callable[[str], None] = print,
) -> dict:
    t0 = time.time()
    bcfg = breadth.merge_cfg(cfg.get("breadth"))
    deadline = t0 + float(bcfg["time_budget_sec"])

    if index_fetcher is None:
        import update_market as um

        def index_fetcher(symbol: str, years: int) -> pd.DataFrame:
            df = um.fetch_history(symbol, years)
            return um.drop_unfinished_bar(df, now_utc)

    idx_df = index_fetcher(bcfg["index_symbol"], int(bcfg["history_years"]))
    calendar = pd.Index(idx_df["date"].tolist())
    index_close = pd.Series(idx_df["close"].to_numpy(), index=calendar)
    log(f"[breadth] 指数 {len(calendar)}本 最終日 {calendar[-1]}")

    directory = universe.load_directory(get)
    screener = universe.load_screener(get)
    n_all = len(directory)
    directory = universe.drop_spacs(directory, screener)
    info_all = universe.build_info(directory, screener)
    log(f"[breadth] 銘柄一覧 {n_all}件（SPAC除外後 {len(directory)}件）・業種付き一覧 {len(screener)}件")

    prices, stats = fetch_prices(list(directory), int(bcfg["history_years"]), int(bcfg["chunk_size"]), deadline, downloader, sleep, log)
    coverage = len(prices) / max(1, len(directory))
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"株価を取得できた銘柄が少なすぎる（{len(prices)}/{len(directory)}銘柄）。取得元の制限の可能性")

    frames = breadth.align_frames(prices, calendar)
    held = breadth.incomplete_last_day(frames["real"])
    if held:  # 最終日が取得元に出そろっていない → その日は使わず、前日までで集計する
        log(f"[breadth] {held['date']} は値が入った銘柄が{held['have']}/{held['expected']}（{held['ratio'] * 100:.0f}%）しかない。反映待ちとみなして使わない")
        frames = {k: v.iloc[:-1] for k, v in frames.items()}
        index_close = index_close.iloc[:-1]
    syms = list(frames["close"].columns)
    info = info_all.reindex(syms).fillna("")
    meta = {
        "universe": len(directory),
        "fetched": len(syms),
        "coverage_pct": round(coverage * 100.0, 1),
        "screener_rows": len(screener),
        "industry_known": int((info["industry"] != "").sum()),
        "untranslated": universe.untranslated(info)[:40],
        "timed_out": stats["timed_out"],
        "failed_chunks": stats["failed_chunks"],
        "held_back": held,
        "seconds": round(time.time() - t0, 1),
    }
    payload = breadth.build_payload(frames, index_close, info, bcfg, meta, now_utc.isoformat(timespec="seconds"))
    payload["meta"]["seconds"] = round(time.time() - t0, 1)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--out", default=str(ROOT / "site" / "data" / "breadth.json"))
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    now_utc = datetime.now(timezone.utc)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = run(cfg, now_utc)
        try:  # 監査（記録だけ。失敗しても更新は止めない）
            cmp = audit.compare_breadth(audit.load_json(audit.prev_path("breadth.json")), payload)
            audit.write_step_summary(audit.breadth_lines(payload["asof"], cmp, payload["meta"].get("held_back")))
        except Exception as e:  # noqa: BLE001
            print(f"[audit] 記録できなかった: {type(e).__name__}: {e}", file=sys.stderr)
        out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        s, m = payload["summary"], payload["meta"]
        print(f"[breadth] {payload['asof']} 新高値 {s['nh']}・新安値 {s['nl']}・差 {s['net']:+d}（母集団{s['eligible']}）・乖離 {'警戒' if s['divergence']['on'] else 'なし'}・取得 {m['fetched']}/{m['universe']}銘柄・{m['seconds']}秒")
        if m["untranslated"]:
            print(f"[breadth] 日本語にできなかった業種名 {len(m['untranslated'])}件: " + " / ".join(m["untranslated"]))
    except Exception as e:  # noqa: BLE001
        print(f"[breadth] 失敗: {type(e).__name__}: {e}", file=sys.stderr)
        out.write_text(
            json.dumps({"schema": 2, "generated_at": now_utc.isoformat(timespec="seconds"), "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"[breadth] 想定外のエラー: {e}", file=sys.stderr)
        sys.exit(0)
