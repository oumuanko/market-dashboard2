#!/usr/bin/env python3
"""取得テスト（診断用）。新高値・新安値（NH-NL）・業種RSに使うデータが取れるかを調べて
site/data/probe.json に書く。結果はページ下部の「取得テスト」欄に出る。

調べること
  1. nasdaqtrader の銘柄一覧（全上場銘柄。取得できれば母集団の元データになる）
  2. Nasdaq のスクリーナーAPI（業種・セクター付きの一覧。取得できれば業種分類の元データになる）
  3. yfinance での一括株価取得（約100銘柄を等間隔に抽出して、成功数と所要秒数を測る）
  4. yfinance での業種情報（数銘柄だけ）

このスクリプトは何があっても終了コード0で終わる。指数ページの更新を止めないため。
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = "Mozilla/5.0 (compatible; market-dashboard-probe/1.0)"
SAMPLE_N = 100


def http_get(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - 固定の公開URLのみ
        return r.read().decode("utf-8", errors="replace")


def parse_pipe(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    head = lines[0].split("|")
    rows = []
    for ln in lines[1:]:
        if ln.startswith("File Creation Time"):
            continue
        cols = ln.split("|")
        if len(cols) == len(head):
            rows.append(dict(zip(head, cols)))
    return rows


def probe_symbol_directory() -> tuple[dict, list[str]]:
    """nasdaqtrader の銘柄一覧。戻り値は(結果, 抽出した通常株のティッカー一覧)。"""
    res: dict = {"ok": False}
    symbols: list[str] = []
    errors = []
    hosts = ["https://www.nasdaqtrader.com/dynamic/SymDir", "http://ftp.nasdaqtrader.com/dynamic/SymDir"]
    nas, oth = [], []
    for host in hosts:
        try:
            nas = parse_pipe(http_get(f"{host}/nasdaqlisted.txt"))
            oth = parse_pipe(http_get(f"{host}/otherlisted.txt"))
            res["host"] = host
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{host}: {type(e).__name__}: {e}")
    if not nas and not oth:
        res["error"] = " / ".join(errors) or "空のデータ"
        return res, symbols

    def keep(sym: str, name: str, etf: str, test: str) -> bool:
        if test != "N" or etf != "N":
            return False
        if not sym or any(ch in sym for ch in "$.^ "):  # 優先株・ワラント系などは除く
            return False
        low = name.lower()
        return not any(w in low for w in (" warrant", " right", " unit", "preferred", " notes", "depositary share"))

    for r in nas:
        if keep(r.get("Symbol", ""), r.get("Security Name", ""), r.get("ETF", "N"), r.get("Test Issue", "N")):
            symbols.append(r["Symbol"].strip())
    for r in oth:
        if keep(r.get("ACT Symbol", ""), r.get("Security Name", ""), r.get("ETF", "N"), r.get("Test Issue", "N")):
            symbols.append(r["ACT Symbol"].strip())
    symbols = sorted(set(symbols))
    res.update({"ok": True, "nasdaqlisted_rows": len(nas), "otherlisted_rows": len(oth), "stocks_after_filter": len(symbols)})
    return res, symbols


def probe_screener() -> dict:
    """Nasdaqのスクリーナー。業種(industry)・セクター(sector)が付いているかを確認する。"""
    res: dict = {"ok": False}
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25&offset=0&download=true"
    try:
        body = json.loads(http_get(url, timeout=30))
        rows = (body.get("data") or {}).get("rows") or (body.get("data") or {}).get("table", {}).get("rows") or []
        res["ok"] = len(rows) > 0
        res["rows"] = len(rows)
        if rows:
            res["fields"] = sorted(rows[0].keys())
            res["has_sector"] = any(r.get("sector") for r in rows)
            res["has_industry"] = any(r.get("industry") for r in rows)
            res["sample"] = [{k: r.get(k) for k in ("symbol", "sector", "industry")} for r in rows[:3]]
        else:
            res["error"] = "行が空"
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def probe_yfinance(symbols: list[str]) -> tuple[dict, dict]:
    batch: dict = {"ok": False}
    info: dict = {"ok": False}
    if not symbols:
        symbols = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
        batch["note"] = "銘柄一覧が取れなかったので固定5銘柄で試験"
    step = max(1, len(symbols) // SAMPLE_N)
    sample = symbols[::step][:SAMPLE_N]
    try:
        import yfinance as yf

        t0 = time.time()
        data = yf.download(sample, period="1y", interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
        sec = time.time() - t0
        got = 0
        if data is not None and len(data) > 0:
            for s in sample:
                try:
                    col = data[s]["Close"].dropna() if len(sample) > 1 else data["Close"].dropna()
                    if len(col) >= 200:
                        got += 1
                except Exception:  # noqa: BLE001
                    continue
        batch.update({"ok": got > 0, "requested": len(sample), "usable_200bars": got, "seconds": round(sec, 1)})
        if sec > 0 and got:
            full = len(symbols)
            batch["estimated_seconds_for_all"] = int(sec / len(sample) * full)
        # 業種情報（数銘柄）
        t1 = time.time()
        rows = []
        for s in sample[:5]:
            try:
                i = yf.Ticker(s).info or {}
                rows.append({"symbol": s, "sector": i.get("sector"), "industry": i.get("industry")})
            except Exception as e:  # noqa: BLE001
                rows.append({"symbol": s, "error": f"{type(e).__name__}"})
        info.update({"ok": any(r.get("industry") for r in rows), "seconds": round(time.time() - t1, 1), "sample": rows})
    except Exception as e:  # noqa: BLE001
        batch["error"] = f"{type(e).__name__}: {e}"
    return batch, info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "site" / "data" / "probe.json"))
    args = parser.parse_args()

    result: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    symbols: list[str] = []
    steps = (
        ("symbol_directory", lambda: probe_symbol_directory()),
        ("screener", lambda: probe_screener()),
    )
    for key, fn in steps:
        try:
            out = fn()
            if key == "symbol_directory":
                result[key], symbols = out
            else:
                result[key] = out
        except Exception as e:  # noqa: BLE001
            result[key] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        result["yfinance_batch"], result["yfinance_info"] = probe_yfinance(symbols)
    except Exception as e:  # noqa: BLE001
        result["yfinance_batch"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    out = Path(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        print(f"[probe] 書き込み失敗: {e}", file=sys.stderr)
    print("[probe] " + json.dumps({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in result.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"[probe] 想定外のエラー: {e}", file=sys.stderr)
        sys.exit(0)
