"""全米国株の銘柄一覧（nasdaqtrader）と、業種・セクター（Nasdaqスクリーナー）を取得する。

ティッカーの表記は yfinance に合わせる（BRK.B / BRK/B → BRK-B）。
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Callable

import pandas as pd

UA = "Mozilla/5.0 (compatible; market-dashboard/1.0)"
DIR_HOSTS = ["https://www.nasdaqtrader.com/dynamic/SymDir", "http://ftp.nasdaqtrader.com/dynamic/SymDir"]
SCREENER_URLS = [
    "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&offset=0&download=true",
    "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25&offset=0&download=true",
]
MIN_DIRECTORY = 1000  # 銘柄一覧がこれより少ないときは取得失敗とみなす
MIN_SCREENER = 1000  # 業種付き一覧がこれ以上取れたら、それ以上は試さない
# 普通株・ADR以外（ワラント・権利・ユニット・社債・優先株・ファンド）を名前から除く
_EXCLUDE = re.compile(r"\b(warrants?|rights?|units?|notes?|preferred|fund|debentures?|subordinated)\b", re.I)


def http_get(url: str, timeout: int = 40) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - 固定の公開URLのみ
        return r.read().decode("utf-8", errors="replace")


def norm_symbol(sym: str) -> str | None:
    s = (sym or "").strip().upper()
    if not s or any(ch in s for ch in "$^ "):  # 優先株（ABC$D）・指数・空白入りは除く
        return None
    return s.replace(".", "-").replace("/", "-")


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


def _keep(name: str, etf: str, test: str, status: str = "N") -> bool:
    return test == "N" and etf == "N" and status in ("N", "") and not _EXCLUDE.search(name or "")


def load_directory(get: Callable[[str], str] = http_get) -> dict[str, str]:
    """全上場銘柄の {ティッカー: 銘柄名}（ETF・テスト銘柄・ワラント等を除く）。"""
    errors = []
    for host in DIR_HOSTS:
        try:
            nas = parse_pipe(get(f"{host}/nasdaqlisted.txt"))
            oth = parse_pipe(get(f"{host}/otherlisted.txt"))
            break
        except Exception as e:  # noqa: BLE001
            errors.append(f"{host}: {type(e).__name__}: {e}")
    else:
        raise RuntimeError("銘柄一覧を取得できなかった（" + " / ".join(errors) + "）")
    out: dict[str, str] = {}
    for r in nas:
        sym = norm_symbol(r.get("Symbol", ""))
        if sym and _keep(r.get("Security Name", ""), r.get("ETF", "N"), r.get("Test Issue", "N"), r.get("Financial Status", "N")):
            out[sym] = r.get("Security Name", "")
    for r in oth:
        sym = norm_symbol(r.get("ACT Symbol", ""))
        if sym and _keep(r.get("Security Name", ""), r.get("ETF", "N"), r.get("Test Issue", "N")):
            out.setdefault(sym, r.get("Security Name", ""))
    if len(out) < MIN_DIRECTORY:
        raise RuntimeError(f"銘柄一覧が少なすぎる（{len(out)}件）")
    return out


def load_screener(get: Callable[[str], str] = http_get) -> dict[str, dict[str, str]]:
    """{ティッカー: {name, sector, industry}}。取れなければ空（業種なしで続行する）。"""
    best: dict[str, dict[str, str]] = {}
    for url in SCREENER_URLS:
        try:
            body = json.loads(get(url))
            data = body.get("data") or {}
            rows = data.get("rows") or (data.get("table") or {}).get("rows") or []
        except Exception:  # noqa: BLE001
            continue
        cur: dict[str, dict[str, str]] = {}
        for r in rows:
            sym = norm_symbol(r.get("symbol", ""))
            if sym:
                cur[sym] = {"name": (r.get("name") or "").strip(), "sector": (r.get("sector") or "").strip(), "industry": (r.get("industry") or "").strip()}
        if len(cur) > len(best):
            best = cur
        if len(best) >= MIN_SCREENER:
            break
    return best


def build_info(directory: dict[str, str], screener: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = {}
    for sym, name in directory.items():
        s = screener.get(sym, {})
        rows[sym] = {"name": name or s.get("name", ""), "sector": s.get("sector", ""), "industry": s.get("industry", "")}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["name", "sector", "industry"])
