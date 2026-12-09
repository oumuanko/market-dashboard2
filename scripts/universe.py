"""全米国株の銘柄一覧（nasdaqtrader）と、業種・セクター（Nasdaqスクリーナー）を取得する。

ティッカーの表記は yfinance に合わせる（BRK.B / BRK/B → BRK-B）。
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Callable

import pandas as pd

import ja_names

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
# 白紙小切手会社（SPAC）。株価が10ドル前後で動かず、52週高値・安値の数を歪めるので除く
_SPAC_NAME = re.compile(r"\bacquisition\s+(corp|corporation|company|co|ltd|limited|inc|holdings)\b", re.I)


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


def is_spac(name: str, industry_en: str = "") -> bool:
    return (industry_en or "").strip().lower() == "blank checks" or bool(_SPAC_NAME.search(name or ""))


def drop_spacs(directory: dict[str, str], screener: dict[str, dict[str, str]]) -> dict[str, str]:
    return {sym: nm for sym, nm in directory.items() if not is_spac(nm, screener.get(sym, {}).get("industry", ""))}


def build_info(directory: dict[str, str], screener: dict[str, dict[str, str]]) -> pd.DataFrame:
    """業種・セクターは日本語に直す。直せない名前は英語のまま残し（industry_en と同じ値）、一覧は untranslated で調べる。"""
    rows = {}
    for sym, name in directory.items():
        s = screener.get(sym, {})
        sec_en, ind_en = s.get("sector", ""), s.get("industry", "")
        sec_ja, ind_ja = ja_names.sector_ja(sec_en), ja_names.industry_ja(ind_en)
        rows[sym] = {
            "name": name or s.get("name", ""),
            "sector": sec_en if sec_ja is None else sec_ja,
            "industry": ind_en if ind_ja is None else ind_ja,
            "sector_en": sec_en,
            "industry_en": ind_en,
        }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["name", "sector", "industry", "sector_en", "industry_en"])


def untranslated(info: pd.DataFrame) -> list[str]:
    """日本語にできなかった業種名（英語）。取得できた銘柄のうち、この名前の銘柄数が多い順。"""
    bad = info[(info["industry_en"] != "") & info["industry_en"].map(lambda x: ja_names.industry_ja(x) is None)]
    return bad["industry_en"].value_counts().index.tolist()
