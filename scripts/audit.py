"""更新の監査：「引け直後に取ったデータ」と「あとから取り直したデータ」の差を記録する。

自動更新を引けの約40分後に早めたぶん、取得元（Yahoo!）の数字があとから直る可能性がある。
そのとき前回公開したデータと見比べて、同じ日付の足の終値・出来高、新高値・新安値の数が変わったかを
ログと GitHub の実行結果ページ（Summary）に残す。差がずっと出なければ、確定扱いにするまでの待ち時間を
さらに短くできる、という判断の材料になる。

ここは記録だけで、公開するデータの中身は変えない。何が起きても更新は止めない。
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

JST = ZoneInfo("Asia/Tokyo")
ET = ZoneInfo("America/New_York")
PRICE_TOL = 1e-4  # 終値は0.01%以上違ったら「差」
VOLUME_TOL = 1e-3  # 出来高は0.1%以上違ったら「差」
RECENT = 5  # 直近何本の足を見比べるか


def prev_path(name: str, environ: dict[str, str] | None = None) -> Path | None:
    """前回公開したファイルの置き場（環境変数 PREV_DIR）。なければ None。"""
    env = os.environ if environ is None else environ
    base = env.get("PREV_DIR", "").strip()
    return Path(base) / name if base else None


def load_json(path: Path | None) -> dict | None:
    """壊れていても、なくても None を返す（比較をやめるだけで、更新は止めない）。"""
    if path is None:
        return None
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def minutes_after_close(date_str: str, now_utc: datetime) -> int:
    """その日の米国の引け（東部時間16:00。短縮取引の日も16:00で数える）から何分たったか。"""
    close = datetime.strptime(date_str, "%Y-%m-%d").replace(hour=16, tzinfo=ET)
    return int((now_utc - close).total_seconds() // 60)


def compare_index(prev: dict | None, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """前回公開した指数データ（market.json）と、今回取り直した足を、同じ日付どうしで比べる。"""
    out: dict[str, Any] = {"compared": 0, "diffs": []}
    if not prev or not isinstance(prev.get("indices"), list):
        return out
    for ix in prev["indices"]:
        df = frames.get(ix.get("key"))
        if df is None or not isinstance(ix.get("rows"), list):
            continue
        new = df.set_index("date")
        for r in ix["rows"][-RECENT:]:
            d = r.get("d")
            if d not in new.index:
                continue
            out["compared"] += 1
            name = ix.get("name", ix.get("key"))
            for field, col, tol in (("終値", "c", PRICE_TOL), ("出来高", "v", VOLUME_TOL)):
                old = r.get(col)
                src = "close" if col == "c" else "volume"
                cur = float(new.at[d, src])
                if old and abs(cur / float(old) - 1.0) > tol:
                    out["diffs"].append({"index": name, "date": d, "field": field, "old": old, "new": cur})
    return out


def compare_breadth(prev: dict | None, payload: dict) -> dict[str, Any]:
    """前回公開した全米国株の集計と、今回の集計を、同じ日付で比べる（日付が違えば比べない）。"""
    try:
        ps, ns = prev["series"], payload["series"]  # type: ignore[index]
        p_date, n_date = ps["dates"][-1], ns["dates"][-1]
    except (TypeError, KeyError, IndexError):
        return {"same_day": False, "date": None, "diffs": []}
    if p_date != n_date:
        return {"same_day": False, "date": n_date, "prev_date": p_date, "diffs": []}
    diffs = []
    for field, label in (("nh", "新高値"), ("nl", "新安値")):
        old, new = ps[field][-1], ns[field][-1]
        if old is not None and new is not None and old != new:
            diffs.append({"field": label, "old": old, "new": new})
    return {"same_day": True, "date": n_date, "diffs": diffs, "eligible": (ps.get("eligible", [None])[-1], ns["eligible"][-1])}


def _fmt(v: float, field: str) -> str:
    return f"{v:,.2f}" if field == "終値" else f"{v:,.0f}"


def index_lines(now_utc: datetime, frames: dict[str, pd.DataFrame], names: dict[str, str], pending: str | None, settle_min: int, cmp: dict | None) -> list[str]:
    jst = now_utc.astimezone(JST)
    et = now_utc.astimezone(ET)
    lines = [
        "## 更新の監査",
        f"- 実行：{jst:%Y-%m-%d %H:%M}（日本時間）／ 米国東部 {et:%m-%d %H:%M}",
    ]
    for key, df in frames.items():
        last = df.iloc[-1]
        lines.append(
            f"- {names.get(key, key)}：最終足 {last['date']}（引けから{minutes_after_close(str(last['date']), now_utc)}分後）"
            f"・終値 {float(last['close']):,.2f}・出来高 {float(last['volume']):,.0f}"
        )
    if pending:
        lines.append(f"- {pending} の足は、引けから{settle_min}分たっていないため使っていない（確定待ち）")
    if cmp is None or not cmp.get("compared"):
        lines.append("- 前回公開との比較：前回のデータがないため比較なし")
    elif not cmp["diffs"]:
        lines.append(f"- 前回公開との比較：同じ日付の足 {cmp['compared']}本を比べて、差なし")
    else:
        lines.append(f"- 前回公開との比較：**差あり {len(cmp['diffs'])}件**（同じ日付の足 {cmp['compared']}本中）")
        for x in cmp["diffs"]:
            pct = (x["new"] / float(x["old"]) - 1.0) * 100.0
            lines.append(f"  - {x['index']} {x['date']} {x['field']}：{_fmt(float(x['old']), x['field'])} → {_fmt(x['new'], x['field'])}（{pct:+.2f}%）")
    return lines


def breadth_lines(asof: str, cmp: dict, held_back: dict | None) -> list[str]:
    lines = ["### 全米国株の集計"]
    if held_back:
        lines.append(
            f"- {held_back['date']} の株価は、取得できた銘柄が{held_back['have']}銘柄で、直近の通常日（{held_back['expected']}銘柄）の"
            f"{held_back['ratio'] * 100:.0f}%しかなかったため、取得元の反映待ちとみなして使っていない。集計の最終日は {asof}"
        )
    if not cmp.get("same_day"):
        lines.append("- 前回公開との比較：前回と日付が違う、または前回のデータがないため比較なし")
    elif not cmp["diffs"]:
        lines.append(f"- 前回公開との比較：{cmp['date']} の新高値・新安値の数は差なし")
    else:
        lines.append(f"- 前回公開との比較：**{cmp['date']} の数が変わった**")
        for x in cmp["diffs"]:
            lines.append(f"  - {x['field']}：{x['old']} → {x['new']}")
    return lines


def write_step_summary(lines: list[str], environ: dict[str, str] | None = None) -> None:
    """ログに出し、GitHub Actions の実行結果ページ（Summary）にも追記する。失敗しても何も起きない。"""
    for ln in lines:
        print(f"[audit] {ln}")
    env = os.environ if environ is None else environ
    target = env.get("GITHUB_STEP_SUMMARY", "").strip()
    if not target:
        return
    try:
        with open(target, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n\n")
    except OSError:
        pass
