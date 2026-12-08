"""全米国株のトレンドテンプレート該当数・RSレーティング・業種別RS・指数との乖離を計算する。

ネットワークは使わない。入力は「日付 × ティッカー」の表（終値・高値・安値・出来高。分割調整済み）。

トレンドテンプレート（ミネルヴィニ）の8条件
  1. 終値が150日線と200日線の上
  2. 150日線が200日線の上
  3. 200日線が上向き（ma_trend_days営業日前より高い）
  4. 50日線が150日線と200日線の上
  5. 終値が50日線の上
  6. 終値が52週安値より30%以上高い
  7. 終値が52週高値の25%以内（高値の75%以上）
  8. RSレーティングが rs_min 以上

RSレーティング（IBD式の近似）
  過去63・126・189・252営業日の騰落率を 40%・20%・20%・20% で加重した値を、
  母集団（価格と売買代金の条件を満たす銘柄）の中で順位づけし、1〜99にしたもの。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULTS: dict[str, Any] = {
    "index_symbol": "^GSPC",
    "history_years": 3,
    "display_sessions": 260,
    "min_price": 10.0,
    "min_dollar_volume": 5_000_000.0,
    "rs_min": 70.0,
    "ma_trend_days": 21,
    "min_industry_members": 5,
    "div_index_near": 0.03,
    "div_breadth_drop": 0.25,
    "chunk_size": 250,
    "time_budget_sec": 480,
}

# 条件の中に直接書かれている数字
MA_SHORT, MA_MID, MA_LONG = 50, 150, 200
LOW_MULT = 1.30  # 52週安値の+30%以上
HIGH_MULT = 0.75  # 52週高値の75%以上（=高値から25%以内）
YEAR_N = 252
RS_N = (63, 126, 189, 252)
RS_W = (0.4, 0.2, 0.2, 0.2)
DV_N = 50  # 売買代金の平均日数
DIV_LOOKBACK = 60  # 乖離判定で「高値」「ピーク」を見る営業日数
NEAR_HIGH = 0.98  # 「52週高値圏」＝高値の98%以上
HIST_WEEKS = 26  # 業種の順位推移（週）

FIXED = {
    "MA_SHORT": MA_SHORT,
    "MA_MID": MA_MID,
    "MA_LONG": MA_LONG,
    "LOW_PCT": int(round((LOW_MULT - 1) * 100)),
    "HIGH_PCT": int(round((1 - HIGH_MULT) * 100)),
    "YEAR_N": YEAR_N,
    "DV_N": DV_N,
    "DIV_LOOKBACK": DIV_LOOKBACK,
    "NEAR_HIGH_PCT": int(round((1 - NEAR_HIGH) * 100)),
}


def merge_cfg(override: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    for key, value in (override or {}).items():
        if key not in cfg:
            raise ValueError(f"config.json の breadth に未知の項目「{key}」がある")
        cfg[key] = value
    return cfg


# --------------------------------------------------------------------------------------
# 表の整形
# --------------------------------------------------------------------------------------
def align_frames(per_ticker: dict[str, pd.DataFrame], calendar: pd.Index, gap_limit: int = 3) -> dict[str, pd.DataFrame]:
    """ティッカーごとの日足を、共通の日付（calendar）の表にそろえる。

    株価は欠けた日を最大 gap_limit 営業日まで前日の値で埋める（取引停止など）。出来高の欠けは0。
    """
    out: dict[str, pd.DataFrame] = {}
    for field, key in (("close", "Close"), ("high", "High"), ("low", "Low"), ("volume", "Volume")):
        cols = {}
        for sym, df in per_ticker.items():
            if df is None or key not in df.columns or len(df) == 0:
                continue
            s = df[key].astype("float64")
            s.index = pd.Index([str(x)[:10] for x in s.index])
            s = s[~s.index.duplicated(keep="last")]
            cols[sym] = s.reindex(calendar)
        frame = pd.DataFrame(cols, index=calendar)
        if field == "volume":
            frame = frame.fillna(0.0)
        else:
            frame = frame.ffill(limit=gap_limit)
        out[field] = frame
    return out


# --------------------------------------------------------------------------------------
# トレンドテンプレートとRS
# --------------------------------------------------------------------------------------
def compute_core(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, vol: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    c = close.astype("float64")
    c = c.where(c > 0)  # 0以下の株価（データ異常）は欠損として扱う
    ma50 = c.rolling(MA_SHORT).mean()
    ma150 = c.rolling(MA_MID).mean()
    ma200 = c.rolling(MA_LONG).mean()
    ma200_prev = ma200.shift(int(cfg["ma_trend_days"]))
    hi52 = high.astype("float64").rolling(YEAR_N).max()
    lo52 = low.astype("float64").rolling(YEAR_N).min()
    dollar_vol = (c * vol.astype("float64")).rolling(DV_N).mean()

    score = None
    for n, w in zip(RS_N, RS_W):
        part = (c / c.shift(n) - 1.0) * w
        score = part if score is None else score + part

    eligible = (c >= float(cfg["min_price"])) & (dollar_vol >= float(cfg["min_dollar_volume"])) & score.notna()
    pct_rank = score.where(eligible).rank(axis=1, pct=True)
    rs = 1.0 + pct_rank * 98.0  # 1〜99

    conds = {
        "c1": (c > ma150) & (c > ma200),
        "c2": ma150 > ma200,
        "c3": ma200 > ma200_prev,
        "c4": (ma50 > ma150) & (ma50 > ma200),
        "c5": c > ma50,
        "c6": c >= lo52 * LOW_MULT,
        "c7": c >= hi52 * HIGH_MULT,
    }
    base = conds["c1"]
    for k in ("c2", "c3", "c4", "c5", "c6", "c7"):
        base = base & conds[k]
    tt = base & eligible & (rs >= float(cfg["rs_min"]))
    return {"close": c, "ma50": ma50, "hi52": hi52, "rs": rs, "eligible": eligible, "tt": tt, "conds": conds}


def count_series(core: dict[str, Any]) -> pd.DataFrame:
    tt_n = core["tt"].sum(axis=1).astype(float)
    el_n = core["eligible"].sum(axis=1).astype(float)
    pct = (tt_n / el_n.where(el_n > 0)) * 100.0
    return pd.DataFrame({"count": tt_n, "eligible": el_n, "pct": pct})


# --------------------------------------------------------------------------------------
# 指数との乖離
# --------------------------------------------------------------------------------------
def divergence(index_close: pd.Series, pct: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    """乖離の日次判定。

    警戒 ＝ 指数が直近60営業日の高値から div_index_near 以内（高値圏）
          かつ トレンドテンプレート該当率が直近60営業日のピークの (1 - div_breadth_drop) 以下まで低下
    """
    n = DIV_LOOKBACK
    idx_high = index_close.rolling(n, min_periods=n).max()
    near = index_close >= idx_high * (1.0 - float(cfg["div_index_near"]))
    peak = pct.rolling(n, min_periods=n).max()
    weak = pct <= peak * (1.0 - float(cfg["div_breadth_drop"]))
    on = (near & weak & idx_high.notna() & peak.notna()).astype(int)
    return pd.DataFrame({"on": on, "near": near.astype(int), "weak": weak.astype(int), "idx_high": idx_high, "peak": peak})


def divergence_reason(idx_close: float, d: pd.Series, pct_now: float) -> str:
    if np.isnan(d["idx_high"]) or np.isnan(d["peak"]):
        return "判定に必要な期間のデータがまだない"
    off = (idx_close / d["idx_high"] - 1.0) * 100.0
    ratio = pct_now / d["peak"] * 100.0 if d["peak"] else float("nan")
    if d["on"]:
        return (
            f"指数は直近{DIV_LOOKBACK}日高値の{off:+.1f}%と高値圏なのに、"
            f"該当率は{DIV_LOOKBACK}日ピーク（{d['peak']:.1f}%）の{ratio:.0f}%（{pct_now:.1f}%）まで低下"
        )
    if not d["near"]:
        return f"指数が直近{DIV_LOOKBACK}日高値の{off:+.1f}%で、高値圏ではない"
    return f"指数は高値圏で、該当率は{DIV_LOOKBACK}日ピーク（{d['peak']:.1f}%）の{ratio:.0f}%を維持（歩調は揃っている）"


# --------------------------------------------------------------------------------------
# 業種別RS
# --------------------------------------------------------------------------------------
def industry_table(core: dict[str, Any], industry_of: pd.Series, sector_of: pd.Series, cfg: dict[str, Any], display: int) -> dict[str, Any]:
    """業種ごとの『RSレーティング平均』を日次で出し、順位・変化・推移を返す。"""
    rs, elig, tt, close, hi52 = core["rs"], core["eligible"], core["tt"], core["close"], core["hi52"]
    cols = list(rs.columns)
    ind = industry_of.reindex(cols)
    valid = ind.notna() & (ind != "")
    names = sorted(ind[valid].unique().tolist())
    if not names:
        return {"dates": [], "rows": []}
    code = {n: i for i, n in enumerate(names)}
    onehot = np.zeros((len(cols), len(names)))
    for j, v in enumerate(ind.tolist()):
        if isinstance(v, str) and v in code:
            onehot[j, code[v]] = 1.0

    w = min(len(rs), int(display) + 30)
    rs_w = rs.iloc[-w:].fillna(0.0).to_numpy()
    el_w = elig.iloc[-w:].to_numpy(dtype=float)
    tt_w = tt.iloc[-w:].to_numpy(dtype=float)
    cnt = el_w @ onehot
    avg = np.where(cnt >= int(cfg["min_industry_members"]), (rs_w @ onehot) / np.where(cnt == 0, 1, cnt), np.nan)
    rank = pd.DataFrame(avg).rank(axis=1, ascending=False, method="min").to_numpy()

    last = w - 1
    near_hi = (core["close"] >= hi52 * NEAR_HIGH) & elig
    nh_last = near_hi.iloc[-1].to_numpy(dtype=float) @ onehot
    tt_last = tt_w[-1] @ onehot
    perf20 = (close.iloc[-1] / close.iloc[-21] - 1.0) * 100.0 if len(close) > 21 else pd.Series(np.nan, index=cols)
    perf20 = perf20.where(elig.iloc[-1])

    dates = [str(d) for d in rs.index[-w:]]
    pick = [last - 5 * k for k in range(HIST_WEEKS - 1, -1, -1) if last - 5 * k >= 0]
    rows = []
    for name, j in code.items():
        if np.isnan(avg[last, j]):
            continue
        members = int(cnt[last, j])
        r_now = rank[last, j]

        def delta(back: int) -> int | None:
            if last - back < 0 or np.isnan(rank[last - back, j]):
                return None
            return int(rank[last - back, j] - r_now)  # 正＝順位が上がった

        mem_mask = (ind == name) & elig.iloc[-1]
        top = rs.iloc[-1][mem_mask].sort_values(ascending=False).head(6)
        sector = sector_of.reindex(cols)[ind == name].dropna()
        sector = sector[sector != ""]
        rows.append(
            {
                "name": name,
                "sector": sector.mode().iloc[0] if len(sector) else "",
                "members": members,
                "rs": round(float(avg[last, j]), 1),
                "rank": int(r_now),
                "d5": delta(5),
                "d20": delta(20),
                "tt_rate": round(float(tt_last[j] / members * 100.0), 1),
                "nh_rate": round(float(nh_last[j] / members * 100.0), 1),
                "perf20": round(float(perf20[mem_mask].median()), 1) if mem_mask.any() else None,
                "top": [[t, round(float(v), 0), bool(tt.iloc[-1][t])] for t, v in top.items()],
                "hist": [None if np.isnan(rank[i, j]) else int(rank[i, j]) for i in pick],
                "rs_hist": [None if np.isnan(avg[i, j]) else round(float(avg[i, j]), 1) for i in pick],
            }
        )
    rows.sort(key=lambda r: r["rank"])
    return {"dates": [dates[i] for i in pick], "rows": rows, "ranked": int(np.sum(~np.isnan(avg[last])))}


# --------------------------------------------------------------------------------------
# 出力
# --------------------------------------------------------------------------------------
def sanitize(obj: Any) -> Any:
    """JSONに書けない値（NaN・無限大）を None に置き換える。1つの異常値で集計全体が失敗しないための最後の砦。"""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


def clean_name(name: str) -> str:
    n = (name or "").strip()
    for tail in (" - Common Stock", " Common Stock", " - Class A Common Stock", " Class A Common Stock", " - Ordinary Shares", " Ordinary Shares", " - American Depositary Shares", " American Depositary Shares"):
        if n.endswith(tail):
            n = n[: -len(tail)]
            break
    return n[:44]


def build_payload(
    frames: dict[str, pd.DataFrame],
    index_close: pd.Series,
    info: pd.DataFrame,
    cfg: dict[str, Any],
    meta: dict[str, Any],
    now_iso: str,
) -> dict[str, Any]:
    """info: index=ティッカー, columns=name/sector/industry。"""
    core = compute_core(frames["close"], frames["high"], frames["low"], frames["volume"], cfg)
    cs = count_series(core)
    idx = index_close.reindex(cs.index).ffill()
    dv = divergence(idx, cs["pct"], cfg)
    disp = int(cfg["display_sessions"])
    tail = cs.index[-disp:]

    t = len(cs) - 1
    last_date = str(cs.index[t])
    tt_np = core["tt"].to_numpy()
    streak = tt_np[-1].astype(int)
    cur = tt_np[-1].copy()
    for i in range(2, min(len(tt_np), 130) + 1):
        cur = cur & tt_np[-i]
        streak += cur.astype(int)

    cols = list(core["tt"].columns)
    close_last = core["close"].iloc[-1]
    hi_last = core["hi52"].iloc[-1]
    ma50_last = core["ma50"].iloc[-1]
    perf20 = (core["close"].iloc[-1] / core["close"].iloc[-21] - 1.0) * 100.0 if len(core["close"]) > 21 else pd.Series(np.nan, index=cols)
    rs_last = core["rs"].iloc[-1]
    stocks = []
    for j in np.flatnonzero(tt_np[-1]):
        sym = cols[j]
        row = info.loc[sym] if sym in info.index else None
        stocks.append(
            [
                sym,
                clean_name(row["name"]) if row is not None else "",
                (row["industry"] if row is not None else "") or "",
                round(float(rs_last.iloc[j]), 0),
                round(float(close_last.iloc[j]), 2),
                round(float((close_last.iloc[j] / hi_last.iloc[j] - 1.0) * 100.0), 1),
                round(float((close_last.iloc[j] / ma50_last.iloc[j] - 1.0) * 100.0), 1),
                None if np.isnan(perf20.iloc[j]) else round(float(perf20.iloc[j]), 1),
                int(streak[j]),
            ]
        )
    stocks.sort(key=lambda s: (-s[3], s[0]))

    def at(back: int, col: str) -> float | None:
        if t - back < 0 or np.isnan(cs[col].iloc[t - back]):
            return None
        return float(cs[col].iloc[t - back])

    pct_now = float(cs["pct"].iloc[t])
    pct20 = at(20, "pct")
    cnt20 = at(20, "count")
    d_now = dv.iloc[t]
    entries = int((tt_np[-1] & ~tt_np[-2]).sum()) if len(tt_np) > 1 else 0
    exits = int((~tt_np[-1] & tt_np[-2]).sum()) if len(tt_np) > 1 else 0
    idx_now = float(idx.iloc[t])

    ind = industry_table(core, info["industry"], info["sector"], cfg, disp) if len(info) else {"dates": [], "rows": []}

    def num(x: Any, d: int = 2) -> float | None:
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)

    return sanitize({
        "schema": 1,
        "generated_at": now_iso,
        "asof": last_date,
        "meta": {**meta, "eligible_today": int(cs["eligible"].iloc[t])},
        "params": {k: cfg[k] for k in ("index_symbol", "min_price", "min_dollar_volume", "rs_min", "ma_trend_days", "min_industry_members", "div_index_near", "div_breadth_drop")},
        "fixed": dict(FIXED),
        "series": {
            "dates": [str(d) for d in tail],
            "count": [int(x) if not np.isnan(x) else None for x in cs.loc[tail, "count"]],
            "eligible": [int(x) if not np.isnan(x) else None for x in cs.loc[tail, "eligible"]],
            "pct": [num(x) for x in cs.loc[tail, "pct"]],
            "index": [num(x) for x in idx.loc[tail]],
            "div": [int(x) for x in dv.loc[tail, "on"]],
        },
        "summary": {
            "count": int(cs["count"].iloc[t]),
            "eligible": int(cs["eligible"].iloc[t]),
            "pct": num(pct_now, 1),
            "count_20d_ago": None if cnt20 is None else int(cnt20),
            "pct_20d_ago": num(pct20, 1),
            "entries": entries,
            "exits": exits,
            "index_off_high_pct": num((idx_now / d_now["idx_high"] - 1.0) * 100.0, 1) if not np.isnan(d_now["idx_high"]) else None,
            "divergence": {"on": bool(d_now["on"]), "near": bool(d_now["near"]), "weak": bool(d_now["weak"]), "reason": divergence_reason(idx_now, d_now, pct_now)},
        },
        "stocks": stocks,
        "industries": ind,
    })
