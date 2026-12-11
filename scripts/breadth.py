"""全米国株の新高値・新安値（NH-NL）・RSレーティング・業種別RS・指数との乖離を計算する。

ネットワークは使わない。入力は「日付 × ティッカー」の表（終値・高値・安値・出来高。分割調整済み）。

NH-NL
  新高値 ＝ その日の高値が、直近252営業日（52週）の高値以上になった銘柄
  新安値 ＝ その日の安値が、直近252営業日（52週）の安値以下になった銘柄
  NH-NL  ＝ 新高値の数 − 新安値の数（10日単純平均もあわせて出す）
  数えるのは「母集団」（株価と売買代金の条件を満たし、252営業日ぶんの値動きがある銘柄）だけ。

RSレーティング（IBD式の近似。業種別RSと一覧の並び順に使う）
  過去63・126・189・252営業日の騰落率を 40%・20%・20%・20% で加重した値を、
  母集団の中で順位づけし、1〜99にしたもの。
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
    "min_industry_members": 5,
    "div_index_near": 0.03,
    "div_breadth_drop": 0.25,
    "chunk_size": 250,
    "time_budget_sec": 480,
}
# 旧版（トレンドテンプレート）の項目。config.json に残っていても無視する
DEPRECATED = ("rs_min", "ma_trend_days")

# 条件の中に直接書かれている数字
YEAR_N = 252  # 52週
RS_N = (63, 126, 189, 252)
RS_W = (0.4, 0.2, 0.2, 0.2)
DV_N = 50  # 売買代金・出来高の平均日数
NHNL_MA = 10  # NH-NLの平均日数
DIV_LOOKBACK = 60  # 乖離判定で「高値」「ピーク」を見る営業日数
NEAR_HIGH = 0.98  # 「高値圏」＝52週高値の98%以上
HIST_WEEKS = 26  # 業種の順位推移（週）
LIST_MAX = {"highs": 400, "lows": 200}  # 一覧に載せる最大銘柄数
HELD_RATIO = 0.95  # 最終日に値が入っていた銘柄数が、直近の通常日の何割を下回ったら「取得元の反映待ち」とみなすか
HELD_LOOKBACK = 5  # 通常日の銘柄数を、最終日の前の何営業日の中央値で決めるか
FLOW_WINDOWS = (5, 20, 60)  # 資金の向きを見る期間（営業日）＝1週・1か月・3か月
TRAIL_POINTS = 5  # 軌跡に使う点の数（1週間おき。いまと4週前まで）
RS_CENTER = 50.0  # 4象限の縦線。RSレーティングは母集団の順位なので、50＝市場平均

FIXED = {
    "YEAR_N": YEAR_N,
    "DV_N": DV_N,
    "NHNL_MA": NHNL_MA,
    "DIV_LOOKBACK": DIV_LOOKBACK,
    "NEAR_HIGH_PCT": int(round((1 - NEAR_HIGH) * 100)),
    "FLOW_WINDOWS": list(FLOW_WINDOWS),
    "RS_CENTER": RS_CENTER,
}


def merge_cfg(override: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    for key, value in (override or {}).items():
        if key in DEPRECATED:
            continue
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
    「real」は、その日に実際の値があったか（埋めた日はFalse）。埋めた日を新高値・新安値に数えないために使う。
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
        if field == "close":
            out["real"] = frame.notna()
        if field == "volume":
            frame = frame.fillna(0.0)
        else:
            frame = frame.ffill(limit=gap_limit)
        out[field] = frame
    return out


def incomplete_last_day(real: pd.DataFrame, min_ratio: float = HELD_RATIO, lookback: int = HELD_LOOKBACK) -> dict[str, Any] | None:
    """最終日の株価が、取得元にまだ出そろっていないかを調べる。

    引けの直後は、取得元（Yahoo!）がすべての銘柄の最終日の値を入れ終えていないことがある。そのまま数えると
    新高値・新安値が実際より少なく出る。最終日に実際の値があった銘柄数が、直前の数営業日の中央値の
    min_ratio（95%）に満たなければ、その日は使わない。返り値は None（問題なし）か、使わない日の情報。
    """
    if len(real) < lookback + 2:
        return None
    have = int(real.iloc[-1].sum())
    expected = int(real.iloc[-lookback - 1 : -1].sum(axis=1).median())
    if expected <= 0 or have >= expected * min_ratio:
        return None
    return {"date": str(real.index[-1]), "have": have, "expected": expected, "ratio": round(have / expected, 4)}


# --------------------------------------------------------------------------------------
# 新高値・新安値とRS
# --------------------------------------------------------------------------------------
def compute_core(
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    vol: pd.DataFrame,
    cfg: dict[str, Any],
    real: pd.DataFrame | None = None,
) -> dict[str, Any]:
    c = close.astype("float64")
    c = c.where(c > 0)  # 0以下の株価（データ異常）は欠損として扱う
    h = high.astype("float64")
    lo = low.astype("float64")
    v = vol.astype("float64")
    hi52 = h.rolling(YEAR_N).max()
    lo52 = lo.rolling(YEAR_N).min()
    dollar_vol = (c * v).rolling(DV_N).mean()

    score = None
    for n, w in zip(RS_N, RS_W):
        part = (c / c.shift(n) - 1.0) * w
        score = part if score is None else score + part

    ok_hist, ok_price, ok_dv = score.notna(), c >= float(cfg["min_price"]), dollar_vol >= float(cfg["min_dollar_volume"])
    eligible = ok_price & ok_dv & ok_hist
    pct_rank = score.where(eligible).rank(axis=1, pct=True)
    rs = 1.0 + pct_rank * 98.0  # 1〜99

    nh = eligible & (h >= hi52)
    nl = eligible & (lo <= lo52)
    if real is not None:  # 取引のなかった日（前日値で埋めた日）は数えない
        nh, nl = nh & real, nl & real
    vol_avg = v.shift(1).rolling(DV_N).mean()  # 当日を含まない直近50日の平均出来高

    # 資金の向き（チャイキン・マネーフローの考え方）。終値が日中の値幅の上寄りで引けた日は買い、下寄りは売りとみなし、
    # その日の売買代金を +1〜−1 の係数で配分する。高値＝安値の日は0。売買のない日は売買代金0なので影響しない
    spread = h - lo
    mfm = (((c - lo) - (h - c)) / spread.where(spread > 0)).fillna(0.0).clip(-1.0, 1.0)
    dv_day = (c * v).fillna(0.0)
    mf_dv = (mfm * dv_day).where(eligible, 0.0)
    dv_el = dv_day.where(eligible, 0.0)

    # 母集団の内訳（最終日）。履歴 → 株価 → 売買代金 の順に除外した数
    funnel = {
        "all": int(len(c.columns)),
        "short_history": int((~ok_hist.iloc[-1]).sum()),
        "low_price": int((ok_hist & ~ok_price).iloc[-1].sum()),
        "low_dollar_volume": int((ok_hist & ok_price & ~ok_dv).iloc[-1].sum()),
        "eligible": int(eligible.iloc[-1].sum()),
    }
    return {
        "close": c, "hi52": hi52, "rs": rs, "eligible": eligible, "nh": nh, "nl": nl,
        "vol_ratio": v / vol_avg.where(vol_avg > 0), "mf_dv": mf_dv, "dv_el": dv_el, "funnel": funnel,
    }


def count_series(core: dict[str, Any]) -> pd.DataFrame:
    nh_n = core["nh"].sum(axis=1).astype(float)
    nl_n = core["nl"].sum(axis=1).astype(float)
    el_n = core["eligible"].sum(axis=1).astype(float)
    net = (nh_n - nl_n).where(el_n > 0)
    return pd.DataFrame(
        {
            "nh": nh_n.where(el_n > 0),
            "nl": nl_n.where(el_n > 0),
            "net": net,
            "net10": net.rolling(NHNL_MA, min_periods=NHNL_MA).mean(),
            "cum": net.fillna(0.0).cumsum(),  # 累積NH-NL（ハイロー・ライン）
            "eligible": el_n,
        }
    )


# --------------------------------------------------------------------------------------
# 指数との乖離
# --------------------------------------------------------------------------------------
def divergence(index_close: pd.Series, net10: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    """乖離の日次判定。

    警戒 ＝ 指数が直近60営業日の高値から div_index_near 以内（高値圏）
          かつ NH-NLの10日平均が、直近60営業日のピークの (1 - div_breadth_drop) 以下まで低下
          （ピークが0以下のときは、10日平均が0以下であること）
    """
    n = DIV_LOOKBACK
    idx_high = index_close.rolling(n, min_periods=n).max()
    near = index_close >= idx_high * (1.0 - float(cfg["div_index_near"]))
    peak = net10.rolling(n, min_periods=n).max()
    weak = net10 <= peak.clip(lower=0.0) * (1.0 - float(cfg["div_breadth_drop"]))
    valid = idx_high.notna() & peak.notna() & net10.notna()
    on = (near & weak & valid).astype(int)
    return pd.DataFrame({"on": on, "near": near.astype(int), "weak": (weak & valid).astype(int), "idx_high": idx_high, "peak": peak})


def divergence_reason(idx_close: float, d: pd.Series, net10_now: float) -> str:
    if np.isnan(d["idx_high"]) or np.isnan(d["peak"]) or np.isnan(net10_now):
        return "判定に必要な期間のデータがまだない"
    off = (idx_close / d["idx_high"] - 1.0) * 100.0
    peak = d["peak"]
    if d["on"]:
        if peak > 0 and net10_now > 0:
            tail = f"新高値−新安値の10日平均は、{DIV_LOOKBACK}日ピーク（{peak:+.0f}）の{net10_now / peak * 100:.0f}%（{net10_now:+.0f}）まで低下"
        elif peak > 0:
            tail = f"新高値−新安値の10日平均は、{DIV_LOOKBACK}日ピーク（{peak:+.0f}）から{net10_now:+.0f}とマイナスまで低下"
        else:
            tail = f"新高値−新安値の10日平均は{net10_now:+.0f}にとどまる（{DIV_LOOKBACK}日ピークも{peak:+.0f}）"
        return f"指数は直近{DIV_LOOKBACK}日高値の{off:+.1f}%と高値圏なのに、{tail}"
    if not d["near"]:
        return f"指数が直近{DIV_LOOKBACK}日高値の{off:+.1f}%で、高値圏ではない"
    return f"指数は高値圏で、新高値−新安値の10日平均は{net10_now:+.0f}（{DIV_LOOKBACK}日ピーク{peak:+.0f}）と、歩調は揃っている"


# --------------------------------------------------------------------------------------
# 業種別RS
# --------------------------------------------------------------------------------------
def industry_table(
    core: dict[str, Any],
    industry_of: pd.Series,
    sector_of: pd.Series,
    cfg: dict[str, Any],
    display: int,
    en_of: pd.Series | None = None,
) -> dict[str, Any]:
    """業種ごとの『RSレーティング平均』を日次で出し、順位・変化・推移を返す。"""
    rs, elig, nh, nl, close, hi52 = core["rs"], core["eligible"], core["nh"], core["nl"], core["close"], core["hi52"]
    cols = list(rs.columns)
    ind = industry_of.reindex(cols)
    valid = ind.notna() & (ind != "")
    names = sorted(ind[valid].unique().tolist())
    if not names:
        return {"dates": [], "rows": [], "ranked": 0}
    code = {n: i for i, n in enumerate(names)}
    onehot = np.zeros((len(cols), len(names)))
    for j, v in enumerate(ind.tolist()):
        if isinstance(v, str) and v in code:
            onehot[j, code[v]] = 1.0

    w = min(len(rs), int(display) + 30)
    rs_w = rs.iloc[-w:].fillna(0.0).to_numpy()
    el_w = elig.iloc[-w:].to_numpy(dtype=float)
    cnt = el_w @ onehot
    avg = np.where(cnt >= int(cfg["min_industry_members"]), (rs_w @ onehot) / np.where(cnt == 0, 1, cnt), np.nan)
    rank = pd.DataFrame(avg).rank(axis=1, ascending=False, method="min").to_numpy()

    last = w - 1
    near_hi = (close >= hi52 * NEAR_HIGH) & elig
    near_last = near_hi.iloc[-1].to_numpy(dtype=float) @ onehot
    nh_last = nh.iloc[-1].to_numpy(dtype=float) @ onehot
    nl_last = nl.iloc[-1].to_numpy(dtype=float) @ onehot
    perf20 = (close.iloc[-1] / close.iloc[-21] - 1.0) * 100.0 if len(close) > 21 else pd.Series(np.nan, index=cols)
    perf20 = perf20.where(elig.iloc[-1])
    sector_s = sector_of.reindex(cols)
    en_s = en_of.reindex(cols) if en_of is not None else None

    dates = [str(d) for d in rs.index[-w:]]
    pick = [last - 5 * k for k in range(HIST_WEEKS - 1, -1, -1) if last - 5 * k >= 0]
    trail_idx = pick[-TRAIL_POINTS:]

    # 資金の向き：業種ごと・日ごとの「符号つき売買代金」と「売買代金」を累積しておき、期間の差で割る
    mf_w = core["mf_dv"].iloc[-w:].to_numpy()
    dv_w = core["dv_el"].iloc[-w:].to_numpy()
    cum_mf = np.vstack([np.zeros(len(names)), np.cumsum(mf_w @ onehot, axis=0)])
    cum_dv = np.vstack([np.zeros(len(names)), np.cumsum(dv_w @ onehot, axis=0)])
    cum_mf_all = np.concatenate([[0.0], np.cumsum(mf_w.sum(axis=1))])
    cum_dv_all = np.concatenate([[0.0], np.cumsum(dv_w.sum(axis=1))])

    def flow_at(i: int, win: int) -> np.ndarray:
        if i + 1 - win < 0:
            return np.full(len(names), np.nan)
        num = cum_mf[i + 1] - cum_mf[i + 1 - win]
        den = cum_dv[i + 1] - cum_dv[i + 1 - win]
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    def market_flow(win: int) -> float | None:
        den = cum_dv_all[last + 1] - cum_dv_all[last + 1 - win]
        return round(float((cum_mf_all[last + 1] - cum_mf_all[last + 1 - win]) / den), 3) if last + 1 - win >= 0 and den > 0 else None

    flow_last = {win: flow_at(last, win) for win in FLOW_WINDOWS}
    flow_trail = {win: [flow_at(i, win) for i in trail_idx] for win in FLOW_WINDOWS}
    # 資金が広く入っているか：業種の中で、その期間に資金流入（正）だった銘柄の割合
    pos_share = {}
    for win in FLOW_WINDOWS:
        num = core["mf_dv"].iloc[-win:].sum().to_numpy()
        den = core["dv_el"].iloc[-win:].sum().to_numpy()
        pos = ((den > 0) & (num > 0) & elig.iloc[-1].to_numpy()).astype(float)
        pos_share[win] = pos @ onehot

    def rnd(x: float, d: int = 3) -> float | None:
        return None if x is None or np.isnan(x) else round(float(x), d)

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
        sector = sector_s[ind == name].dropna()
        sector = sector[sector != ""]
        en = en_s[ind == name].dropna() if en_s is not None else pd.Series(dtype=object)
        rows.append(
            {
                "name": name,
                "name_en": en.mode().iloc[0] if len(en) else "",
                "sector": sector.mode().iloc[0] if len(sector) else "",
                "members": members,
                "rs": round(float(avg[last, j]), 1),
                "rank": int(r_now),
                "d5": delta(5),
                "d20": delta(20),
                "nh": int(nh_last[j]),
                "nl": int(nl_last[j]),
                "near_rate": round(float(near_last[j] / members * 100.0), 1),
                "perf20": round(float(perf20[mem_mask].median()), 1) if mem_mask.any() else None,
                "top": [[t, round(float(v), 0), bool(nh.iloc[-1][t])] for t, v in top.items()],
                "hist": [None if np.isnan(rank[i, j]) else int(rank[i, j]) for i in pick],
                "rs_hist": [None if np.isnan(avg[i, j]) else round(float(avg[i, j]), 1) for i in pick],
                "flow": {str(win): rnd(flow_last[win][j]) for win in FLOW_WINDOWS},
                "flow_pos": {str(win): round(float(pos_share[win][j] / members * 100.0), 0) for win in FLOW_WINDOWS},
                "rs_trail": [rnd(avg[i, j], 1) for i in trail_idx],
                "flow_trail": {str(win): [rnd(a[j]) for a in flow_trail[win]] for win in FLOW_WINDOWS},
            }
        )
    rows.sort(key=lambda r: r["rank"])
    return {
        "dates": [dates[i] for i in pick],
        "rows": rows,
        "ranked": int(np.sum(~np.isnan(avg[last]))),
        "windows": list(FLOW_WINDOWS),
        "trail_dates": [dates[i] for i in trail_idx],
        "market_flow": {str(win): market_flow(win) for win in FLOW_WINDOWS},
    }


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


def _stock_rows(core: dict[str, Any], mask: pd.Series, info: pd.DataFrame, limit: int, strongest_first: bool) -> list[list[Any]]:
    """新高値（または新安値）の銘柄一覧。[ティッカー, 銘柄名, 業種, RS, 終値, 当日騰落%, 出来高比, 20日騰落%]"""
    close = core["close"]
    cols = list(close.columns)
    last = close.iloc[-1]
    prev = close.iloc[-2] if len(close) > 1 else last
    c20 = close.iloc[-21] if len(close) > 21 else last
    rs_last = core["rs"].iloc[-1]
    vr_last = core["vol_ratio"].iloc[-1]
    rows = []
    for j in np.flatnonzero(mask.to_numpy()):
        sym = cols[j]
        row = info.loc[sym] if sym in info.index else None
        rows.append(
            [
                sym,
                clean_name(row["name"]) if row is not None else "",
                (row["industry"] if row is not None else "") or "",
                round(float(rs_last.iloc[j]), 0),
                round(float(last.iloc[j]), 2),
                round(float((last.iloc[j] / prev.iloc[j] - 1.0) * 100.0), 1),
                round(float(vr_last.iloc[j]), 2),
                round(float((last.iloc[j] / c20.iloc[j] - 1.0) * 100.0), 1),
            ]
        )
    rows.sort(key=lambda s: ((-s[3] if strongest_first else s[3]), s[0]))
    return rows[:limit]


def build_payload(
    frames: dict[str, pd.DataFrame],
    index_close: pd.Series,
    info: pd.DataFrame,
    cfg: dict[str, Any],
    meta: dict[str, Any],
    now_iso: str,
) -> dict[str, Any]:
    """info: index=ティッカー, columns=name/sector/industry（業種・セクターは表示用の名前）。industry_en があれば原語も出す。"""
    core = compute_core(frames["close"], frames["high"], frames["low"], frames["volume"], cfg, frames.get("real"))
    cs = count_series(core)
    idx = index_close.reindex(cs.index).ffill()
    dv = divergence(idx, cs["net10"], cfg)
    disp = int(cfg["display_sessions"])
    tail = cs.index[-disp:]
    cum = cs["cum"] - float(cs["cum"].loc[tail[0]])  # 表示の先頭を0にそろえる（累積は相対的な動きだけが意味を持つ）
    t = len(cs) - 1

    def num(x: Any, d: int = 2) -> float | None:
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)

    def at(back: int, col: str) -> float | None:
        if t - back < 0 or np.isnan(cs[col].iloc[t - back]):
            return None
        return float(cs[col].iloc[t - back])

    d_now = dv.iloc[t]
    idx_now = float(idx.iloc[t])
    net10_now = float(cs["net10"].iloc[t]) if not np.isnan(cs["net10"].iloc[t]) else float("nan")
    highs = _stock_rows(core, core["nh"].iloc[-1], info, LIST_MAX["highs"], True)
    lows = _stock_rows(core, core["nl"].iloc[-1], info, LIST_MAX["lows"], False)
    en_of = info["industry_en"] if "industry_en" in info.columns else None
    ind = industry_table(core, info["industry"], info["sector"], cfg, disp, en_of) if len(info) else {"dates": [], "rows": [], "ranked": 0}

    def ints(col: str) -> list[int | None]:
        return [None if np.isnan(x) else int(x) for x in cs.loc[tail, col]]

    return sanitize(
        {
            "schema": 2,
            "generated_at": now_iso,
            "asof": str(cs.index[t]),
            "meta": {**meta, "eligible_today": int(cs["eligible"].iloc[t]), "funnel": core["funnel"]},
            "params": {k: cfg[k] for k in ("index_symbol", "min_price", "min_dollar_volume", "min_industry_members", "div_index_near", "div_breadth_drop")},
            "fixed": dict(FIXED),
            "series": {
                "dates": [str(d) for d in tail],
                "nh": ints("nh"),
                "nl": ints("nl"),
                "net": ints("net"),
                "net10": [num(x, 1) for x in cs.loc[tail, "net10"]],
                "cum": [int(round(x)) for x in cum.loc[tail]],
                "eligible": ints("eligible"),
                "index": [num(x) for x in idx.loc[tail]],
                "div": [int(x) for x in dv.loc[tail, "on"]],
            },
            "summary": {
                "nh": int(cs["nh"].iloc[t]),
                "nl": int(cs["nl"].iloc[t]),
                "net": int(cs["net"].iloc[t]),
                "net10": num(net10_now, 1),
                "net10_20d_ago": num(at(20, "net10"), 1),
                "eligible": int(cs["eligible"].iloc[t]),
                "index_off_high_pct": num((idx_now / d_now["idx_high"] - 1.0) * 100.0, 1) if not np.isnan(d_now["idx_high"]) else None,
                "divergence": {"on": bool(d_now["on"]), "near": bool(d_now["near"]), "weak": bool(d_now["weak"]), "reason": divergence_reason(idx_now, d_now, net10_now)},
            },
            "highs": highs,
            "lows": lows,
            "industries": ind,
        }
    )
