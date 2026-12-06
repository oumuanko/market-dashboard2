"""IBD式の分配日(DD)・ストール・フォロースルー日(FTD)の判定。

入力は日足のDataFrame（列: date, open, high, low, close, volume。古い順）。
しきい値は config.json の rules で変更できる。判定は終値ベースの暫定ルール。
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RULES: dict[str, Any] = {
    "dd": {"min_decline_pct": 0.2, "window_sessions": 25, "remove_gain_pct": 5.0},
    "stall": {"max_gain_pct": 0.4},
    "rally": {"min_correction_pct": 5.0},
    "ftd": {"min_gain_pct": 1.25, "earliest_day": 4, "latest_day": None},
    "signal": {
        "blue_max_dd": 4,
        "yellow_from_dd": 5,
        "red_from_dd": 7,
        "stall_counts_as_dd": False,
        "ma_fast": 21,
        "ma_mid": 50,
        "ma_slow": 200,
        "blue_requires_above_mid": True,
    },
}

LABELS = {
    "blue": "青｜買い向かえる環境",
    "yellow": "黄｜警戒・選別",
    "red": "赤｜買いを控える",
}


def merge_rules(override: dict[str, Any] | None = None) -> dict[str, Any]:
    rules = copy.deepcopy(DEFAULT_RULES)
    for section, values in (override or {}).items():
        if section in rules and isinstance(values, dict):
            rules[section].update(values)
        else:
            rules[section] = values
    return rules


def _alive(close: np.ndarray, j: int, t: int, remove_gain_pct: float | None) -> bool:
    """j日のDD/ストールが t日時点で有効か（j日の終値から remove_gain_pct 上昇していなければ有効）。"""
    if remove_gain_pct is None or j >= t:
        return True
    return bool(close[j + 1 : t + 1].max() < close[j] * (1.0 + remove_gain_pct / 100.0))


def _active_counts(flag: np.ndarray, close: np.ndarray, window: int, remove_gain_pct: float | None) -> np.ndarray:
    n = len(close)
    idx = np.flatnonzero(flag)
    out = np.zeros(n, dtype=int)
    for t in range(n):
        lo = t - window + 1
        out[t] = sum(1 for j in idx[(idx >= lo) & (idx <= t)] if _alive(close, int(j), t, remove_gain_pct))
    return out


def _signal(phase: str, eff_dd: int, close: float, sma_mid: float, sig: dict[str, Any]) -> str:
    if phase == "correction":
        return "red"
    if eff_dd >= sig["red_from_dd"]:
        return "red"
    below_mid = (not np.isnan(sma_mid)) and close < sma_mid
    if eff_dd >= sig["yellow_from_dd"] or (sig["blue_requires_above_mid"] and below_mid):
        return "yellow"
    return "blue"


def _num(x: float, digits: int = 2) -> float | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), digits)


def analyze(df: pd.DataFrame, rules: dict[str, Any], display_sessions: int = 260) -> dict[str, Any]:
    d = df.reset_index(drop=True)
    n = len(d)
    if n < 60:
        raise ValueError(f"データが少なすぎる（{n}本）")

    close = d["close"].to_numpy(float)
    high = d["high"].to_numpy(float)
    low = d["low"].to_numpy(float)
    vol = d["volume"].to_numpy(float)
    dates = d["date"].tolist()

    ddr, strr, rly, ftr, sig = rules["dd"], rules["stall"], rules["rally"], rules["ftd"], rules["signal"]
    window = int(ddr["window_sessions"])
    remove_pct = ddr["remove_gain_pct"]

    pct = np.full(n, np.nan)
    pct[1:] = (close[1:] / close[:-1] - 1.0) * 100.0
    vol_up = np.zeros(n, dtype=bool)
    vol_up[1:] = vol[1:] > vol[:-1]

    with np.errstate(invalid="ignore"):
        dd_flag = (pct <= -float(ddr["min_decline_pct"])) & vol_up
        rng = high - low
        pos = np.where(rng > 0, (close - low) / np.where(rng > 0, rng, 1.0), 0.5)
        st_flag = (pct >= 0) & (pct < float(strr["max_gain_pct"])) & vol_up & (pos < 0.5)

    s = pd.Series(close)
    ema_fast = s.ewm(span=int(sig["ma_fast"]), adjust=False).mean().to_numpy()
    sma_mid = s.rolling(int(sig["ma_mid"])).mean().to_numpy()
    sma_slow = s.rolling(int(sig["ma_slow"])).mean().to_numpy()

    # --- 調整局面 → 反発試行 → FTD の状態遷移 ---
    phase = "uptrend"
    peak = close[0]
    low_close = None
    day1 = None
    ftd_low = None
    last_ftd: dict[str, Any] | None = None
    corr_pct = float(rly["min_correction_pct"])
    earliest = int(ftr["earliest_day"])
    latest = ftr["latest_day"]

    phases: list[str] = []
    attempt = np.zeros(n, dtype=int)
    ftd_flag = np.zeros(n, dtype=bool)
    events: list[dict[str, Any]] = []

    def ev(t: int, kind: str, detail: str) -> None:
        events.append({"date": dates[t], "type": kind, "detail": detail})

    for t in range(n):
        c = close[t]
        if phase == "uptrend":
            if ftd_low is not None and c < ftd_low:
                ev(t, "ftd_failed", "FTD後に反発の起点を割り込み、FTDは失敗")
                if last_ftd:
                    last_ftd["valid"] = False
                phase, low_close, day1, ftd_low = "correction", c, None, None
            else:
                peak = max(peak, c)
                if c <= peak * (1.0 - corr_pct / 100.0):
                    ev(t, "correction", f"直近高値から{(1 - c / peak) * 100:.1f}%下落し、調整局面入り")
                    phase, low_close, day1, ftd_low = "correction", c, None, None
        else:
            if c < low_close:
                if day1 is not None:
                    ev(t, "attempt_failed", "反発試行中に安値を割り込み、試行はやり直し")
                low_close, day1 = c, None
            else:
                if day1 is None and t > 0 and c > close[t - 1]:
                    day1 = t
                if day1 is not None:
                    day = t - day1 + 1
                    day_ok = day >= earliest and (latest is None or day <= int(latest))
                    if day_ok and pct[t] >= float(ftr["min_gain_pct"]) and vol_up[t]:
                        ftd_flag[t] = True
                        ev(t, "ftd", f"反発試行{day}日目に+{pct[t]:.2f}%・出来高増でFTD")
                        last_ftd = {"idx": t, "valid": True}
                        phase, ftd_low, peak, day1 = "uptrend", low_close, c, None
        phases.append(phase)
        if phase == "correction" and day1 is not None:
            attempt[t] = t - day1 + 1

    act_dd = _active_counts(dd_flag, close, window, remove_pct)
    act_st = _active_counts(st_flag, close, window, remove_pct)
    eff = act_dd + (act_st if sig["stall_counts_as_dd"] else 0)
    colors = [_signal(phases[t], int(eff[t]), close[t], sma_mid[t], sig) for t in range(n)]

    # --- 最終日時点の有効なDD/ストール ---
    t_last = n - 1
    lo = max(0, t_last - window + 1)

    def alive_list(flag: np.ndarray) -> list[int]:
        return [j for j in range(lo, n) if flag[j] and _alive(close, j, t_last, remove_pct)]

    dd_alive, st_alive = alive_list(dd_flag), alive_list(st_flag)
    dd_alive_set, st_alive_set = set(dd_alive), set(st_alive)

    active = []
    for kind, js in (("dd", dd_alive), ("stall", st_alive)):
        for j in js:
            active.append(
                {
                    "kind": kind,
                    "date": dates[j],
                    "pct": _num(pct[j]),
                    "vol_vs_prev_pct": _num((vol[j] / vol[j - 1] - 1.0) * 100.0, 1),
                    "sessions_left": int(j + window - 1 - t_last),
                    "remove_above": _num(close[j] * (1.0 + remove_pct / 100.0)) if remove_pct is not None else None,
                }
            )
    active.sort(key=lambda a: a["date"], reverse=True)

    # --- 最終日のサマリー ---
    color = colors[t_last]
    ph = phases[t_last]
    below_mid = (not np.isnan(sma_mid[t_last])) and close[t_last] < sma_mid[t_last]
    ftd_info = None
    if last_ftd:
        i = last_ftd["idx"]
        ftd_info = {
            "date": dates[i],
            "sessions_ago": int(t_last - i),
            "gain_pct": _num(pct[i]),
            "valid": bool(last_ftd["valid"]),
        }

    parts: list[str] = []
    if ph == "correction":
        if attempt[t_last] > 0:
            parts.append(f"調整局面。反発試行{int(attempt[t_last])}日目（FTD待ち）")
        else:
            parts.append("調整局面。底打ちの反発（試行1日目）待ち")
    else:
        if ftd_info and ftd_info["valid"]:
            parts.append(f"FTD確認済み（{ftd_info['date'][5:].replace('-', '/')}）")
        else:
            parts.append("上昇相場")
        if eff[t_last] >= sig["red_from_dd"]:
            parts.append(f"分配日が{int(eff[t_last])}本まで溜まっている")
        elif eff[t_last] >= sig["yellow_from_dd"]:
            parts.append(f"分配日が{int(eff[t_last])}本で警戒水準")
        else:
            parts.append(f"分配日{int(eff[t_last])}本")
        if below_mid:
            parts.append(f"{int(sig['ma_mid'])}日線を割っている")
        elif not np.isnan(sma_mid[t_last]):
            parts.append(f"{int(sig['ma_mid'])}日線の上")

    year_high = float(close[max(0, n - 252) :].max())
    summary = {
        "date": dates[t_last],
        "close": _num(close[t_last]),
        "pct": _num(pct[t_last]),
        "color": color,
        "label": LABELS[color],
        "reason": "・".join(parts),
        "phase": ph,
        "rally_attempt_day": int(attempt[t_last]),
        "dd_count": int(act_dd[t_last]),
        "stall_count": int(act_st[t_last]),
        "effective_count": int(eff[t_last]),
        "last_ftd": ftd_info,
        "off_high_pct": _num((1.0 - close[t_last] / year_high) * 100.0, 1),
        "ema_fast": _num(ema_fast[t_last]),
        "sma_mid": _num(sma_mid[t_last]),
        "sma_slow": _num(sma_slow[t_last]),
    }

    start = max(0, n - int(display_sessions))
    rows = []
    for t in range(start, n):
        rows.append(
            {
                "d": dates[t],
                "o": _num(d["open"].iat[t]),
                "h": _num(high[t]),
                "l": _num(low[t]),
                "c": _num(close[t]),
                "v": int(vol[t]),
                "e": _num(ema_fast[t]),
                "m": _num(sma_mid[t]),
                "s": _num(sma_slow[t]),
                "dd": int(dd_flag[t]),
                "st": int(st_flag[t]),
                "ft": int(ftd_flag[t]),
                "da": int(t in dd_alive_set),
                "sa": int(t in st_alive_set),
                "nd": int(act_dd[t]),
                "ns": int(act_st[t]),
                "col": colors[t][0],
                "ph": phases[t][0],
                "ad": int(attempt[t]),
            }
        )

    return {
        "summary": summary,
        "active": active,
        "events": list(reversed(events))[:8],
        "rows": rows,
    }
