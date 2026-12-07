"""moomoo版「マーケット環境バー」(IBD/オニール式) の判定式を、そのままPythonに移したもの。

設定名は moomoo の式の変数名と同じ（DD_DROP, ROLL_OFF, DD_WARN, DD_FAIL, LOW_N,
FTD_GAIN, FTD_MIN, FTD_MAX, CORR_DEPTH）。式の中に直接書かれている数字
（25日・20日・60日・21EMA・50日線・200日線）は定数として下に置いた。

入力は日足のDataFrame（列: date, open, high, low, close, volume。古い順）。
式にない独自ルール（ストール日など）は入れていない。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RULES: dict[str, Any] = {
    "DD_DROP": 0.002,    # 分配日: 前日比でこの率より大きく下落し、出来高が前日より多い
    "ROLL_OFF": 0.05,    # 分配日の終値から5%上昇したら、その分配日を外す
    "DD_WARN": 3,        # 青の条件: 有効な分配日がこの数以下
    "DD_FAIL": 4,        # 赤の条件・FTD失敗の条件: 分配日がこの数以上
    "LOW_N": 15,         # 反発の起点（調整安値）を探す期間
    "FTD_GAIN": 0.0125,  # FTDの上昇率（1.25%以上）
    "FTD_MIN": 4,        # 安値から数えたFTDの最短日数
    "FTD_MAX": 12,       # 安値から数えたFTDの最長日数
    "CORR_DEPTH": 0.05,  # 直近60日高値からこの幅以上下げた局面でのみFTDを認める
}

# moomoo式の中に直接書かれている数字（DA0〜DA24 / HA0〜HA20 / HHV(H,60) / EMA21・MA50・MA200）
DD_WINDOW = 25
FTD_HOLD = 20
HIGH_N = 60
EMA_N, MA_MID, MA_SLOW = 21, 50, 200

FIXED = {
    "DD_WINDOW": DD_WINDOW,
    "FTD_HOLD": FTD_HOLD,
    "HIGH_N": HIGH_N,
    "EMA": EMA_N,
    "MA_MID": MA_MID,
    "MA_SLOW": MA_SLOW,
}

LABELS = {
    "blue": "青｜確認された上昇",
    "yellow": "黄｜上昇に圧力",
    "red": "赤｜調整局面",
}
NAME = {"b": "青", "y": "黄", "r": "赤"}
FULL = {"b": "blue", "y": "yellow", "r": "red"}


def merge_rules(override: dict[str, Any] | None = None) -> dict[str, Any]:
    rules = dict(DEFAULT_RULES)
    for key, value in (override or {}).items():
        if key not in rules:
            raise ValueError(
                f"config.json の rules に未知の項目「{key}」がある。"
                "古い形式のconfig.jsonが残っている可能性があるので、新しいconfig.jsonに入れ替えること"
            )
        rules[key] = value
    return rules


def _ref(x: np.ndarray, k: int) -> np.ndarray:
    """REF(X,k): k本前の値。足りない先頭はNaN。"""
    out = np.full(len(x), np.nan)
    if k == 0:
        return x.astype(float)
    out[k:] = x[:-k]
    return out


def compute(df: pd.DataFrame, rules: dict[str, Any]) -> dict[str, np.ndarray]:
    """moomoo式の IS_DD / DD_COUNT / IS_FTD / FTD_VALID / 3色判定を全期間ぶん計算する。"""
    r = rules
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    n = len(c)
    cs = pd.Series(c)

    with np.errstate(invalid="ignore"):
        c1, v1 = _ref(c, 1), _ref(v, 1)

        # ---- 分配日（直近25日。終値から ROLL_OFF 上昇した分配日は除外）----
        is_dd = (c < c1 * (1.0 - r["DD_DROP"])) & (v > v1)
        dd_f = is_dd.astype(float)
        dd_count = np.zeros(n, dtype=int)
        for k in range(DD_WINDOW):  # DA0〜DA24
            hhv = cs.rolling(k + 1).max().to_numpy()
            dd_count += (_ref(dd_f, k) == 1.0) & (hhv < _ref(c, k) * (1.0 + r["ROLL_OFF"]))

        # ---- フォロースルー・デー ----
        low_roll = pd.Series(low).rolling(int(r["LOW_N"]), min_periods=1).min().to_numpy()
        new_low = low <= low_roll
        dsl = np.empty(n)  # DAYS_SINCE_LOW（BARSLAST）
        last = -(10**9)
        for i in range(n):
            if new_low[i]:
                last = i
            dsl[i] = i - last
        corr_ok = low_roll <= pd.Series(h).rolling(HIGH_N, min_periods=1).max().to_numpy() * (1.0 - r["CORR_DEPTH"])
        is_ftd = (
            (dsl >= r["FTD_MIN"])
            & (dsl <= r["FTD_MAX"])
            & (c >= c1 * (1.0 + r["FTD_GAIN"]))
            & (v > v1)
            & corr_ok
        )

        # ---- FTD後の維持（HA0〜HA20）。20日以内・終値が安値を割らない・FTD後の分配日がDD_FAIL未満 ----
        ftd_f = is_ftd.astype(float)
        ha = np.zeros((FTD_HOLD + 1, n), dtype=bool)
        ha[0] = is_ftd
        for k in range(1, FTD_HOLD + 1):
            llv = cs.rolling(k + 1).min().to_numpy()
            sum_dd = pd.Series(dd_f).rolling(k).sum().to_numpy()
            ha[k] = (_ref(ftd_f, k) == 1.0) & (llv >= _ref(low_roll, k)) & (sum_dd < r["DD_FAIL"])
        ftd_valid = ha.sum(axis=0).astype(int)
        hold = ftd_valid > 0

        # ---- 3色判定 ----
        ema21 = cs.ewm(span=EMA_N, adjust=False).mean().to_numpy()
        ma50 = cs.rolling(MA_MID).mean().to_numpy()
        ma200 = cs.rolling(MA_SLOW).mean().to_numpy()
        red = (~hold) & ((c < ma200) | ((c < ma50) & (dd_count >= r["DD_FAIL"])))
        blue = hold | ((c > ema21) & (c > ma50) & (dd_count <= r["DD_WARN"]) & ~red)
        color = np.where(blue, "b", np.where(red, "r", "y"))

    return {
        "is_dd": is_dd,
        "dd_count": dd_count,
        "dsl": dsl,
        "is_ftd": is_ftd,
        "ha": ha,
        "ftd_valid": ftd_valid,
        "hold": hold,
        "ema21": ema21,
        "ma50": ma50,
        "ma200": ma200,
        "color": color,
    }


def _alive(close: np.ndarray, j: int, t: int, roll_off: float) -> bool:
    """j日の分配日が t日時点でまだ有効か（j日の終値から roll_off 上昇していなければ有効）。"""
    if j >= t:
        return True
    return bool(close[j + 1 : t + 1].max() < close[j] * (1.0 + roll_off))


def _num(x: Any, digits: int = 2) -> float | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), digits)


def _md(date: str) -> str:
    return date[5:].replace("-", "/")


def analyze(df: pd.DataFrame, rules: dict[str, Any], display_sessions: int = 260) -> dict[str, Any]:
    d = df.reset_index(drop=True)
    n = len(d)
    if n < 60:
        raise ValueError(f"データが少なすぎる（{n}本）")

    a = compute(d, rules)
    dates = d["date"].tolist()
    close = d["close"].to_numpy(float)
    vol = d["volume"].to_numpy(float)
    is_dd, dd_count, is_ftd, ha = a["is_dd"], a["dd_count"], a["is_ftd"], a["ha"]
    ftd_valid, hold, color = a["ftd_valid"], a["hold"], a["color"]
    ema21, ma50, ma200, dsl = a["ema21"], a["ma50"], a["ma200"], a["dsl"]
    t = n - 1

    pct = np.full(n, np.nan)
    pct[1:] = (close[1:] / close[:-1] - 1.0) * 100.0
    ftd_idx = np.flatnonzero(is_ftd)

    def reason(i: int) -> str:
        ci, dc = close[i], int(dd_count[i])
        if hold[i]:
            k = int(np.flatnonzero(ha[:, i])[0])  # 有効なFTDのうち最も新しいもの
            return f"FTD有効（{_md(dates[i - k])}のFTD・あと{FTD_HOLD - k}営業日）・分配日{dc}本"
        if color[i] == "b":
            return f"{EMA_N}EMA・{MA_MID}日線の上で、分配日{dc}本（{rules['DD_WARN']}本以下）"
        parts: list[str] = []
        if color[i] == "r":
            if ci < ma200[i]:
                parts.append(f"{MA_SLOW}日線を割っている")
                parts.append(f"分配日{dc}本")
            else:
                parts.append(f"{MA_MID}日線を割り、分配日が{dc}本（{rules['DD_FAIL']}本以上）")
        else:
            if not ci > ema21[i]:
                parts.append(f"{EMA_N}EMAを割っている")
            if not ci > ma50[i]:
                parts.append(f"{MA_MID}日線を割っている")
            if dc > rules["DD_WARN"]:
                parts.append(f"分配日が{dc}本（{rules['DD_WARN']}本を超えている）")
        prior = ftd_idx[ftd_idx <= i]
        if prior.size:
            f = int(prior[-1])
            age = i - f
            if age <= FTD_HOLD:
                parts.append(f"直近FTD（{_md(dates[f])}）は失敗扱い")
            elif age <= 40:
                parts.append(f"直近FTD（{_md(dates[f])}）は{FTD_HOLD}営業日を過ぎて失効")
        return "・".join(parts) if parts else "判定材料が足りない"

    # ---- 最終日に有効な分配日 ----
    lo = max(0, t - DD_WINDOW + 1)
    roll = rules["ROLL_OFF"]
    dd_alive = [j for j in range(lo, n) if is_dd[j] and _alive(close, j, t, roll)]
    dd_alive_set = set(dd_alive)
    active = []
    for j in dd_alive:
        active.append(
            {
                "date": dates[j],
                "pct": _num(pct[j]),
                "vol_vs_prev_pct": _num((vol[j] / vol[j - 1] - 1.0) * 100.0, 1),
                "sessions_left": int(j + DD_WINDOW - 1 - t),
                "remove_above": _num(close[j] * (1.0 + roll)),
            }
        )
    active.sort(key=lambda x: x["date"], reverse=True)

    # ---- 直近のFTD ----
    ftd_info = None
    hold_left = None
    if ftd_idx.size:
        f = int(ftd_idx[-1])
        ago = t - f
        ftd_info = {
            "date": dates[f],
            "sessions_ago": int(ago),
            "gain_pct": _num(pct[f]),
            "valid": bool(ago <= FTD_HOLD and ha[ago, t]),
        }
    if hold[t]:
        hold_left = int(FTD_HOLD - np.flatnonzero(ha[:, t])[0])

    # ---- 転換点（色の変わり目とFTD）----
    changes = [i for i in range(1, n) if color[i] != color[i - 1]][-10:]
    events = [
        {"date": dates[i], "type": "color", "detail": f"{NAME[color[i - 1]]}→{NAME[color[i]]}：{reason(i)}"}
        for i in changes
    ]
    for f in ftd_idx[-6:]:
        events.append(
            {
                "date": dates[int(f)],
                "type": "ftd",
                "detail": f"FTD（安値更新から{int(dsl[f])}日目・前日比+{pct[f]:.2f}%・出来高増）",
            }
        )
    events.sort(key=lambda e: e["date"], reverse=True)

    year_high = float(close[max(0, n - 252) :].max())
    summary = {
        "date": dates[t],
        "close": _num(close[t]),
        "pct": _num(pct[t]),
        "color": FULL[color[t]],
        "label": LABELS[FULL[color[t]]],
        "reason": reason(t),
        "dd_count": int(dd_count[t]),
        "ftd_valid": int(ftd_valid[t]),
        "hold_on": bool(hold[t]),
        "hold_left": hold_left,
        "last_ftd": ftd_info,
        "off_high_pct": _num((1.0 - close[t] / year_high) * 100.0, 1),
        "ema21": _num(ema21[t]),
        "ma50": _num(ma50[t]),
        "ma200": _num(ma200[t]),
    }

    start = max(0, n - int(display_sessions))
    rows = []
    for i in range(start, n):
        rows.append(
            {
                "d": dates[i],
                "o": _num(d["open"].iat[i]),
                "h": _num(d["high"].iat[i]),
                "l": _num(d["low"].iat[i]),
                "c": _num(close[i]),
                "v": int(vol[i]),
                "e": _num(ema21[i]),
                "m": _num(ma50[i]),
                "s": _num(ma200[i]),
                "dd": int(is_dd[i]),
                "da": int(i in dd_alive_set),
                "ft": int(is_ftd[i]),
                "nd": int(dd_count[i]),
                "nf": int(ftd_valid[i]),
                "col": str(color[i]),
            }
        )

    return {"summary": summary, "active": active, "events": events[:10], "rows": rows}
