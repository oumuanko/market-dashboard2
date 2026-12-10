"""画面確認用の架空データを作る（本番データではない）。

使い方: python tests/make_demo_data.py <出力フォルダ>
  <出力フォルダ>/market.json  指数のDD/FTD判定（急落・反発・分配日の連続を含む乱数列）
  <出力フォルダ>/breadth.json 全米国株の新高値・新安値（NH-NL）・業種RS（終盤に「指数は高値圏なのに広がりが落ちる」場面を含む）
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import breadth as B  # noqa: E402
import universe as U  # noqa: E402
from update_market import build_payload  # noqa: E402


def synthetic(seed: int, n: int = 1300, start_price: float = 4000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.full(n, 0.0004)
    vol = np.full(n, 0.009)
    # 途中に下落局面を2回入れて、調整→反発→FTDの流れを作る
    for a, b in ((700, 760), (1100, 1160)):
        drift[a:b] = -0.004
        vol[a:b] = 0.016
    ret = rng.normal(drift, vol)
    close = start_price * np.cumprod(1 + ret)
    spread = np.abs(rng.normal(0.006, 0.003, n)) + 0.002
    high = close * (1 + spread * rng.uniform(0.3, 1.0, n))
    low = close * (1 - spread * rng.uniform(0.3, 1.0, n))
    open_ = close / (1 + ret)
    volume = rng.lognormal(mean=20.0, sigma=0.25, size=n) * (1 + 3 * np.abs(ret))
    dates = pd.bdate_range(end="2026-12-04", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


# Nasdaqスクリーナーの実際の表記（英語）。最後の1つは対応表にない名前（画面の「日本語にできなかった業種」表示の確認用）
INDUSTRIES = [
    "Semiconductors", "Computer Software: Prepackaged Software", "Biotechnology: Biological Products (No Diagnostic Substances)", "Medical/Dental Instruments", "Major Pharmaceuticals",
    "Major Banks", "Property-Casualty Insurers", "Oil & Gas Production", "Electric Utilities: Central", "Aerospace",
    "Auto Manufacturing", "Other Specialty Stores", "Restaurants", "Real Estate Investment Trusts", "Telecommunications Equipment",
    "Internet and Information Services", "Computer Software: Programming Data Processing", "Steel/Iron Ore", "Precious Metals", "Air Freight/Delivery Services",
    "Medical Specialities", "Business Services", "Engineering & Construction", "Packaged Foods", "EDP Services",
    "Electronic Components", "Specialty Chemicals", "Educational Services", "Trucking Freight/Courier Services", "Water Supply",
    "Quantum Computing Hardware",
]


def synthetic_breadth(seed: int = 5, n_days: int = 780, n_stocks: int = 900):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-04", periods=n_days)
    cal = pd.Index(dates.strftime("%Y-%m-%d"))
    market = np.full(n_days, 0.0006)
    market[330:430] = -0.0025  # 下落
    market[430:600] = 0.0016  # 反発
    market[-110:] = 0.0008
    ind_of = rng.integers(0, len(INDUSTRIES), n_stocks)
    ind_drift = rng.normal(0.0, 0.0004, len(INDUSTRIES))
    leaders = {1, 0, 24}  # ソフトウェア・半導体・クラウドが終盤の先導役
    syms = [f"D{i:04d}" for i in range(n_stocks)]
    ret = np.zeros((n_days, n_stocks))
    for j in range(n_stocks):
        d = market + ind_drift[ind_of[j]] + rng.normal(0, 0.0006)
        if ind_of[j] in leaders:
            d[-70:] += 0.0016  # 先導業種は上げ続ける
        else:
            d[-70:] -= 0.0022  # 他は息切れ
        ret[:, j] = rng.normal(d, rng.uniform(0.014, 0.026))
    start = rng.uniform(12, 150, n_stocks)
    close = pd.DataFrame(start * np.cumprod(1 + ret, axis=0), index=cal, columns=syms)
    # 値幅のどこで引けるか（0＝安値引け、1＝高値引け）。業種ごとに資金の向きが違う場面を作る
    ind_tilt = rng.normal(0.0, 0.10, len(INDUSTRIES))
    ind_tilt[[20, 21, 22]] += 0.25  # RSは弱いが資金が入っている（改善）
    ind_tilt[1] -= 0.25  # RSは強いが資金が抜けている（失速注意）
    tilt = np.tile(ind_tilt[ind_of], (n_days, 1))
    tilt[-60:, :] += np.where(np.isin(ind_of, list(leaders)), 0.18, -0.05)
    loc = np.clip(rng.normal(0.5 + tilt, 0.25), 0.02, 0.98)
    width = close.to_numpy() * rng.uniform(0.01, 0.03, close.shape)
    low = pd.DataFrame(close.to_numpy() - loc * width, index=cal, columns=syms)
    high = pd.DataFrame(close.to_numpy() + (1 - loc) * width, index=cal, columns=syms)
    vol = pd.DataFrame(rng.lognormal(13.5, 0.5, close.shape), index=cal, columns=syms)
    w = rng.lognormal(0, 1, n_stocks) * np.where(np.isin(ind_of, list(leaders)), 6.0, 1.0)  # 指数は先導業種の比重が大きい
    index_close = pd.Series((close * w).sum(axis=1).to_numpy(), index=cal)
    index_close = index_close / index_close.iloc[0] * 4000.0
    sectors = {i: ("Technology" if i in (0, 1, 15, 16, 24, 25, 30) else "Health Care" if i in (2, 3, 4, 20) else "Finance" if i in (5, 6, 13) else "Industrials") for i in range(len(INDUSTRIES))}
    directory = {s: f"Demo Company {s[1:]} Inc. - Common Stock" for s in syms}
    screener = {s: {"name": "", "sector": sectors[i], "industry": INDUSTRIES[i]} for s, i in zip(syms, ind_of)}
    info = U.build_info(directory, screener)  # 本番と同じ処理で日本語にする
    frames = {"close": close, "high": high, "low": low, "volume": vol, "real": pd.DataFrame(True, index=cal, columns=syms)}
    return frames, index_close, info


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    now = datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc)

    frames = {"spx": synthetic(1), "ixic": synthetic(7, start_price=13000.0)}
    payload = build_payload(frames, cfg, now)
    (out_dir / "market.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for i in payload["indices"]:
        s = i["summary"]
        print(i["name"], s["date"], s["color"], s["reason"], "events:", [e["type"] for e in i["events"]])

    f, idx, info = synthetic_breadth()
    bcfg = B.merge_cfg(cfg.get("breadth"))
    meta = {"universe": 5596, "fetched": len(info), "coverage_pct": 100.0, "screener_rows": len(info), "industry_known": len(info), "untranslated": U.untranslated(info), "timed_out": False, "failed_chunks": 0, "seconds": 0.0}
    bp = B.build_payload(f, idx, info, bcfg, meta, now.isoformat(timespec="seconds"))
    (out_dir / "breadth.json").write_text(json.dumps(bp, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    s = bp["summary"]
    print("breadth", bp["asof"], f"新高値{s['nh']} 新安値{s['nl']} 差{s['net']:+d} 10日平均{s['net10']} 母集団{s['eligible']}", "divergence:", s["divergence"]["on"], s["divergence"]["reason"])
    print("industries", len(bp["industries"]["rows"]), "top:", [r["name"] for r in bp["industries"]["rows"][:3]])


if __name__ == "__main__":
    main()
