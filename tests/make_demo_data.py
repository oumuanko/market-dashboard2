"""画面確認用の架空データを作る（本番データではない）。

使い方: python tests/make_demo_data.py <出力先JSON>
急落・反発・分配日の連続など、色が変わる場面を含む乱数列でページの見た目を確かめるためのもの。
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


def main() -> None:
    out = Path(sys.argv[1])
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    frames = {"spx": synthetic(1), "ixic": synthetic(7, start_price=13000.0)}
    payload = build_payload(frames, cfg, datetime(2026, 12, 5, 22, 30, tzinfo=timezone.utc))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for i in payload["indices"]:
        s = i["summary"]
        print(i["name"], s["date"], s["color"], s["reason"], "events:", [e["type"] for e in i["events"]])


if __name__ == "__main__":
    main()
