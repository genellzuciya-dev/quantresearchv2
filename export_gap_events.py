"""
export_gap_events.py — write per-event gap rows to CSV.

Definitions carried over unchanged from gap_diagnostics.py:
  gap       = Open / prev_Close - 1
  intraday  = Close / Open - 1
  vol_x     = Volume / Volume.shift(1).rolling(20).mean()
  gap event = gap >= 0.03

Applied here, matching your final publication numbers:
  - flat prints (close == open) excluded
  - intraday >= +100% quarantined as split/print artifacts
  - AITX dropped from ai_tech
  - cannabis and btc_miners not exported by default
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

GAP_MIN = 0.03
OUTLIER_FLAG = 1.00

BASKETS = {
    "biotech": ["ORIC", "VSTM", "OLMA", "NUVB", "KYMR", "RXRX", "CRBU", "SANA",
                "BEAM", "NTLA", "CRSP", "FATE", "RLAY", "ARVN", "IMVT", "KROS",
                "RCKT", "DAWN", "TSHA", "VERA", "AVXL", "PGEN", "CGEM", "MREO",
                "CABA"],
    "ai_tech": ["SOUN", "BBAI", "AI", "VERI", "GFAI", "SERV", "RGTI", "QBTS",
                "IONQ", "LAES", "POET", "AEVA", "OUST", "MVIS", "KSCP",
                "CXAI", "INOD", "AUR", "ARBE", "NNDM", "PRSO"],
    "btc_miners": ["MARA", "RIOT", "CLSK", "BITF", "HUT", "CIFR", "WULF", "CORZ",
                   "BTDR", "HIVE", "BTBT", "CANG", "SDIG", "GREE", "DGHI"],
    "cannabis": ["TLRY", "CGC", "ACB", "SNDL", "OGI", "CRON", "VFF", "GRWG",
                 "AKAN", "HITI", "MRMD"],
}

DEFAULT = ["biotech", "ai_tech"]


def get_daily(ticker, start):
    import yfinance as yf
    df = yf.download(ticker, start=start, interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def prep(df):
    d = df.copy()
    d["prev_close"] = d["Close"].shift(1)
    d["gap"] = d["Open"] / d["prev_close"] - 1
    d["intraday"] = d["Close"] / d["Open"] - 1
    d["vol_x"] = d["Volume"] / d["Volume"].shift(1).rolling(20).mean()
    return d.dropna(subset=["gap", "intraday", "vol_x"])


def build(basket, start):
    kept, quarantined, failed = [], [], []

    for t in BASKETS[basket]:
        try:
            raw = get_daily(t, start)
            if raw is None or len(raw) < 40:
                failed.append((t, "insufficient history"))
                continue
            d = prep(raw)
            d = d[d["gap"] >= GAP_MIN].copy()
            if d.empty:
                continue

            d["ticker"] = t
            d["sector"] = basket
            d = d.reset_index().rename(columns={d.index.name or "Date": "date"})
            if "date" not in d.columns:
                d = d.rename(columns={d.columns[0]: "date"})
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")

            bad_move = d["intraday"].abs() >= OUTLIER_FLAG
            bad_gap = d["gap"] >= 5.0
            flat = d["Close"] == d["Open"]

            for mask, reason in [(bad_move, "intraday >= 100%"),
                                 (bad_gap, "gap >= 500%"),
                                 (flat, "flat print (close == open)")]:
                if mask.any():
                    q = d[mask].copy()
                    q["reason_dropped"] = reason
                    quarantined.append(q)

            d = d[~(bad_move | bad_gap | flat)].copy()
            d["continued"] = (d["intraday"] > 0).astype(int)
            kept.append(d)

        except Exception as e:
            failed.append((t, str(e)[:50]))

    cols = ["date", "ticker", "sector", "gap", "intraday", "vol_x",
            "Open", "Close", "Volume", "continued"]
    events = pd.concat(kept)[cols] if kept else pd.DataFrame(columns=cols)
    events = events.rename(columns={"Open": "open", "Close": "close", "Volume": "volume"})
    events["gap_pct"] = events["gap"] * 100
    events = events.sort_values(["date", "ticker"])

    qdf = pd.concat(quarantined) if quarantined else pd.DataFrame()
    return events, qdf, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baskets", nargs="+", default=DEFAULT, choices=list(BASKETS))
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--outdir", default="data/clean")
    ap.add_argument("--qdir", default="data/quarantine")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.qdir, exist_ok=True)

    for b in args.baskets:
        print("\n" + "=" * 60)
        print(b.upper())
        print("=" * 60)
        events, qdf, failed = build(b, args.start)

        if events.empty:
            print("  no events")
            continue

        path = os.path.join(args.outdir, b + "_gaps.csv")
        events.to_csv(path, index=False)

        print("  %d names, %d up-gaps" % (events["ticker"].nunique(), len(events)))
        print("  range   : %s to %s" % (events["date"].min(), events["date"].max()))
        print("  baseline: %.1f%% continued" % (events["continued"].mean() * 100))

        tiers = pd.cut(events["vol_x"], [0, 1.5, 2, 3, 5, np.inf],
                       labels=["<1.5x", "1.5-2x", "2-3x", "3-5x", "5x+"], right=False)
        summ = events.groupby(tiers, observed=True)["continued"].agg(["count", "mean"])
        summ["mean"] = (summ["mean"] * 100).round(1)
        print("\n  tier gradient:")
        print("  " + summ.to_string().replace("\n", "\n  "))

        if not qdf.empty:
            qpath = os.path.join(args.qdir, b + "_dropped.csv")
            keep = [c for c in ("date", "ticker", "gap", "intraday", "vol_x",
                                "reason_dropped") if c in qdf.columns]
            qdf[keep].to_csv(qpath, index=False)
            print("\n  quarantined %d rows -> %s" % (len(qdf), qpath))
            print("  " + qdf["reason_dropped"].value_counts().to_string().replace("\n", "\n  "))

        if failed:
            print("\n  failed: " + ", ".join("%s(%s)" % (t, e) for t, e in failed))

        print("\n  -> " + path)


if __name__ == "__main__":
    main()
