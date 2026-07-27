"""
fetch_proxy.py — pull daily bars for a regime proxy and write proxy_daily.csv

    python fetch_proxy.py                # defaults to XBI since 2023
    python fetch_proxy.py --ticker QQQ
    python fetch_proxy.py --ticker XBI --start 2021-01-01

Recent yfinance returns MultiIndex columns even for a single ticker, which
silently breaks a naive df[["Date","Close","Volume"]]. This flattens them.
"""

import argparse
import sys

import pandas as pd
import yfinance as yf


def fetch(ticker, start):
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)

    if df is None or df.empty:
        sys.exit(
            f"No data returned for {ticker}.\n"
            "  - check the ticker spelling\n"
            "  - Yahoo rate-limits; wait a minute and retry\n"
            "  - try: pip install --upgrade yfinance"
        )

    # yfinance may return MultiIndex columns ('Close','XBI'). Flatten to level 0.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()

    # Column names vary by version/casing — resolve case-insensitively.
    lut = {c.lower(): c for c in df.columns}
    need = {}
    for want in ("date", "close", "volume"):
        if want not in lut:
            sys.exit(f"Expected a '{want}' column, got: {list(df.columns)}")
        need[want] = lut[want]

    out = df[[need["date"], need["close"], need["volume"]]].copy()
    out.columns = ["date", "close", "volume"]
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.dropna()

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="XBI",
                    help="regime proxy: XBI for the biotech basket, QQQ/ARKK for AI names")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--out", default="proxy_daily.csv")
    args = ap.parse_args()

    out = fetch(args.ticker, args.start)
    out.to_csv(args.out, index=False)

    print(f"{args.ticker}: {len(out)} rows -> {args.out}")
    print(f"  range: {out['date'].iloc[0]} to {out['date'].iloc[-1]}")
    print(f"  close: {out['close'].min():.2f} to {out['close'].max():.2f}")
    print("\nSanity check — first 3 rows:")
    print(out.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
