"""
gap_exit_sweep.py — sweep exit rules across gap-up days with vectorbt.

WHAT THIS ANSWERS
-----------------
Your entry side is measured: high-volume gap-ups continue ~65-69% of the time
at 3x+ relative volume. Your exit side is not. "Continuation" is currently
defined as intraday > 0 (close > open), which is a *hold-to-close* exit —
one specific rule out of thousands. This sweeps the alternatives.

The question it answers: given you are already in the trade at the open,
which (stop, target, time-limit) combination has the best expectancy across
the population of gap days — not the best single backtest curve.

INPUT SCHEMA (your real data)
-----------------------------
A directory of CSVs, one per gap day, exported from thinkorswim:
    filename: TICKER_YYYY-MM-DD.csv
    columns:  datetime, open, high, low, close, volume
    interval: 1m or 5m intraday bars, regular session only

    python gap_exit_sweep.py --data ./gap_days/

DEMO MODE
---------
    python gap_exit_sweep.py --demo

Generates synthetic intraday paths calibrated to your measured biotech
numbers (47.8% baseline, ~68% continuation at the 3x+ tier) so you can see
the machinery work before wiring in real bars.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import vectorbt as vbt


# ----------------------------------------------------------------------
# Synthetic data (demo only — replace with your thinkorswim exports)
# ----------------------------------------------------------------------
def make_synthetic_gap_days(n_days=400, n_bars=78, seed=42):
    """
    Build intraday paths for gap-up days.

    Calibrated so that hold-to-close continuation (close > open) lands near
    68%, matching your measured biotech 3x+ tier. The point is not that the
    synthetic paths are realistic — it is that the sweep machinery is
    exercised on a population with a known answer, so you can verify the
    hold-to-close column reproduces the number you already trust.
    """
    rng = np.random.default_rng(seed)
    paths = {}

    for i in range(n_days):
        # Two populations: continuation days drift up, fade days drift down.
        # Mixture weight set so hold-to-close win rate lands near the target.
        is_cont = rng.random() < 0.68
        drift = rng.normal(0.0016, 0.0009) if is_cont else rng.normal(-0.0015, 0.0009)
        vol = rng.uniform(0.006, 0.018)  # low-float gappers are violent

        # Morning is where the volatility lives; taper through the session.
        taper = np.linspace(1.8, 0.5, n_bars)
        rets = rng.normal(drift, vol, n_bars) * taper
        close = 100.0 * np.exp(np.cumsum(rets))

        # Build OHLC around the close path with intrabar range.
        wick = np.abs(rng.normal(0, vol * 0.7, n_bars)) * close
        high = close + wick
        low = close - wick
        open_ = np.concatenate([[100.0], close[:-1]])
        high = np.maximum.reduce([high, open_, close])
        low = np.minimum.reduce([low, open_, close])

        idx = pd.date_range("2025-01-02 09:30", periods=n_bars, freq="5min")
        paths[f"GAP{i:04d}"] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close}, index=idx
        )
    return paths


def load_real_gap_days(data_dir):
    """Load TICKER_YYYY-MM-DD.csv files into per-day OHLC frames."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        sys.exit(f"No CSVs found in {data_dir}")

    paths = {}
    for f in files:
        key = os.path.splitext(os.path.basename(f))[0]
        df = pd.read_csv(f)
        df.columns = [c.strip().lower() for c in df.columns]

        tcol = next((c for c in ("datetime", "time", "timestamp", "date") if c in df.columns), None)
        if tcol is None:
            print(f"  skip {key}: no datetime column")
            continue
        df[tcol] = pd.to_datetime(df[tcol])
        df = df.set_index(tcol).sort_index()

        need = {"open", "high", "low", "close"}
        if not need.issubset(df.columns):
            print(f"  skip {key}: missing OHLC")
            continue

        # Regular session only. Premarket bars would contaminate the open.
        df = df.between_time("09:30", "16:00")
        if len(df) < 10:
            print(f"  skip {key}: only {len(df)} session bars")
            continue

        paths[key] = df[["open", "high", "low", "close"]]

    print(f"Loaded {len(paths)} gap days from {data_dir}")
    return paths


# ----------------------------------------------------------------------
# The sweep
# ----------------------------------------------------------------------
def build_panel(paths):
    """Align all gap days onto one bar-index grid: rows = bar #, cols = day."""
    n = min(len(df) for df in paths.values())
    close = pd.DataFrame({k: df["close"].to_numpy()[:n] for k, df in paths.items()})
    high = pd.DataFrame({k: df["high"].to_numpy()[:n] for k, df in paths.items()})
    low = pd.DataFrame({k: df["low"].to_numpy()[:n] for k, df in paths.items()})
    open_ = pd.DataFrame({k: df["open"].to_numpy()[:n] for k, df in paths.items()})
    return open_, high, low, close


def sweep(paths, stops, targets, entry_bar=0):
    """
    Enter every gap day at `entry_bar`, exit on whichever comes first:
    stop loss, profit target, or end of session.

    Returns a (stop x target) grid of win rate, mean return, and expectancy.
    """
    open_, high, low, close = build_panel(paths)
    n_bars, n_days = close.shape

    entries = pd.DataFrame(False, index=close.index, columns=close.columns)
    entries.iloc[entry_bar] = True

    rows = []
    for sl in stops:
        for tp in targets:
            pf = vbt.Portfolio.from_signals(
                close=close,
                entries=entries,
                exits=None,
                sl_stop=sl,
                tp_stop=tp,
                high=high,
                low=low,
                init_cash=10_000,
                fees=0.0,
                slippage=0.0005,   # gappers are wide; do not model this as zero
                freq="5min",
            )
            # One trade per day column. Pull per-column total return.
            rets = pf.total_return().to_numpy()
            wins = (rets > 0).mean()
            mean = rets.mean()
            win_avg = rets[rets > 0].mean() if (rets > 0).any() else 0.0
            loss_avg = rets[rets <= 0].mean() if (rets <= 0).any() else 0.0

            rows.append({
                "stop": sl,
                "target": tp,
                "win_rate": wins,
                "mean_ret": mean,
                "avg_win": win_avg,
                "avg_loss": loss_avg,
                "expectancy": mean,
                "payoff": abs(win_avg / loss_avg) if loss_avg else np.nan,
            })

    return pd.DataFrame(rows)


def hold_to_close_baseline(paths):
    """Your current definition: enter at open, exit at close. The benchmark."""
    open_, high, low, close = build_panel(paths)
    entry = open_.iloc[0].to_numpy()
    exit_ = close.iloc[-1].to_numpy()
    rets = (exit_ / entry) - 1.0
    return {
        "win_rate": float((rets > 0).mean()),
        "mean_ret": float(rets.mean()),
        "median_ret": float(np.median(rets)),
        "n": len(rets),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="directory of TICKER_YYYY-MM-DD.csv intraday files")
    ap.add_argument("--demo", action="store_true", help="run on synthetic gap days")
    ap.add_argument("--out", default="exit_sweep_results.csv")
    args = ap.parse_args()

    if args.demo:
        print("DEMO MODE — synthetic gap days, not real market data\n")
        paths = make_synthetic_gap_days()
    elif args.data:
        paths = load_real_gap_days(args.data)
    else:
        sys.exit("Pass --demo or --data DIR")

    base = hold_to_close_baseline(paths)
    print("=" * 68)
    print("BASELINE — hold to close (your current 'continuation' definition)")
    print("=" * 68)
    print(f"  gap days      : {base['n']}")
    print(f"  win rate      : {base['win_rate']:.1%}")
    print(f"  mean return   : {base['mean_ret']:+.2%}")
    print(f"  median return : {base['median_ret']:+.2%}")
    print()

    stops = [0.03, 0.05, 0.08, 0.12, 0.20]
    targets = [0.05, 0.10, 0.15, 0.25, 0.40]

    print(f"Sweeping {len(stops)} stops x {len(targets)} targets "
          f"= {len(stops) * len(targets)} rules across {len(paths)} days...")
    res = sweep(paths, stops, targets)

    print("\n" + "=" * 68)
    print("WIN RATE by stop (rows) x target (cols)")
    print("=" * 68)
    print((res.pivot(index="stop", columns="target", values="win_rate") * 100).round(1))

    print("\n" + "=" * 68)
    print("MEAN RETURN per trade, % — this is the column that matters")
    print("=" * 68)
    print((res.pivot(index="stop", columns="target", values="mean_ret") * 100).round(2))

    best = res.sort_values("expectancy", ascending=False).head(5)
    print("\n" + "=" * 68)
    print("TOP 5 BY EXPECTANCY")
    print("=" * 68)
    for _, r in best.iterrows():
        print(f"  stop {r['stop']:.0%} / target {r['target']:.0%}  ->  "
              f"win {r['win_rate']:.1%}, mean {r['mean_ret']:+.2%}, "
              f"payoff {r['payoff']:.2f}")

    res.to_csv(args.out, index=False)
    print(f"\nFull grid -> {args.out}")

    print("\n" + "-" * 68)
    print("READ THIS BEFORE TRUSTING THE TOP CELL")
    print("-" * 68)
    print("""
  The best cell in a 25-cell grid is the best of 25 draws. With ~500 days
  and a real edge, the top cell is inflated by roughly the spread of the
  grid's sampling noise. Two checks before you believe it:

    1. NEIGHBOURS. A real optimum sits in a smooth plateau. If (5%, 15%) is
       great and (5%, 10%) and (8%, 15%) are bad, it is noise, not a rule.

    2. SPLIT. Fit on 2024-25, confirm on 2026. Your own year-split already
       showed AI's floor drifting 17.6% -> 44.4%, so you know these
       populations are not stationary. An exit rule tuned on the whole
       sample inherits that drift silently.
""")


if __name__ == "__main__":
    main()
