"""
join_regime_gaps.py — does the gap-continuation edge depend on market regime?

This is the measurement that decides whether the regime gate is worth building.
Do it before touching thinkScript.

INPUT
-----
1. regime_labels.csv   (from regime_filter.py)
2. a gap-events CSV with one row per gap day. Required:
       date        YYYY-MM-DD
       vol_x       relative volume multiple (your 1.5x / 3x / 5x tiers)
       continued   1 if close > open, else 0
   Optional but used if present:
       ticker, sector, gap_pct

   If you have open/close instead of `continued`, pass --derive-continued.

USAGE
-----
    python join_regime_gaps.py --gaps data/clean/biotech_gaps.csv
    python join_regime_gaps.py --gaps data/clean/ai_gaps.csv --regime-col hmm_label_live
    python join_regime_gaps.py --demo
"""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy import stats

TIERS = [0, 1.5, 2, 3, 5, np.inf]
TIER_LABELS = ["<1.5x", "1.5-2x", "2-3x", "3-5x", "5x+"]


def load_gaps(path, derive):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    dcol = next((c for c in ("date", "datetime", "day") if c in df.columns), None)
    if dcol is None:
        sys.exit(f"No date column. Got: {list(df.columns)}")
    df["date"] = pd.to_datetime(df[dcol]).dt.normalize()

    if "vol_x" not in df.columns:
        alt = next((c for c in ("relvol", "rel_vol", "volume_x", "rvol") if c in df.columns), None)
        if alt is None:
            sys.exit(f"No vol_x / relvol column. Got: {list(df.columns)}")
        df["vol_x"] = df[alt]

    if derive or "continued" not in df.columns:
        if {"open", "close"}.issubset(df.columns):
            # Flat prints excluded, matching your final publication numbers.
            df = df[df["close"] != df["open"]].copy()
            df["continued"] = (df["close"] > df["open"]).astype(int)
        else:
            sys.exit("Need a `continued` column, or open+close with --derive-continued")

    return df.dropna(subset=["vol_x", "continued"])


def make_demo():
    """Gap events with a PLANTED regime dependence, so you can see what a real
    split looks like before running it on your own data."""
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2023-01-03", "2026-07-24")
    regimes = pd.Series(
        (np.sin(np.arange(len(dates)) / 40) > -0.2).astype(int), index=dates
    )

    rows = []
    for _ in range(700):
        d = dates[rng.integers(0, len(dates))]
        vx = float(np.exp(rng.normal(0.8, 0.9)))
        r = int(regimes.loc[d])
        base = 0.30 + 0.11 * np.log1p(vx)          # the tier gradient
        lift = 0.13 if r == 1 else 0.0             # planted regime effect
        p = min(0.92, base + lift)
        rows.append({"date": d, "vol_x": vx, "continued": int(rng.random() < p)})

    gaps = pd.DataFrame(rows)
    reg = pd.DataFrame({"hmm_label_live": regimes.to_numpy()}, index=dates)
    reg.index.name = "date"
    return gaps, reg


def two_prop_test(k1, n1, k2, n2):
    """Two-proportion z-test. Returns (diff_pp, z, p)."""
    if min(n1, n2) == 0:
        return np.nan, np.nan, np.nan
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return (p2 - p1) * 100, np.nan, np.nan
    z = (p2 - p1) / se
    return (p2 - p1) * 100, z, 2 * (1 - stats.norm.cdf(abs(z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaps")
    ap.add_argument("--regimes", default="regime_labels.csv")
    ap.add_argument("--regime-col", default="hmm_label_live",
                    help="hmm_label_live or mr_label_live. NOT hmm_label_LOOKAHEAD.")
    ap.add_argument("--derive-continued", action="store_true")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    if args.demo:
        print("DEMO — gap events with a planted +13pp regime effect\n")
        gaps, reg = make_demo()
        col = "hmm_label_live"
    else:
        if not args.gaps:
            sys.exit("Pass --gaps FILE or --demo")
        gaps = load_gaps(args.gaps, args.derive_continued)
        reg = pd.read_csv(args.regimes, index_col=0, parse_dates=True)
        col = args.regime_col
        if col not in reg.columns:
            sys.exit(f"'{col}' not in {args.regimes}. Have: {list(reg.columns)}")
        if "LOOKAHEAD" in col:
            print("!! WARNING: that column has lookahead. Results will be optimistic.\n")

    reg.index = pd.to_datetime(reg.index).normalize()
    df = gaps.merge(reg[[col]], left_on="date", right_index=True, how="inner")

    dropped = len(gaps) - len(df)
    print(f"{len(gaps)} gap events, {len(df)} matched to a regime label"
          f"{f' ({dropped} unmatched — check date ranges)' if dropped else ''}\n")
    if len(df) < 50:
        sys.exit("Too few matched events to say anything.")

    df["tier"] = pd.cut(df["vol_x"], bins=TIERS, labels=TIER_LABELS, right=False)

    # ---- headline ----
    print("=" * 72)
    print("CONTINUATION RATE by regime")
    print("=" * 72)
    for r, g in df.groupby(col):
        print(f"  regime {r}: {g['continued'].mean():6.1%}   (n={len(g)})")
    r0 = df[df[col] == 0]["continued"]
    r1 = df[df[col] == 1]["continued"]
    d, z, p = two_prop_test(r0.sum(), len(r0), r1.sum(), len(r1))
    print(f"\n  difference: {d:+.1f}pp   z={z:.2f}   p={p:.4f}")

    # ---- the real question ----
    print("\n" + "=" * 72)
    print("TIER GRADIENT within each regime — this is the question")
    print("=" * 72)
    tab = df.pivot_table(index="tier", columns=col, values="continued",
                         aggfunc=["mean", "count"], observed=True)
    out = pd.DataFrame(index=TIER_LABELS)
    for r in sorted(df[col].unique()):
        sub = df[df[col] == r].groupby("tier", observed=True)["continued"]
        out[f"r{r}_rate"] = (sub.mean() * 100).round(1)
        out[f"r{r}_n"] = sub.count()
    print(out.to_string())

    print("\n  Per-tier difference (regime1 − regime0):")
    for t in TIER_LABELS:
        a = df[(df[col] == 0) & (df["tier"] == t)]["continued"]
        b = df[(df[col] == 1) & (df["tier"] == t)]["continued"]
        if len(a) < 10 or len(b) < 10:
            print(f"    {t:>7}: n too small ({len(a)}/{len(b)}) — no read")
            continue
        d, z, p = two_prop_test(a.sum(), len(a), b.sum(), len(b))
        star = "  <-- significant" if p < 0.05 else ""
        print(f"    {t:>7}: {d:+6.1f}pp   n={len(a)}/{len(b)}   p={p:.3f}{star}")

    # ---- decision ----
    hi = df[df["vol_x"] >= 3]
    a = hi[hi[col] == 0]["continued"]
    b = hi[hi[col] == 1]["continued"]
    print("\n" + "=" * 72)
    print("DECISION — your 3x+ signal, split by regime")
    print("=" * 72)
    if len(a) >= 10 and len(b) >= 10:
        d, z, p = two_prop_test(a.sum(), len(a), b.sum(), len(b))
        print(f"  regime 0: {a.mean():.1%} (n={len(a)})")
        print(f"  regime 1: {b.mean():.1%} (n={len(b)})")
        print(f"  difference {d:+.1f}pp, p={p:.4f}")
        if p < 0.05 and abs(d) >= 5:
            print("\n  -> Build the gate. The edge is regime-dependent.")
        elif p >= 0.05:
            print("\n  -> Do not build the gate. You cannot distinguish these rates")
            print("     from each other at this sample size. Adding it would be")
            print("     fitting noise, and you would never know.")
        else:
            print("\n  -> Statistically detectable but small. Probably not worth")
            print("     the operational complexity of a daily handoff.")
    else:
        print(f"  n too small ({len(a)}/{len(b)}). Need ~30+ per cell.")

    print("""
  CAVEAT ON MULTIPLE LOOKS: you are testing 5 tiers plus an aggregate. At
  p<0.05 you expect roughly one false positive per six tests by chance. A
  single starred tier surrounded by flat ones is noise. A gradient that
  shifts consistently across tiers is a finding.
""")


if __name__ == "__main__":
    main()
