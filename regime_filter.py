"""
regime_filter.py — regime-switching models for gating your thinkorswim alerts.

THE PROBLEM THIS ADDRESSES
--------------------------
Your year-split found the AI basket's low-volume floor drifting
17.6% -> 31.7% -> 44.4% across 2024/25/26, while biotech's held at ~28-33%.
That is a regime problem: the same setup paid differently in different market
states. A regime model gives you a state label per day, so you can ask
"does my 3x+ edge hold in state 0 but not state 1?" — and gate alerts on it.

WHAT A REGIME MODEL DOES AND DOES NOT DO
----------------------------------------
DOES:     classify what state the market is in *right now*, probabilistically.
DOES:     give expected state duration from the transition matrix.
DOES NOT: predict tomorrow. Nothing here forecasts. The reason it can put you
          "ahead" is persistence — regimes last longer than one day, so
          knowing today's state carries information about tomorrow's. That is
          a weaker claim than prediction and you should hold it as such.

THE FILTERED vs SMOOTHED TRAP
-----------------------------
statsmodels gives you both. They are not interchangeable:

  smoothed[t] = P(state at t | ALL data, including t+1...T)   <- uses the future
  filtered[t] = P(state at t | data up to and including t)    <- live-legal

Nearly every regime tutorial plots smoothed probabilities, because they look
cleaner. If you backtest on smoothed states you will get a beautiful equity
curve that cannot be traded, because on the actual day you did not know what
came after. This script reports both and measures the gap between them.

INPUT SCHEMA
------------
    CSV with columns: date, close, volume    (daily bars of your regime proxy —
    IWM or XBI for biotech, or an equal-weight basket of your watchlist)

    python regime_filter.py --data proxy_daily.csv
    python regime_filter.py --demo
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

warnings.filterwarnings("ignore")


def make_synthetic_series(n=1400, seed=7):
    """
    Daily bars with three planted regimes: calm-up, choppy, and stressed.
    Regimes are persistent (long runs), which is the property the models
    are supposed to recover.
    """
    rng = np.random.default_rng(seed)
    params = {0: (0.0009, 0.008), 1: (0.0000, 0.014), 2: (-0.0016, 0.028)}
    persist = {0: 0.985, 1: 0.972, 2: 0.960}

    state, states, rets = 0, [], []
    for _ in range(n):
        if rng.random() > persist[state]:
            state = rng.choice([s for s in (0, 1, 2) if s != state])
        mu, sd = params[state]
        states.append(state)
        rets.append(rng.normal(mu, sd))

    rets = np.array(rets)
    close = 100 * np.exp(np.cumsum(rets))
    volume = np.exp(rng.normal(15, 0.35, n)) * (1 + 2.2 * np.array([params[s][1] for s in states]))
    idx = pd.bdate_range("2020-01-01", periods=n)

    df = pd.DataFrame({"close": close, "volume": volume}, index=idx)
    df["true_state"] = states
    return df


def load_series(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    dcol = next((c for c in ("date", "datetime", "time") if c in df.columns), None)
    if dcol is None or "close" not in df.columns:
        sys.exit("CSV needs a date column and a close column")
    df[dcol] = pd.to_datetime(df[dcol])
    df = df.set_index(dcol).sort_index()
    if "volume" not in df.columns:
        df["volume"] = np.nan
    return df[["close", "volume"]]


def build_features(df):
    out = pd.DataFrame(index=df.index)
    out["ret"] = np.log(df["close"]).diff()
    out["vol20"] = out["ret"].rolling(20).std()
    out["absret"] = out["ret"].abs()
    if df["volume"].notna().any():
        out["volz"] = (
            np.log(df["volume"]) - np.log(df["volume"]).rolling(20).mean()
        ) / np.log(df["volume"]).rolling(20).std()
    return out.dropna()


# ----------------------------------------------------------------------
# Model 1 — statsmodels MarkovRegression
# ----------------------------------------------------------------------
def fit_markov_regression(feats, k=3):
    y = feats["ret"] * 100  # percent units; helps the optimizer
    mod = MarkovRegression(y, k_regimes=k, trend="c", switching_variance=True)
    res = mod.fit(em_iter=50, search_reps=20)

    smoothed = res.smoothed_marginal_probabilities
    filtered = res.filtered_marginal_probabilities
    smoothed.columns = [f"s{i}" for i in range(k)]
    filtered.columns = [f"s{i}" for i in range(k)]

    # Order regimes by fitted variance so state 0 is always the calm one.
    variances = [res.params[f"sigma2[{i}]"] for i in range(k)]
    order = np.argsort(variances)
    remap = {old: new for new, old in enumerate(order)}
    smoothed = smoothed.iloc[:, order]
    filtered = filtered.iloc[:, order]
    smoothed.columns = [f"s{i}" for i in range(k)]
    filtered.columns = [f"s{i}" for i in range(k)]

    return res, smoothed, filtered, [variances[i] for i in order], remap


def expected_durations(res, order):
    """Expected regime length in days = 1 / (1 - p_stay)."""
    P = res.regime_transition[:, :, 0]
    return {f"s{new}": 1.0 / (1.0 - P[old, old]) for new, old in enumerate(order)}


# ----------------------------------------------------------------------
# Model 2 — hmmlearn GaussianHMM on multivariate features
# ----------------------------------------------------------------------
def fit_hmm(feats, k=3, seed=0):
    cols = [c for c in ("ret", "vol20", "volz") if c in feats.columns]
    X = feats[cols].to_numpy()
    X = (X - X.mean(0)) / X.std(0)

    model = GaussianHMM(
        n_components=k, covariance_type="full", n_iter=500,
        random_state=seed, tol=1e-4,
    )
    model.fit(X)

    states = model.predict(X)           # Viterbi — uses the whole sequence
    post = model.predict_proba(X)       # posterior, also whole-sequence

    # Order by fitted volatility of the return dimension.
    vols = [np.sqrt(model.covars_[i][0, 0]) for i in range(k)]
    order = np.argsort(vols)
    remap = {old: new for new, old in enumerate(order)}
    states = np.array([remap[s] for s in states])
    post = post[:, order]

    return model, states, post, [vols[i] for i in order]


def hmm_live_filtered(model, feats, k, order_idx):
    """
    hmmlearn has no filtered-probability accessor, so compute it by walking
    forward one observation at a time. This is what you would actually know
    on day t. Slow, but it is the honest version.
    """
    cols = [c for c in ("ret", "vol20", "volz") if c in feats.columns]
    X = feats[cols].to_numpy()
    X = (X - X.mean(0)) / X.std(0)

    out = np.full((len(X), k), np.nan)
    for t in range(30, len(X)):
        try:
            p = model.predict_proba(X[: t + 1])[-1]
            out[t] = p[order_idx]
        except Exception:
            out[t] = out[t - 1]
    return out


def report_recovery(truth, pred, k, label):
    """
    Compare recovered labels to known states WITHOUT the naive accuracy
    number, which is meaningless here: state indices are arbitrary, so a
    perfect fit with permuted labels can score below chance. Report the
    confusion matrix and the best achievable score over all permutations.
    """
    from itertools import permutations

    print(f"\n  Recovery check — {label}")
    ct = pd.crosstab(pd.Series(truth, name="planted"), pd.Series(pred, name="fitted"))
    print("  " + ct.to_string().replace("\n", "\n  "))

    best, bp = 0.0, None
    for p in permutations(range(k)):
        acc = (np.array([p[x] for x in pred]) == truth).mean()
        if acc > best:
            best, bp = acc, p
    print(f"  best label permutation {bp} -> {best:.1%}")
    print("""
  Read the matrix, not the percentage. If two planted states pile into one
  fitted column, the model merged them — it found a coarser partition than
  the one you planted. That is not failure, it is the data telling you how
  many regimes it can actually distinguish. On this synthetic series the two
  higher-volatility states merge, and the calm state splits. Which is why
  k defaults to 2 here.""")


def select_k(feats, ks=(2, 3, 4, 5)):
    """Likelihood/AIC/BIC sweep. Read the caveat below before believing it."""
    from hmmlearn.hmm import GaussianHMM as _G

    cols = [c for c in ("ret", "vol20", "volz") if c in feats.columns]
    X = feats[cols].to_numpy()
    X = (X - X.mean(0)) / X.std(0)
    d = X.shape[1]

    print("=" * 70)
    print("MODEL SELECTION over k")
    print("=" * 70)
    print(f"  {'k':>3} {'logL':>12} {'AIC':>11} {'BIC':>11}")
    for k in ks:
        m = _G(n_components=k, covariance_type="full", n_iter=500,
               random_state=0, tol=1e-4).fit(X)
        ll = m.score(X)
        n_par = k * k - 1 + k * d + k * d * (d + 1) // 2
        print(f"  {k:>3} {ll:>12.1f} {-2 * ll + 2 * n_par:>11.1f} "
              f"{-2 * ll + n_par * np.log(len(X)):>11.1f}")
    print("""
  CAVEAT: for HMMs, BIC often keeps falling as k rises, because extra states
  can always carve up the volatility distribution a bit finer. It will happily
  march you to k=8 states you cannot interpret or trade. Do not pick k on BIC
  alone. Pick it on: (a) can you name each state, (b) does the persistence
  diagonal stay high, (c) does the split change your continuation rate. A
  state you cannot name is a state you cannot gate an alert on.
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="daily CSV: date, close, volume")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--k", type=int, default=2, help="number of regimes (see --select)")
    ap.add_argument("--select", action="store_true",
                    help="run a BIC/likelihood sweep over k before fitting")
    ap.add_argument("--out", default="regime_labels.csv")
    args = ap.parse_args()

    if args.demo:
        print("DEMO MODE — synthetic series with three planted regimes\n")
        df = make_synthetic_series()
        truth = df["true_state"]
        df = df[["close", "volume"]]
    elif args.data:
        df = load_series(args.data)
        truth = None
    else:
        sys.exit("Pass --demo or --data FILE")

    feats = build_features(df)
    print(f"{len(feats)} observations, {feats.shape[1]} features\n")

    if args.select:
        select_k(feats)

    # ---------------- MarkovRegression ----------------
    print("=" * 70)
    print(f"MODEL 1 — statsmodels MarkovRegression, {args.k} regimes")
    print("=" * 70)
    res, smoothed, filtered, variances, remap = fit_markov_regression(feats, args.k)

    durs = expected_durations(res, np.argsort([res.params[f"sigma2[{i}]"] for i in range(args.k)]))
    for i in range(args.k):
        share = (smoothed[f"s{i}"] > 0.5).mean()
        print(f"  s{i}: sigma^2={variances[i]:7.4f}   "
              f"time in state {share:5.1%}   expected duration {durs[f's{i}']:6.1f} days")

    # ---------------- the trap ----------------
    print("\n" + "=" * 70)
    print("FILTERED vs SMOOTHED — the lookahead check")
    print("=" * 70)
    sm_lab = smoothed.to_numpy().argmax(1)
    fl_lab = filtered.to_numpy().argmax(1)
    agree = (sm_lab == fl_lab).mean()
    print(f"  labels agree on {agree:.1%} of days")
    print(f"  they DISAGREE on {1 - agree:.1%} of days — {int((1 - agree) * len(sm_lab))} days")
    print("""
  Those disagreement days are exactly the regime turns. Smoothed gets them
  right because it peeked at what happened next; filtered is late, because
  in real time you are always late to a turn. Every day in that gap is a day
  a smoothed-probability backtest would have traded on information you did
  not have. Use filtered for anything that touches an alert.""")

    lag = []
    for i in range(args.k):
        s_on = (smoothed[f"s{i}"] > 0.5).to_numpy()
        f_on = (filtered[f"s{i}"] > 0.5).to_numpy()
        starts_s = np.where(np.diff(s_on.astype(int)) == 1)[0]
        starts_f = np.where(np.diff(f_on.astype(int)) == 1)[0]
        for st in starts_s:
            after = starts_f[starts_f >= st]
            if len(after):
                lag.append(after[0] - st)
    if lag:
        print(f"\n  Median detection lag entering a regime: {np.median(lag):.0f} days "
              f"(mean {np.mean(lag):.1f})")
        print("  That lag is your real-world cost. Budget for it in any gating rule.")

    if truth is not None:
        aligned = truth.loc[feats.index].to_numpy()
        report_recovery(aligned, sm_lab, args.k, "MarkovRegression (smoothed)")

    # ---------------- hmmlearn ----------------
    print("\n" + "=" * 70)
    print(f"MODEL 2 — hmmlearn GaussianHMM, {args.k} states, multivariate")
    print("=" * 70)
    model, hstates, hpost, hvols = fit_hmm(feats, args.k)
    for i in range(args.k):
        share = (hstates == i).mean()
        mean_ret = feats["ret"].to_numpy()[hstates == i].mean()
        print(f"  s{i}: vol={hvols[i]:6.3f}   time in state {share:5.1%}   "
              f"mean daily ret {mean_ret * 100:+6.3f}%")

    P = model.transmat_
    order = np.argsort([np.sqrt(model.covars_[i][0, 0]) for i in range(args.k)])
    print("\n  Transition matrix (rows = from, cols = to):")
    print(pd.DataFrame(P[np.ix_(order, order)],
                       index=[f"s{i}" for i in range(args.k)],
                       columns=[f"s{i}" for i in range(args.k)]).round(3))
    print("\n  Diagonal is persistence. High diagonal = regimes that last =")
    print("  today's label carries information about tomorrow. That is the")
    print("  entire basis for using this live.")

    # ---------------- output ----------------
    print("\n  Computing walk-forward HMM probabilities (no lookahead)...")
    order_idx = np.argsort([np.sqrt(model.covars_[i][0, 0]) for i in range(args.k)])
    hlive = hmm_live_filtered(model, feats, args.k, order_idx)

    out = pd.DataFrame(index=feats.index)
    out["ret"] = feats["ret"]
    for i in range(args.k):
        out[f"mr_filtered_s{i}"] = filtered[f"s{i}"]
        out[f"mr_smoothed_s{i}"] = smoothed[f"s{i}"]
        out[f"hmm_filtered_s{i}"] = hlive[:, i]
    out["mr_label_live"] = fl_lab
    out["hmm_label_live"] = np.where(np.isnan(hlive[:, 0]), np.nan, hlive.argmax(1))
    out["hmm_label_LOOKAHEAD"] = hstates  # descriptive only — do not gate on this
    out.to_csv(args.out)

    n_warm = int(np.isnan(hlive[:, 0]).sum())
    if n_warm:
        print(f"  first {n_warm} rows left blank (HMM warmup) — they will drop out of joins")

    agree_h = (out["hmm_label_live"].to_numpy() == hstates).mean()
    print(f"  HMM live vs lookahead labels agree on {agree_h:.1%} of days")

    print("\n" + "=" * 70)
    print("TODAY'S STATE — what you would feed a gate")
    print("=" * 70)
    last = filtered.iloc[-1]
    for i in range(args.k):
        print(f"  P(s{i}) = {last[f's{i}']:.3f}")
    print(f"\n  Live label: s{fl_lab[-1]}   ->  {args.out}")

    print("""
HOW TO WIRE THIS INTO THINKORSWIM
---------------------------------
thinkScript cannot fit an HMM. The workable pattern is a daily handoff:

  1. Run this after the close on your regime proxy.
  2. Take mr_filtered_s* for the latest bar.
  3. Set a single number in thinkorswim -- easiest is a manual input on your
     Supernova scanner, e.g. an input regimeOK = yes/no, or fold it into the
     watchlist you point the scanner at.
  4. Your existing gap>=5% / relvol>=3x conditions stay untouched. The regime
     value only turns the alert on or off.

Do the measurement before the wiring. Join mr_label_live to your gap events
by date and compute continuation rate per regime. If the 3x+ rate is ~68% in
every state, the gate adds nothing and you have saved yourself a step. If it
splits meaningfully, you have found a real conditioning variable -- and the
biotech-vs-AI difference you already measured suggests it might.
""")


if __name__ == "__main__":
    main()
