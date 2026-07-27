# quantresearchv2

Gap-continuation study. When a small-cap stock opens sharply higher,
does the move continue through the session or fade?

**Result:** relative volume produces a monotonic ~36-point swing in
continuation rate, replicated independently across small-cap biotech
and small-cap AI/quantum. Market regime, tested against it on 2,977
labeled events with power to detect 5.2pp, produces no effect.

## Pipeline

| script | does |
|---|---|
| `export_gap_events.py` | pulls daily bars, writes one row per gap event to `data/clean/`, quarantines bad rows to `data/quarantine/` with a reason |
| `fetch_proxy.py` | pulls daily bars for the regime proxy |
| `regime_filter.py` | fits MarkovRegression + Gaussian HMM, writes walk-forward (no-lookahead) regime labels |
| `join_regime_gaps.py` | joins labels to gap events, tests whether continuation splits by regime |
| `gap_exit_sweep.py` | sweeps stop/target exit rules (needs intraday bars — not yet collected) |
| `gap_diagnostics.py` | V1 diagnostics: outliers, baselines, clustering, concentration |

## Definitions

- gap = `Open / prev_Close - 1`, events are gaps >= 3%
- continuation = `Close > Open`, flat prints excluded
- `vol_x` = `Volume / Volume.shift(1).rolling(20).mean()` — the shift
  matters: without it a gap day's own volume sits in its own average

## Reproduce
## Known limits

- Exit side unmeasured. "Continuation" is one exit rule (hold to close).
- The 3.5-year window contains the earlier 2-year window; not independent
  out-of-sample confirmation.
- AI basket's low-volume floor drifts upward year over year.
