# Archival

Superseded versions, kept for provenance. **Do not run these.**

Known defects fixed in the current `regime_filter.py`:

- `hmm_label` was computed with `predict`/`predict_proba` over the full
  sequence, so it contains lookahead. Not valid for gating or backtests.
- The first 30 rows of walk-forward HMM probabilities were left as zeros,
  which argmax'd to a fabricated state-0 label. Now written as blank so
  those rows drop out of joins.
