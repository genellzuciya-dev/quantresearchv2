#!/bin/bash
# setup_v2.sh — build the Trading Research V2 folder structure.
# Run once:  bash setup_v2.sh

ROOT="$HOME/Desktop/Trading Research V2"

mkdir -p "$ROOT"/{scripts,data/raw,data/clean,data/quarantine,outputs/{figures,tables},notes,thinkscript}

cat > "$ROOT/data/quarantine/WHY_THIS_EXISTS.md" << 'EOF'
# Quarantine

Rows removed from analysis, never deleted.

V1 lost time to corrupt Yahoo data discovered late: 66 bad rows across SHWZ,
CLVR, and AKAN, with gaps up to +989900% and repeated identical prints. The
cannabis leg had to be withdrawn after the analysis was already written.

Rule for V2: a filter that drops rows writes them here with a reason column.
If a result changes after cleaning, the diff is recoverable and you can say
exactly what was removed and why. That is the difference between a finding
and an unexplained number.

Every file here should have: ticker, date, reason_dropped, rule_id.
EOF

cat > "$ROOT/notes/DECISIONS.md" << 'EOF'
# Decision log

One line per analysis choice, dated. Written when the choice is made, not
after. This is what lets you defend each claim in your own words later.

Format:  YYYY-MM-DD | decision | why | what it would take to reverse

Carried over from V1:
- Continuation is `close > open`, so flat prints count as fades. Measured
  effect: 2.17% of biotech rows, 3.07% of AI. Excluded in final numbers.
- Listed-only filter must actually exclude OTC. V1's version wrongly kept
  SHWZ and MRMD.
- Baselines are per-sector, not pooled. Unconditional close>open runs
  46.7% biotech / 42.8% AI, so raw continuation rates are not comparable
  across sectors without adjustment.
EOF

echo "Created: $ROOT"
find "$ROOT" -type d | sed "s|$HOME/Desktop/||"
