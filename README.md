# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation".

`main.py` (pure Python 3 standard library) reads a JSON line
`{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

Approach: separate low inactive (floor) readings from active readings via
the largest multiplicative gap in the sorted values; drop isolated
glitches; smooth the active series with a rolling median; apply the
brief's insufficient-data rules A/B first; detect the first sustained
upward departure from the pre-change baseline and classify its shape
(step vs continuing rise vs peak-and-recovery spike); confirm the change
against the brief's count/span requirements, treating unconfirmable
end-of-series departures as `insufficient_data` (rule C / ambiguous zone).
