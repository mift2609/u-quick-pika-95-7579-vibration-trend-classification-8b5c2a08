# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mift2609/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mift2609/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun](https://make.fun) bounty **"Vibration Trend
Classification and Onset Estimation"**
([bounty page](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)).

`main.py` (Python 3, standard library only) reads each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) — a JSON object with `timestamps`
(days) and `values` (positive vibration amplitudes) — and writes the
matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`):

```json
{"label": "step_stable", "onset_time": 74.088}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. For a change, `onset_time` estimates when the baseline
first departed (it may fall inside a sampling gap); otherwise it is `null`.

## How it works

- Works in log space (the noise is multiplicative).
- Peels off low "inactive/floor" readings as the lowest well-separated
  value cluster, with a guard so a genuine flat baseline before a steep
  rise is not mistaken for inactivity.
- Applies the brief's `insufficient_data` rules on the active readings:
  fewer than 15 active readings, or an active span under 14 days, or a
  clear upward departure confined to the very end (2–5 elevated readings
  too close to the end to confirm).
- Removes isolated glitches (rolling-median residuals) for estimation,
  then classifies the shape: a spike scan (elevation plus recovery, with
  restart-transient rejection), and a step/rise scan (two-mean split;
  sustained rise vs stable step decided by the post-segment slope).
- Onsets: steps use a median-crossing of the half-height level; rises use
  a smoothed walk-back to the baseline level, cross-checked against the
  kink of a constant-then-linear fit.
- A change is only reported when it is confirmable: at least 6 active
  readings spanning 10 days before the onset and 7 spanning 14 days at or
  after it.
- Fully deterministic; a 30,000-reading case runs in well under the
  1.2 s per-case cap.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## License

MIT — see `LICENSE`.
