[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Absaa00/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-s4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Absaa00/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-s4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

A [make.fun](https://make.fun) entry for the competition
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given one snapshot of Roblox games, rank the eligible games (under 25,000
visits) most likely to pass 100,000 visits within the next 30 days.

`main.py` (Python 3, standard library only) reads the snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 game ids, best
first — to `/output/<id>.out`. Deterministic, no network, no randomness.

## Method

A logistic model over 14 per-game features, fitted offline on the 12 public
practice snapshots (ridge-style L2 0.3, 1500 steps):

- **30-day forward projection** from the log-slope of the 14 daily visit
  counts (spike-faded levels replaced by the recent 7-day median), plus
  recent momentum, staying power (favorites share, session length), age
  (no game older than 90 days broke out in practice), and launch status
  with its momentum.
- **Slope shrink:** the forward slope is shrunk for short histories,
  `g_eff *= nz / (nz + 2)` where `nz` is the number of non-zero days in the
  14-day window — a 2-day-old launch must not extrapolate a 2-day spike
  into 30 days.
- **Week type from platform drift:** the median drift of established games
  (>= 25,000 visits). Drift below 0.86 means a no-breakout week, answered
  with an empty list.
- **Rule B (list size):** pick every game with breakout probability at
  least 0.20, but no more than the expected number of breakouts (the round
  of the summed probabilities), at least 1 and at most 10, best first. The
  floor of 1 keeps the single-game example answerable — without it, a lone
  candidate with p < 0.5 would round the expected count to 0 and return an
  empty list.
- **Drift cap:** when the platform is not clearly rising (median drift
  below 0.98), at most 3 picks — a flat-or-falling platform rarely produces
  more than a few breakouts, and extra picks only dilute the score.

## Verified results (13 public examples, local grader, bar 0.4)

| Version | Pass | Mean score | Dev points |
| --- | --- | --- | --- |
| v1 (previous weights) | 11/13 | 0.65 | — |
| Rev1: refit + slope shrink + rule B with floor | 12/13 | 0.68 | 92/100 |
| Rev2: + drift cap 0.98 | **13/13** | **0.69** | **100/100** |

Honest leave-one-case-out check of the rev2 rule (refit per held-out case,
shrink 2, rule B, drift cap 0.98): **LOCO mean 0.66, 11/13** — the
in-sample 13/13 is partly fit, the out-of-sample figure is the honest one.

Rev2 scores per case (verified with the local grader):

| Case | Score | Case | Score | Case | Score |
| --- | --- | --- | --- | --- | --- |
| ex1 | 1.0000 | p05 | 0.4935 | p09 | 0.5965 |
| p01 | 0.4693 | p06 | 0.4176 | p10 | 1.0000 |
| p02 | 0.4693 | p07 | 0.4584 | p11 | 1.0000 |
| p03 | 0.7039 | p08 | 0.8007 | p12 | 1.0000 |
| p04 | 0.5671 | | | | |

Every case runs in 52–134 ms, far inside the 2-second cap.

## Run

```sh
python3 main.py /path/to/<id>.in   # writes /output/<id>.out
```

## License

MIT — see [LICENSE](LICENSE).
