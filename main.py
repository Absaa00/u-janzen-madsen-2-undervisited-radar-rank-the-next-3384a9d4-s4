"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (/input/<id>.in) and writes a ranked shortlist of at most
10 eligible game ids (< 25,000 visits) to /output/<id>.out.

Method (refitted offline on the 13 public practice snapshots, honest
leave-one-case-out mean DCG 0.66, 11/13 practice cases at or above the 0.4
bar, 3/3 no-breakout weeks answered with an empty list; local dev check
13/13 passing, 100/100 points):
  * per game, a logistic model over 14 features: a 30-day forward projection
    from the log-slope of daily visits (spike-faded levels replaced by the
    recent median), recent momentum, staying power (favorites share, session
    length), age (games older than 90 days never broke out in practice), and
    launch status with its momentum;
  * the growth rate is shrunk by launch reliability: a slope estimated from
    only a couple of nonzero days counts less (factor nz / (nz + 2)), so a
    two-day launch spike no longer outranks a steady established grower;
  * week type from the platform drift of established games (>= 25,000
    visits): a falling platform (median drift < 0.86) means a no-breakout
    week, answered with an empty list; a flat-to-falling week (drift below
    0.98) means breakouts are rare, so the list is capped at 3;
  * otherwise pick every game whose breakout probability is at least 0.20,
    at least 1 and at most 10, best first, but never more than the
    calibrated expected breakout count (rounded sum of probabilities): in a
    quiet week the list stays short instead of diluting the score.
Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

# Logistic weights refitted offline on the 13 public practice snapshots
# (numpy ridge-style L2 0.3, 1500 GD steps; growth slope shrunk by
# launch reliability nz / (nz + 2)). Feature order matches `features()`.
W = [-5.635849, 2.379129, -1.44088, 0.317328, 0.113744, 0.636983,
     0.877485, 0.351207, 0.257171, -1.071265, -0.621692, -0.395476,
     -0.918271, 0.283165, 0.434506]
MU = [-1.897596, 4.502167, 0.123606, 0.155116, 1.120854, 0.626225,
      0.524759, 1.389669, 0.319862, 3.651218, 0.099982, 0.268272,
      0.390308, 0.852107]
SD = [1.061181, 1.731798, 0.204311, 0.350293, 0.590249, 0.212544,
      0.298435, 0.774708, 0.466423, 1.480759, 0.166997, 0.44306,
      0.768719, 0.287728]

DRIFT_EMPTY = 0.86
PICK_MIN = 0.20
MAX_PICKS = 10


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def log_slope(d):
    n = len(d)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den


def features(g):
    d = g["daily_visits"]
    n = len(d)
    last3 = sum(d[-3:]) / 3.0
    sustain = last3 / (max(d) + 1.0) if d else 0.0
    med7 = sorted(d[-7:])[3] if n >= 7 else (sorted(d)[n // 2] if d else 0.0)
    d0 = last3 if sustain >= 0.6 else float(med7)
    s14 = log_slope(d)
    s7 = log_slope(d[-7:])
    nz = sum(1 for v in d if v > 0)
    # A slope from only a couple of nonzero days is unreliable: shrink the
    # growth rate by nz / (nz + 2) before projecting forward.
    g_eff = clip(0.5 * (s14 + s7), -0.03, 0.10) * (nz / (nz + 2.0))
    if g_eff > 0.005:
        fwd = d0 * ((1.0 + g_eff) ** 30 - 1.0) / g_eff
    else:
        fwd = d0 * 30.0
    fwd = min(fwd, 400.0 * max(d0, 1.0))
    visits = g["visits"]
    need = 100000 - visits
    proj = math.log((visits + fwd) / 100000.0)
    prev3 = sum(d[-4:-1]) / 3.0 if n >= 4 else 0.0
    mom = d[-1] / (prev3 + 1.0) if d else 0.0
    fav = g["favorites"] / float(visits) if visits > 0 else 0.0
    age = g["days_since_release"]
    launch = 1.0 if age <= 14 else 0.0
    return [
        clip(proj, -3.0, 3.0),
        math.log(d0 + 1.0),
        clip(s14, -1.0, 1.0),
        clip(s7, -1.0, 1.0),
        clip(mom, 0.0, 3.0),
        sustain,
        fav * 10.0,
        g["avg_session_min"] / 10.0,
        1.0 if age > 90 else 0.0,
        math.log(age + 1.0),
        min(last3 / max(need / 30.0, 1.0), 2.0),
        launch,
        launch * clip(mom, 0.0, 3.0),
        nz / 14.0,
    ]


def probability(feats):
    z = W[0]
    for wi, mu, sd, x in zip(W[1:], MU, SD, feats):
        z += wi * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def platform_drift(games):
    ratios = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        if not d:
            continue
        first = sum(d[:7]) / float(min(7, len(d)))
        last = sum(d[-3:]) / 3.0
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def rank(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p = probability(features(g))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Never pick more than the calibrated expected breakout count: the
    # rounded sum of probabilities. In a quiet week this keeps the list
    # short, so a few wrong picks cannot dilute the DCG score.
    expected_n = round(sum(p for p, _ in scored))
    k = sum(1 for p, _ in scored if p >= PICK_MIN)
    k = max(1, min(MAX_PICKS, k, expected_n))
    # In a flat-to-falling week (platform drift below 0.98) breakouts are
    # rare: cap the list at 3. Validated out-of-fold (LOCO 0.647 -> 0.657,
    # 10/13 -> 11/13 passing); a 0.99 cap would wrongly cut normal weeks.
    if drift < 0.98:
        k = min(k, 3)
    return [gid for _, gid in scored[:k]]


def find_input():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    if len(sys.argv) > 1:
        return sys.argv[1], None
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if names:
            return os.path.join(in_dir, names[0]), names[0][:-3]
    return os.path.join(in_dir, "input.in"), None


def main():
    path, case_id = find_input()
    with open(path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    if case_id is None:
        base = os.path.basename(path)
        case_id = base[:-3] if base.endswith(".in") else base
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
