"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (/input/<id>.in) and writes a ranked shortlist of at most
10 eligible game ids (< 25,000 visits) to /output/<id>.out.

Method (fitted offline on the 12 public practice snapshots, honest
leave-one-case-out mean DCG 0.58, 9/12 practice cases at or above the 0.4
bar, 3/3 no-breakout weeks answered with an empty list):
  * per game, a logistic model over 14 features: a 30-day forward projection
    from the log-slope of daily visits (spike-faded levels replaced by the
    recent median), recent momentum, staying power (favorites share, session
    length), age (games older than 90 days never broke out in practice), and
    launch status with its momentum;
  * week type from the platform drift of established games (>= 25,000
    visits): a falling platform (median drift < 0.86) means a no-breakout
    week, answered with an empty list;
  * otherwise pick every game whose breakout probability is at least 0.20,
    at least 1 and at most 10, best first.
Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

# Logistic weights fitted offline on the 12 public practice snapshots
# (ridge-style L2 0.3, 2000 steps). Feature order matches `features()`.
W = [-5.090876, 1.812308, -1.20687, 0.348983, -0.067985, 0.656081,
     0.803053, 0.3344, 0.236635, -0.877338, -0.580291, -0.142954,
     -0.854096, 0.163769, 0.488667]
MU = [-1.765003, 4.50116, 0.123526, 0.15505, 1.120468, 0.626185,
      0.524672, 1.389871, 0.32, 3.651685, 0.099893, 0.267957,
      0.389608, 0.852258]
SD = [1.174904, 1.73149, 0.204319, 0.350354, 0.590083, 0.212581,
      0.29847, 0.774814, 0.466476, 1.480906, 0.166977, 0.442895,
      0.768143, 0.287697]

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
    g_eff = clip(0.5 * (s14 + s7), -0.03, 0.10)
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
    nz = sum(1 for v in d if v > 0)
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
    k = sum(1 for p, _ in scored if p >= PICK_MIN)
    k = max(1, min(MAX_PICKS, k))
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
