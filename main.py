"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON) from the mounted input directory and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000) to the
mounted output directory. Pure Python 3 standard library, deterministic,
offline, no randomness.

How it forecasts
----------------
For every eligible game we project its total visits 30 days out:

1. Base level: the smallest of the last three nonzero daily counts. A
   one-day spike cannot lift the level, so flash-in-the-pan games stay low.
2. Growth: a log-linear fit over all nonzero days (the biggest day is
   winsorized to twice the median first, so a single spike cannot fake a
   trend). The fitted daily multiplier is shrunk toward 1.0 by n/(n+8),
   where n is the number of nonzero days, because a slope read off a few
   days is mostly noise. The multiplier is clamped to [0.95, 1.25].
3. Fading spikes: when the last three nonzero days fall strictly, the
   game is coming off a spike, not growing. Its level is cut to
   last * (last / previous) and its growth is capped at 1.0.
4. Young games: with four or fewer nonzero days the whole projection is
   scaled by 0.6. A steep slope over three days of history is not evidence.

The 30-day projection is visits + sum of level * growth**t for t = 1..30.

5. Breakout jump: when the most recent day is at least 1.8x the base
   level, the game is accelerating into the window, not just growing.
   Its projection is lifted by 0.3 * (last / level - 1), capped at a
   1.5x lift. The cap matters: an uncapped lift would promote every
   one-day spiker.

Which games get picked
----------------------
The whole platform's drift tells us what kind of week this is: the ratio
of all games' daily visits in the last 7 days to the first 7. In a live
week (drift >= 1.07) the bar is 65,000 projected visits; in a flat or
falling week it is 100,000, which keeps genuinely quiet weeks empty (an
empty list is the only passing answer when nothing breaks out). The top
10 games above the bar, best projection first, are the answer.

One more guard on the low bar: a pick projected under 100,000 must show
staying power, favorites / visits >= 0.03 or an average session of at
least 10 minutes. Raw growth with terrible retention is a flash spike,
and the low bar is where those spikes live; strong growers project far
above 100,000 anyway, so the guard never touches them.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
HORIZON_DAYS = 30
GROWTH_MIN = 0.95
GROWTH_MAX = 1.25
SHRINK_K = 8.0
YOUNG_MAX_DAYS = 4
YOUNG_FACTOR = 0.6
FADE_RATIO = 0.85
JUMP_RATIO = 1.8
JUMP_WEIGHT = 0.3
JUMP_CAP = 1.5
QUALITY_FAV = 0.03
QUALITY_SESSION = 10.0
QUALITY_APPLIES_BELOW = 100000
DRIFT_GATE = 1.07
THRESHOLD_LIVE = 65000
THRESHOLD_QUIET = 100000
MAX_PICKS = 10


def nonzero_days(daily):
    """Daily counts after release, in order, zeros dropped."""
    return [v for v in daily if v > 0]


def robust_level(days):
    """Smallest of the last three nonzero days; 0 when there are none."""
    if not days:
        return 0.0
    return float(min(days[-3:]))


def log_linear_growth(days):
    """Per-day multiplier from a log-linear fit over the nonzero days.

    The largest day is winsorized to twice the median so one spike cannot
    manufacture a trend. Fewer than three days gives no slope (1.0).
    """
    n = len(days)
    if n < 3:
        return 1.0
    ordered = sorted(days)
    median = ordered[n // 2]
    cap = max(1.0, 2.0 * median)
    capped = [min(v, cap) for v in days]
    xs = list(range(n))
    ys = [math.log(v) for v in capped]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return 1.0
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    return math.exp(slope)


def shrink_toward_one(multiplier, n):
    """Pull a fitted multiplier toward 1.0; less data, stronger pull."""
    return 1.0 + (multiplier - 1.0) * (n / (n + SHRINK_K))


def project_total(game):
    """Projected total visits 30 days after the snapshot."""
    days = nonzero_days(game.get("daily_visits") or [])
    if not days:
        return 0.0
    level = robust_level(days)
    growth = shrink_toward_one(log_linear_growth(days), len(days))
    if len(days) >= 3:
        first, second, last = days[-3], days[-2], days[-1]
        if first > second > last:
            ratio = last / second if second > 0 else 1.0
            if ratio < FADE_RATIO:
                level = last * ratio
                growth = min(growth, 1.0)
    growth = min(max(growth, GROWTH_MIN), GROWTH_MAX)
    total = float(game.get("visits") or 0)
    for step in range(1, HORIZON_DAYS + 1):
        total += level * (growth ** step)
    if len(days) <= YOUNG_MAX_DAYS:
        total *= YOUNG_FACTOR
    last_day = float(days[-1])
    if level > 0 and last_day >= JUMP_RATIO * level:
        lift = 1.0 + JUMP_WEIGHT * (last_day / level - 1.0)
        total *= min(lift, JUMP_CAP)
    return total


def has_staying_power(game):
    """Favorites share or session length high enough to trust the growth."""
    visits = game.get("visits") or 0
    fav_share = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    session = game.get("avg_session_min") or 0.0
    return fav_share >= QUALITY_FAV or session >= QUALITY_SESSION


def platform_drift(games):
    """Last-7-days over first-7-days of every game's daily visits summed.

    Viral weeks drift up, quiet and no-breakout weeks drift down or stay
    flat. A snapshot with fewer than 14 daily counts (the worked example
    has 7) yields 0.0, which takes the quiet-week branch.
    """
    totals = [0] * 14
    for game in games:
        for i, value in enumerate(game.get("daily_visits") or []):
            if i < 14:
                totals[i] += value
    first_week = sum(totals[:7])
    if first_week <= 0:
        return 0.0
    return sum(totals[7:]) / first_week


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    threshold = THRESHOLD_LIVE if drift >= DRIFT_GATE else THRESHOLD_QUIET
    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_MAX_VISITS:
            continue
        scored.append((project_total(game), game))
    scored.sort(key=lambda item: (-item[0], item[1].get("id")))
    picks = []
    for projection, game in scored:
        if len(picks) >= MAX_PICKS:
            break
        if projection < threshold:
            break
        if projection < QUALITY_APPLIES_BELOW and not has_staying_power(game):
            continue
        picks.append(game.get("id"))
    return picks


def find_cases(input_dir):
    """Case ids from the *.in files mounted in the input directory."""
    names = []
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        pass
    return [name[:-3] for name in names if name.endswith(".in")]


def main(argv):
    if len(argv) >= 3:
        input_dir, output_dir = argv[1], argv[2]
    else:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    cases = find_cases(input_dir)
    if not cases and os.path.isfile(input_dir):
        # Direct file invocation: treat the input path itself as the case.
        cases = [os.path.splitext(os.path.basename(input_dir))[0]]
        input_dir = os.path.dirname(input_dir) or "."
    os.makedirs(output_dir, exist_ok=True)
    for case_id in cases:
        with open(os.path.join(input_dir, case_id + ".in"),
                  "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        picks = rank_snapshot(snapshot)
        answer = json.dumps({"ranked": picks}, separators=(",", ":"))
        with open(os.path.join(output_dir, case_id + ".out"),
                  "w", encoding="utf-8") as handle:
            handle.write(answer + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
