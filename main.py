"""Undervisited Radar: rank the next Roblox breakout.

For every game in a weekly snapshot whose total visits are still under
25,000, estimate the probability that it passes 100,000 visits within the
next 30 days, then answer with the shortlist that maximises the expected
contest score.

Method
------
* 28 features per game, all computed from the snapshot itself: recent
  visit levels (7/3/1-day means, logged), log-scale growth slopes over
  14 and 7 days, week-over-week and 3d-vs-7d log ratios, volatility and
  one-day spike share, favorites share (raw, logged, and as a z-score
  inside the snapshot), session length (raw and z), age, the share of
  lifetime visits that arrived in the last two weeks, the fraction of
  non-zero days, three damped geometric projections of the next 30 days
  plus a flat projection (each measured against the visits still needed
  to reach 100,000), slope-by-quality interaction terms, and two
  platform-wide drift statistics shared by every game of the snapshot.
* The probability comes from an ensemble of 25 logistic regressions
  fitted on the twelve public practice snapshots (week-level bootstrap
  bags over one shared standardisation); their fitted coefficients are
  the tables MU, SD and BAGS below.
* Shortlist policy: if the platform's median week-over-week drift is
  below -0.09 the week looks dead and the answer is the empty list.
  Otherwise candidates are ordered by probability (ties by id) and the
  list length k in 0..10 with the best expected score wins, where a list
  of length k earns sum_i p_i / log2(i + 1) over a denominator set by the
  expected number of breakouts, the empty list is worth the probability
  that nothing breaks out, prod_i (1 - p_i), and no game with probability
  under 0.02 is ever listed.

The program is deterministic: fixed iteration order everywhere, ties
broken by game id, no randomness, no clock. Standard library only.
"""

import json
import math
import os

VISIT_CAP = 25000            # only games below this may be named
BREAKOUT_AT = 100000.0       # visits a breakout reaches within 30 days
MAX_PICKS = 10
DEAD_WEEK_DRIFT = -0.09      # platform median drift below this -> empty
MIN_PICK_PROB = 0.02
RANK_WEIGHTS = tuple(1.0 / math.log2(i + 2) for i in range(MAX_PICKS))

# Fitted on the twelve practice snapshots: shared standardisation ...
MU = [8.060291, 11.446982, 4.624823, 4.712229, 4.727516, 0.015304, 0.015721, 1.081104, 0.087406, 0.740038, 0.205903, 0.052467, -3.106906, 0.0, 13.89871, 0.0, 3.572775, 0.547756, 0.852258, -2.915963, -3.072348, -3.00826, -3.451369, 0.003821, 0.003841, 0.003571, 0.019825, 0.198322]
SD = [1.31499, 0.071477, 1.50224, 1.546112, 1.571009, 0.086717, 0.129024, 1.931331, 0.399649, 0.791649, 0.183199, 0.029847, 0.582591, 1.0, 7.748136, 1.0, 1.581743, 0.369869, 0.287697, 2.456698, 2.160652, 2.268098, 1.582688, 0.122493, 0.125498, 0.08511, 0.134885, 0.16247]
# ... and the 25 bootstrap bags, each (weights, intercept).
BAGS = [
    ([0.064731, 0.170887, -0.020386, 0.131099, 0.613006, 0.26165, -0.962321, -0.502759, 0.583807, -0.400959, -0.006907, 0.079522, 0.526607, -0.053796, -0.028742, 0.046831, -0.378979, 0.067396, 0.029962, 0.340662, 0.469054, 0.897695, -0.036734, 0.032747, -0.240564, 0.295982, 0.997643, 0.094031], -5.275998),
    ([0.163084, 0.283892, -0.118572, 0.122293, 0.68016, 0.224257, -1.008433, -0.6526, 0.918814, -0.555101, -0.085858, -0.019548, 0.740124, -0.046829, 0.088842, 0.1763, -0.667559, -0.116876, -0.135087, 0.72663, 0.671082, 0.485834, -0.139752, -0.13955, -0.167999, 0.206404, 0.616605, -0.145394], -5.469043),
    ([0.242938, 0.530065, -0.079488, 0.078822, 0.810714, 0.217961, -0.93816, -0.591627, 0.603725, -0.515483, 0.114934, 0.043253, 0.555653, -0.081124, 0.102968, 0.168934, -0.511548, -0.033279, 0.017464, 0.530487, 0.615614, 0.607359, -0.112696, 0.095448, -0.239129, 0.189357, 0.523283, -0.02129], -5.459905),
    ([0.148648, 0.489504, -0.17809, 0.096027, 0.691577, 0.159546, -1.130151, -0.549057, 1.040917, -0.678748, 0.082678, 0.069414, 0.622045, 0.005609, 0.023034, 0.223134, -0.578141, -0.442354, -0.18889, 0.635092, 0.640232, 0.861596, -0.197454, -0.235554, 0.003738, 0.058305, 0.756372, -0.248878], -5.365584),
    ([0.088991, 0.312978, -0.144721, 0.124, 0.595797, 0.166751, -1.019542, -0.423511, 1.023707, -0.573991, -0.058569, 0.062216, 0.619549, 0.094996, 0.002423, 0.053569, -0.468902, -0.37175, -0.126397, 0.600617, 0.590883, 0.808379, -0.160834, -0.318048, 0.000178, 0.159441, 0.762121, -0.013913], -5.38968),
    ([0.161669, 0.245669, -0.065132, 0.150353, 0.640373, 0.220673, -0.917062, -0.475361, 0.82649, -0.563182, -0.112565, 0.084371, 0.552894, -0.019955, 0.008169, 0.063716, -0.464275, -0.104717, -0.147085, 0.510568, 0.556708, 0.702963, -0.084329, -0.082423, -0.120421, 0.240449, 0.731519, -0.151743], -5.416422),
    ([0.171242, 0.305832, -0.06511, 0.123568, 0.754434, 0.123796, -0.797118, -0.292718, 0.722787, -0.561319, -0.088148, 0.041711, 0.299787, 0.047775, 0.095186, 0.072976, -0.370961, -0.109896, -0.031224, 0.50235, 0.573555, 0.527575, -0.085431, 0.116425, -0.112123, 0.270844, 0.82947, -0.125725], -5.427407),
    ([0.121158, 0.208192, -0.136575, 0.018546, 0.540238, 0.255755, -0.933809, -0.630836, 0.585118, -0.302956, 0.077108, -0.005882, 0.480958, 0.042775, 0.136499, 0.128145, -0.662561, 0.181365, -0.109993, 0.420223, 0.492043, 0.982585, -0.152876, -0.032771, -0.269951, 0.279667, 0.622919, 0.021604], -5.677931),
    ([0.112368, 0.387668, 0.064316, 0.218587, 0.467852, 0.223911, -0.790287, -0.322229, 0.603885, -0.417078, -0.215175, 0.02796, 0.496139, 0.098802, -0.006597, -0.003178, -0.150782, -0.022951, 0.11032, 0.424026, 0.431714, 0.601823, 0.03522, -0.009301, -0.142832, 0.164197, 0.457775, 0.293313], -5.393078),
    ([0.145763, 0.31919, -0.082717, 0.148333, 0.619196, 0.125514, -0.890551, -0.317158, 0.884776, -0.572903, -0.027157, 0.098523, 0.430729, 0.05005, 0.054832, 0.110153, -0.436564, -0.238652, -0.12302, 0.518252, 0.535411, 0.662542, -0.100299, -0.166835, -0.021189, 0.145407, 0.895366, -0.09158], -5.43167),
    ([0.07605, 0.209415, -0.121968, 0.060559, 0.550206, 0.269785, -0.957644, -0.699334, 0.692749, -0.289854, 0.033317, -0.006811, 0.549201, 0.057558, 0.085498, 0.123051, -0.605925, 0.050081, -0.02853, 0.424313, 0.491694, 0.890401, -0.137362, -0.066292, -0.252966, 0.229579, 0.589514, 0.084813], -5.474116),
    ([0.136379, 0.280729, -0.094479, 0.094483, 0.588807, 0.17803, -0.805512, -0.440101, 0.72066, -0.424584, -0.013375, 0.025488, 0.423544, 0.091922, 0.091896, 0.142617, -0.519474, -0.067105, -0.098381, 0.494746, 0.520678, 0.630552, -0.111307, -0.120804, -0.112718, 0.195447, 0.874181, -0.090813], -5.499614),
    ([0.283836, 0.523313, -0.082224, 0.161342, 0.660091, 0.308313, -0.872894, -0.495165, 0.933249, -0.616767, -0.124268, 0.038635, 0.550776, 0.153628, 0.011096, 0.092855, -0.549631, -0.444989, -0.23136, 0.60644, 0.613135, 0.505241, -0.110175, -0.276851, 0.003389, 0.116361, 0.8453, -0.117241], -5.444783),
    ([0.148346, 0.263696, -0.080056, 0.099897, 0.652866, 0.161808, -0.774468, -0.285375, 0.687391, -0.531261, -0.090694, 0.073203, 0.370482, 0.070445, 0.020141, 0.050343, -0.372912, -0.091673, -0.120704, 0.480876, 0.540091, 0.661942, -0.096971, -0.053014, -0.044551, 0.256622, 0.902612, -0.170896], -5.432599),
    ([0.163502, 0.461313, -0.111733, 0.113468, 0.537708, 0.285201, -0.860724, -0.601756, 0.858964, -0.413201, -0.004986, 0.102405, 0.501866, 0.114736, 0.066212, 0.14987, -0.573041, -0.340968, -0.151395, 0.468416, 0.501194, 0.708754, -0.132173, -0.246793, -0.035529, 0.034587, 0.857756, 0.101617], -5.422636),
    ([0.131389, 0.159304, -0.119143, 0.122379, 0.532846, 0.247665, -0.812963, -0.612492, 0.921288, -0.489123, -0.09015, 0.041045, 0.584191, 0.070837, 0.036645, 0.148329, -0.686856, -0.168417, -0.272698, 0.516278, 0.527146, 0.673256, -0.12969, -0.332804, -0.047657, 0.164061, 0.866955, -0.013752], -5.527781),
    ([0.264107, 0.483981, -0.010716, 0.153603, 0.721415, 0.228137, -0.823205, -0.450924, 0.634521, -0.534096, -0.141794, -0.014765, 0.619987, -0.063545, 0.089631, 0.149408, -0.39212, -0.037759, 0.011672, 0.660905, 0.641709, 0.313447, -0.047072, 0.069881, -0.196194, 0.193604, 0.402856, 0.12819], -5.538766),
    ([0.185213, 0.392439, -0.188063, 0.015503, 0.742691, 0.164019, -1.006891, -0.586337, 0.766888, -0.558472, 0.094505, 0.04965, 0.511837, -0.014865, 0.108373, 0.210072, -0.662154, -0.130914, -0.132331, 0.588148, 0.636741, 0.79888, -0.206974, -0.042753, -0.168766, 0.182858, 0.689305, -0.161042], -5.495228),
    ([0.176023, 0.329365, -0.22738, 0.016988, 0.675348, 0.219845, -1.043828, -0.692407, 0.920418, -0.531976, 0.079374, 0.088904, 0.480323, 0.044759, 0.146215, 0.181002, -0.766152, -0.242428, -0.198412, 0.51362, 0.593382, 0.956369, -0.238656, -0.157035, -0.119797, 0.137432, 0.743061, -0.121049], -5.503971),
    ([0.073793, 0.32028, -0.094651, 0.185371, 0.626034, 0.176892, -1.070913, -0.418351, 1.07292, -0.629269, -0.136435, 0.125382, 0.629176, 0.055034, -0.083545, 0.018449, -0.343798, -0.394073, -0.138388, 0.565864, 0.58082, 0.846279, -0.113597, -0.304905, 0.028786, 0.174214, 0.722095, 0.12248], -5.284862),
    ([0.269485, 0.51162, -0.156921, 0.048823, 0.706234, 0.286527, -0.973762, -0.639528, 0.77873, -0.500121, 0.032839, 0.010532, 0.571988, 0.06337, 0.104338, 0.166061, -0.636132, -0.236624, -0.12404, 0.624006, 0.645669, 0.626352, -0.18419, -0.083547, -0.167436, 0.150747, 0.647996, -0.08584], -5.495865),
    ([0.15455, 0.289076, -0.04044, 0.082826, 0.691291, 0.188079, -0.796237, -0.439983, 0.472438, -0.42828, 0.079271, 0.040905, 0.369481, -0.017387, 0.090299, 0.068284, -0.474162, 0.182749, -0.014208, 0.352641, 0.484306, 0.790832, -0.062948, 0.142061, -0.248489, 0.33584, 0.760276, -0.089454], -5.545703),
    ([0.210303, 0.470825, -0.060195, 0.123579, 0.678413, 0.204742, -0.845127, -0.572721, 0.704353, -0.472984, 0.02518, 0.020491, 0.496703, -0.000131, 0.108008, 0.256981, -0.544194, -0.041405, -0.109176, 0.56279, 0.574135, 0.494785, -0.088583, -0.036872, -0.150901, 0.119729, 0.855874, -0.1811], -5.572896),
    ([0.23431, 0.440701, -0.150289, 0.059189, 0.668335, 0.245203, -0.880433, -0.57499, 0.793904, -0.528069, 0.046881, 0.022669, 0.442555, 0.117421, 0.104917, 0.182745, -0.644174, -0.227957, -0.211194, 0.525384, 0.580163, 0.703605, -0.170362, -0.155507, -0.067394, 0.118221, 0.901277, -0.208285], -5.514951),
    ([0.195807, 0.494808, -0.164317, 0.050667, 0.653265, 0.263832, -1.035507, -0.675614, 0.813667, -0.431417, 0.072195, 0.002576, 0.542137, 0.092603, 0.086594, 0.200097, -0.612918, -0.205805, -0.09181, 0.527235, 0.579239, 0.836709, -0.187823, -0.097323, -0.139517, 0.102107, 0.742369, -0.155391], -5.456798),
]


# ---------------------------------------------------------------------------
# Feature extraction. The vector layout is fixed:
#   0 log visits        1 log visits still needed   2 log mean visits, 7d
#   3 log mean, 3d      4 log visits, last day      5 log slope, 14d
#   6 log slope, 7d     7 log week/week             8 log 3d vs 7d
#   9 coef. of var.    10 biggest-day share        11 favorites share
#  12 log fav. share   13 fav. share z             14 session minutes
#  15 session z        16 log age in days          17 last-14d share
#  18 non-zero days    19-21 log projections       22 log flat projection
#  23 slope x fav z    24 slope x session z        25 slope14 x session z
#  26 platform drift (median)                     27 platform drift (sum)
# ---------------------------------------------------------------------------

def _line_slope(xs, ys):
    """Ordinary least squares slope; 0.0 when it is not defined."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den != 0.0 else 0.0


def _growth_slope(daily, first, last):
    """Slope of log daily visits over day indices [first, last).

    Only positive days carry a log; with fewer than three of them the
    slope is reported as None so callers can fall back.
    """
    xs = []
    ys = []
    for i in range(first, last):
        v = daily[i]
        if v > 0.0:
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return None
    return _line_slope(xs, ys)


def _project_month(daily, rate_cap, damp):
    """Total visits over the next 30 days under a damped log-linear trend.

    The fitted daily growth rate is clipped, then shrunk by `damp` after
    every simulated day, so a hot streak cools geometrically instead of
    compounding unchecked for a month.
    """
    n = len(daily)
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0.0:
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return float(daily[-1] * 30) if n else 0.0
    slope = _line_slope(xs, ys)
    if slope > rate_cap:
        slope = rate_cap
    elif slope < -0.25:
        slope = -0.25
    # Anchor the trend line on the last positive day, read it at day n-1.
    level = ys[-1] + slope * ((n - 1) - xs[-1])
    cur = math.exp(level)
    total = 0.0
    rate = slope
    for _ in range(30):
        rate *= damp
        cur *= math.exp(rate)
        total += cur
    return total


def _own_features(game):
    """Features of one game that need nothing else from the snapshot."""
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(daily)
    visits = float(game.get("visits") or 0)
    favs = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0.0)
    age = float(game.get("days_since_release") or 1)
    if age < 1.0:
        age = 1.0
    needed = BREAKOUT_AT - visits
    if needed < 1.0:
        needed = 1.0

    total = sum(daily)
    win7 = daily[-7:] if n >= 7 else daily
    win3 = daily[-3:] if n >= 3 else daily
    head7 = daily[:7] if n >= 7 else daily
    mean7 = sum(win7) / len(win7) if win7 else 0.0
    mean3 = sum(win3) / len(win3) if win3 else 0.0
    mean_first7 = sum(head7) / len(head7) if head7 else 0.0
    last_day = daily[-1] if n else 0.0
    mean_all = total / n if n else 0.0
    if n and mean_all > 0.0:
        spread = math.sqrt(sum((v - mean_all) ** 2 for v in daily) / n)
        cv = spread / mean_all
    else:
        cv = 0.0
    spike = (max(daily) / total) if total > 0.0 else 0.0

    s14 = _growth_slope(daily, 0, n)
    slope14 = 0.0 if s14 is None else max(-0.3, min(0.45, s14))
    s7 = _growth_slope(daily, max(0, n - 7), n)
    slope7 = slope14 if s7 is None else max(-0.3, min(0.45, s7))

    log_needed = math.log(needed)
    proj_a = _project_month(daily, 0.30, 0.995)
    proj_b = _project_month(daily, 0.30, 0.97)
    proj_c = _project_month(daily, 0.18, 0.99)

    return {
        "log_visits": math.log1p(visits),
        "log_needed": log_needed,
        "log_last7": math.log1p(mean7),
        "log_last3": math.log1p(mean3),
        "log_last1": math.log1p(last_day),
        "slope14": slope14,
        "slope7": slope7,
        "log_ratio73": math.log((mean7 + 1.0) / (mean_first7 + 1.0)),
        "log_ratio37": math.log((mean3 + 1.0) / (mean7 + 1.0)),
        "cv": cv,
        "spike": spike,
        "fav_share": (favs / visits) if visits > 0.0 else 0.0,
        "log_fav_share": math.log((favs + 1.0) / (visits + 20.0)),
        "sess": sess,
        "log_age": math.log(age),
        "recent_share": (total / visits) if visits > 0.0 else 1.0,
        "nz_frac": (sum(1 for v in daily if v > 0.0) / n) if n else 0.0,
        "log_proj_a": math.log1p(proj_a) - log_needed,
        "log_proj_b": math.log1p(proj_b) - log_needed,
        "log_proj_c": math.log1p(proj_c) - log_needed,
        "log_flat": math.log1p(mean7 * 30.0) - log_needed,
    }


def _platform_drift(games):
    """(median, aggregate) log ratio of last-7d to first-7d visits.

    Only games with a full 14-day history vote. A falling platform is
    the signature of a week in which nothing breaks out.
    """
    ratios = []
    sum_first = 0.0
    sum_last = 0.0
    for game in games:
        d = game.get("daily_visits") or []
        if len(d) >= 14:
            f = float(sum(d[:7]))
            l = float(sum(d[-7:]))
            sum_first += f
            sum_last += l
            if f > 0.0:
                ratios.append(math.log((l + 1.0) / (f + 1.0)))
    if not ratios:
        return 0.0, 0.0
    ratios.sort()
    m = len(ratios)
    if m % 2:
        med = ratios[m // 2]
    else:
        med = 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])
    agg = math.log((sum_last + 1.0) / (sum_first + 1.0)) \
        if sum_first > 0.0 else 0.0
    return med, agg


def _mean_sd(values):
    if not values:
        return 0.0, 1.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    sd = math.sqrt(var)
    return mean, (sd if sd > 0.0 else 1.0)


def _snapshot_vectors(games):
    """One 28-number feature vector per game, in snapshot order."""
    drift_med, drift_agg = _platform_drift(games)
    own = [_own_features(g) for g in games]
    small = [i for i, g in enumerate(games)
             if float(g.get("visits") or 0) < VISIT_CAP]
    fav_m, fav_s = _mean_sd([own[i]["fav_share"] for i in small])
    ses_m, ses_s = _mean_sd([own[i]["sess"] for i in small])
    vectors = []
    for o in own:
        fav_z = (o["fav_share"] - fav_m) / fav_s
        sess_z = (o["sess"] - ses_m) / ses_s
        vectors.append([
            o["log_visits"], o["log_needed"],
            o["log_last7"], o["log_last3"], o["log_last1"],
            o["slope14"], o["slope7"],
            o["log_ratio73"], o["log_ratio37"],
            o["cv"], o["spike"],
            o["fav_share"], o["log_fav_share"], fav_z,
            o["sess"], sess_z,
            o["log_age"], o["recent_share"], o["nz_frac"],
            o["log_proj_a"], o["log_proj_b"], o["log_proj_c"],
            o["log_flat"],
            o["slope7"] * fav_z, o["slope7"] * sess_z,
            o["slope14"] * sess_z,
            drift_med, drift_agg,
        ])
    return vectors, drift_med


# ---------------------------------------------------------------------------
# Model and shortlist policy
# ---------------------------------------------------------------------------

def _breakout_probability(vec):
    """Mean sigmoid over the 25 fitted bags."""
    z = [(vec[j] - MU[j]) / SD[j] for j in range(len(MU))]
    total = 0.0
    for weights, intercept in BAGS:
        s = intercept
        for j, w in enumerate(weights):
            s += w * z[j]
        if s > 30.0:
            s = 30.0
        elif s < -30.0:
            s = -30.0
        total += 1.0 / (1.0 + math.exp(-s))
    return total / len(BAGS)


def _choose(scored, drift_med):
    """scored: [(game_id, probability)] over the eligible games.

    Returns the expected-score-optimal prefix of the probability order,
    or [] when the week looks dead or silence beats every list.
    """
    if drift_med < DEAD_WEEK_DRIFT or not scored:
        return []
    scored.sort(key=lambda item: (-item[1], item[0]))
    # The empty list scores 1 exactly when nothing breaks out, so its
    # expected value is the chance that every candidate misses.
    silence = 1.0
    total_p = 0.0
    for _, p in scored:
        silence *= (1.0 - p)
        total_p += p
    expected_breakouts = int(round(total_p))
    if expected_breakouts < 1:
        expected_breakouts = 1
    elif expected_breakouts > MAX_PICKS:
        expected_breakouts = MAX_PICKS
    best_len = 0
    best_value = silence
    gain = 0.0
    for k in range(1, MAX_PICKS + 1):
        if k > len(scored) or scored[k - 1][1] < MIN_PICK_PROB:
            break
        gain += scored[k - 1][1] * RANK_WEIGHTS[k - 1]
        span = k if k > expected_breakouts else expected_breakouts
        denom = sum(RANK_WEIGHTS[:span])
        value = gain / denom
        if value > best_value:
            best_value = value
            best_len = k
    return [gid for gid, _ in scored[:best_len]]


def rank_snapshot(games):
    vectors, drift_med = _snapshot_vectors(games)
    scored = []
    for game, vec in zip(games, vectors):
        if float(game.get("visits") or 0) < VISIT_CAP:
            scored.append((str(game.get("id")), _breakout_probability(vec)))
    return _choose(scored, drift_med)


# ---------------------------------------------------------------------------
# Driver: one case per run in the grader; locally, every .in file present.
# ---------------------------------------------------------------------------

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    jobs = [name for name in names if name.endswith(".in")]
    if not jobs:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in jobs:
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            snapshot = json.load(f)
        games = snapshot.get("games") or []
        picks = rank_snapshot(games)
        answer = json.dumps({"ranked": picks})
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(answer)


if __name__ == "__main__":
    main()
