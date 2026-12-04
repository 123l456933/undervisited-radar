"""Rank the next Roblox breakout from one weekly snapshot.

The input is a snapshot of a few hundred Roblox games: total visits,
favorites, average session length, days since release, and the last
14 days of daily visits per game. The output is a ranked shortlist of
at most ten games that are still under 25,000 visits and are judged
most likely to reach 100,000 visits within the next 30 days.

How the judgement is made
--------------------------
Each eligible game is turned into 28 numbers: levels of recent play
(log means of the last 7, 3 and 1 days), growth slopes on the log
scale over 14 and 7 days, ratios between recent windows, how spread
out the last week of real history is, how much of the total came from
a single day, how many players favorite the game (raw, logged and
standardised against the snapshot), how long sessions last (raw and
standardised), the game's age, what share of its lifetime visits fell
in the last two weeks, how many days had any visits at all, three
damped geometric extrapolations of the next month plus a flat one
(each compared with the visits still needed for 100,000), and
interactions between slope and the quality signals, plus two
platform-wide drift numbers that are the same for every game.

A bag of 25 logistic regressions, fitted on the twelve public
practice weeks, turns those numbers into a breakout probability for
each game. The shortlist then follows an expected-score rule: when
the platform as a whole is drifting down hard (median drift below
-0.09) the answer is an empty list; otherwise the list length that
maximises the expected contest score is chosen, weighing each pick's
probability against the score it would cost to be wrong, and no game
below 0.02 probability is ever picked.

The program reads every <id>.in file from $MAKEFUN_INPUT_DIR
(default /input) and writes {"ranked": [...]} to <id>.out in
$MAKEFUN_OUTPUT_DIR (default /output). Standard library only,
deterministic, no network, no randomness.
"""

import json
import math
import os

TARGET_VISITS = 100000.0
ELIGIBLE_BELOW = 25000
MAX_PICKS = 10
MIN_PROB = 0.02
DEAD_WEEK_DRIFT = -0.09
RANK_WEIGHTS = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]

FEATURES = [
    "log_visits", "log_needed",
    "log_last7", "log_last3", "log_last1",
    "slope14", "slope7",
    "log_ratio73", "log_ratio37",
    "cv", "spike",
    "fav_share", "log_fav_share", "fav_z",
    "sess", "sess_z",
    "log_age", "recent_share", "nz_frac",
    "log_proj_a", "log_proj_b", "log_proj_c", "log_flat",
    "slope_x_fav", "slope_x_sess", "slope14_x_sess",
    "plat_med", "plat_agg",
]

# Fitted coefficients (MU, SD and BAGS are defined in the weights
# segment at the end of this file).
MU = [8.060291, 11.446982, 4.624823, 4.712229, 4.727516, 0.015304, 0.015721, 1.081104, 0.087406, 0.294106, 0.205903, 0.052467, -3.106906, 0.0, 13.89871, 0.0, 3.572775, 0.547756, 0.852258, -2.915963, -3.072348, -3.00826, -3.451369, 0.003821, 0.003841, 0.003571, 0.019825, 0.198322]
SD = [1.31499, 0.071477, 1.50224, 1.546112, 1.571009, 0.086717, 0.129024, 1.931331, 0.399649, 0.329076, 0.183199, 0.029847, 0.582591, 1.0, 7.748136, 1.0, 1.581743, 0.369869, 0.287697, 2.456698, 2.160652, 2.268098, 1.582688, 0.122493, 0.125498, 0.08511, 0.134885, 0.16247]
BAGS = [
    [0.132121, 0.126722, 0.079461, 0.173216, 0.504499, 0.296602, -0.492656, -0.423394, 0.371431, -1.307293, 0.270955, 0.061963, 0.493492, -0.06242, -0.018845, 0.061043, 0.046484, -0.031065, 0.374666, 0.361234, 0.441764, 0.882049, 0.059432, 0.074488, -0.296835, 0.366529, 1.008091, 0.095589, -5.410101],
    [0.226447, 0.275215, 0.024049, 0.15604, 0.584323, 0.19288, -0.370074, -0.564613, 0.513272, -1.212253, 0.327412, -0.033445, 0.780678, -0.070892, 0.081925, 0.161012, -0.189072, -0.061966, 0.316062, 0.784782, 0.669789, 0.409351, -0.005611, -0.136054, -0.228641, 0.245522, 0.629596, -0.168845, -5.664291],
    [0.284631, 0.477121, 0.054321, 0.108999, 0.675726, 0.246686, -0.328753, -0.485355, 0.217496, -1.39053, 0.489182, 0.012627, 0.555896, -0.102343, 0.097712, 0.16247, 0.009041, -0.023434, 0.451607, 0.576713, 0.598759, 0.549172, 0.015892, 0.144433, -0.285172, 0.231766, 0.550462, -0.032741, -5.630331],
    [0.133964, 0.389213, 0.002808, 0.189312, 0.577308, 0.061034, -0.462917, -0.3452, 0.721831, -1.137321, 0.273942, 0.029154, 0.74985, -0.046212, 0.019304, 0.229019, 0.016554, -0.311091, 0.316168, 0.661405, 0.600332, 0.768195, -0.025669, -0.264621, -0.05205, 0.100723, 0.805903, -0.267612, -5.630001],
    [0.151063, 0.302727, 0.011413, 0.19999, 0.517709, 0.128784, -0.425698, -0.302752, 0.730796, -1.122057, 0.220104, 0.043037, 0.671061, 0.081169, -0.00098, 0.047977, 0.014981, -0.324339, 0.311118, 0.635399, 0.571494, 0.745448, -0.01537, -0.335604, -0.059176, 0.20882, 0.748939, 0.019788, -5.649573],
    [0.216427, 0.21113, 0.059022, 0.204741, 0.54141, 0.198906, -0.404057, -0.394886, 0.570218, -1.149065, 0.169278, 0.065711, 0.55752, -0.036015, 0.010543, 0.067664, -0.053162, -0.103049, 0.288332, 0.520871, 0.52182, 0.683362, 0.03341, -0.081787, -0.172418, 0.29887, 0.772965, -0.176927, -5.596072],
    [0.213036, 0.258357, 0.057001, 0.16498, 0.669752, 0.13576, -0.297894, -0.244443, 0.423993, -1.181645, 0.317274, 0.018753, 0.277496, 0.042732, 0.083925, 0.073856, 0.022092, -0.102411, 0.424569, 0.506886, 0.540369, 0.508393, 0.03135, 0.143162, -0.05354, 0.269813, 0.820825, -0.110534, -5.573739],
    [0.189766, 0.159444, -0.018318, 0.056548, 0.451396, 0.285247, -0.356096, -0.503203, 0.287621, -1.257907, 0.423863, -0.052496, 0.56716, -0.006676, 0.145756, 0.139989, -0.17318, 0.172534, 0.241258, 0.518966, 0.523107, 0.902435, -0.040717, -0.03443, -0.36519, 0.324499, 0.698535, -0.004542, -5.931638],
    [0.144326, 0.351659, 0.122538, 0.231056, 0.413686, 0.231231, -0.466905, -0.34955, 0.433271, -0.986534, 0.09512, 0.019655, 0.466045, 0.090896, -0.007206, -0.004257, 0.114423, -0.085958, 0.393567, 0.440403, 0.425686, 0.617567, 0.091943, 0.025745, -0.160839, 0.200984, 0.475271, 0.281938, -5.450257],
    [0.168271, 0.262432, 0.051401, 0.217675, 0.543183, 0.062948, -0.38628, -0.211893, 0.648905, -1.040688, 0.207952, 0.073989, 0.481877, 0.019235, 0.05128, 0.114098, -0.003473, -0.194001, 0.327097, 0.525479, 0.502246, 0.641298, 0.026888, -0.18649, -0.039354, 0.179949, 0.917814, -0.106544, -5.619494],
    [0.171162, 0.206754, 0.003969, 0.092385, 0.468561, 0.322779, -0.366499, -0.581134, 0.342488, -1.315855, 0.471316, -0.032977, 0.587316, 0.031018, 0.094267, 0.128103, -0.106045, 0.024474, 0.319783, 0.529766, 0.52915, 0.815241, -0.019678, -0.054981, -0.349798, 0.272291, 0.614994, 0.086263, -5.75234],
    [0.185367, 0.244104, 0.027424, 0.141096, 0.524392, 0.171579, -0.293088, -0.354085, 0.44277, -1.106861, 0.328125, -0.003728, 0.475057, 0.065559, 0.082036, 0.135423, -0.096534, -0.056454, 0.294267, 0.535644, 0.519005, 0.599991, 0.004047, -0.133081, -0.140157, 0.227055, 0.894879, -0.106559, -5.696733],
    [0.327014, 0.494892, 0.050132, 0.208326, 0.589457, 0.278695, -0.345996, -0.43554, 0.617505, -1.099249, 0.221511, 0.055722, 0.547839, 0.173775, 0.012389, 0.091314, -0.147437, -0.403114, 0.226147, 0.5962, 0.576135, 0.499883, 0.014488, -0.302149, -0.020734, 0.152124, 0.82772, -0.099567, -5.642827],
    [0.201089, 0.220661, 0.039322, 0.154831, 0.567804, 0.165211, -0.300762, -0.221104, 0.451185, -1.083929, 0.186665, 0.04588, 0.387338, 0.05451, 0.013162, 0.048945, 0.001208, -0.089534, 0.293009, 0.486604, 0.507478, 0.643901, 0.016468, -0.067974, -0.033227, 0.286161, 0.926061, -0.178867, -5.605836],
    [0.213837, 0.435427, 0.025713, 0.172888, 0.487178, 0.252923, -0.305845, -0.487958, 0.572192, -1.129753, 0.348439, 0.104459, 0.559039, 0.088115, 0.068796, 0.148539, -0.103272, -0.31119, 0.238411, 0.505379, 0.499279, 0.678509, -0.00343, -0.250531, -0.122118, 0.087875, 0.860861, 0.104257, -5.67537],
    [0.185654, 0.142448, 0.023912, 0.188909, 0.472335, 0.200803, -0.264321, -0.496696, 0.640944, -1.112089, 0.203814, 0.023867, 0.660559, 0.035559, 0.041817, 0.149338, -0.223814, -0.12633, 0.142703, 0.556024, 0.520902, 0.637191, 0.004002, -0.352378, -0.12657, 0.212045, 0.88668, -0.019488, -5.78591],
    [0.30578, 0.465975, 0.091724, 0.160509, 0.637515, 0.238411, -0.311689, -0.46453, 0.276176, -1.210065, 0.34746, -0.026346, 0.594179, -0.066891, 0.078516, 0.128595, -0.027174, -0.041093, 0.424001, 0.69493, 0.635408, 0.284507, 0.050682, 0.112416, -0.217467, 0.224288, 0.386142, 0.129394, -5.629977],
    [0.223079, 0.329097, -0.021492, 0.075358, 0.622489, 0.138853, -0.308732, -0.415164, 0.372322, -1.292143, 0.424139, -0.009155, 0.607241, -0.060597, 0.112008, 0.219757, -0.072722, -0.042383, 0.33166, 0.65508, 0.628111, 0.685475, -0.04895, -0.034857, -0.258137, 0.228394, 0.738148, -0.186737, -5.762618],
    [0.219935, 0.261649, -0.044624, 0.09215, 0.583479, 0.195325, -0.300382, -0.491732, 0.524236, -1.333135, 0.431892, 0.042209, 0.595462, -0.011414, 0.160032, 0.202127, -0.138529, -0.148647, 0.264892, 0.574565, 0.586157, 0.83977, -0.066128, -0.15328, -0.250945, 0.200804, 0.789193, -0.123418, -5.859667],
    [0.124894, 0.300742, 0.056925, 0.26617, 0.537485, 0.112407, -0.524291, -0.306615, 0.81575, -1.107127, 0.118072, 0.111729, 0.651953, 0.045152, -0.081682, 0.022916, 0.114053, -0.359169, 0.331304, 0.57661, 0.541839, 0.809724, 0.028417, -0.33415, -0.031323, 0.240734, 0.736071, 0.118076, -5.513799],
    [0.355478, 0.498564, -0.000676, 0.085577, 0.602399, 0.304109, -0.284811, -0.511136, 0.333612, -1.33526, 0.487254, -0.004005, 0.600642, 0.052961, 0.10741, 0.158432, -0.098768, -0.191553, 0.309369, 0.68802, 0.64729, 0.542479, -0.037532, -0.065152, -0.246504, 0.194114, 0.632576, -0.076956, -5.763126],
    [0.204765, 0.20909, 0.05433, 0.121148, 0.55688, 0.246026, -0.352386, -0.348692, 0.26446, -1.235114, 0.273644, 0.011823, 0.369361, -0.034552, 0.079329, 0.062415, -0.091147, 0.123358, 0.333549, 0.373118, 0.453309, 0.774806, 0.029921, 0.156599, -0.215919, 0.37031, 0.780036, -0.090431, -5.663175],
    [0.231024, 0.408745, 0.066714, 0.163993, 0.587512, 0.163753, -0.29795, -0.470474, 0.383665, -1.117551, 0.363532, -0.009304, 0.573153, -0.044978, 0.093222, 0.243545, -0.09684, 0.007318, 0.316965, 0.594063, 0.560423, 0.457027, 0.033015, -0.03391, -0.192836, 0.15525, 0.91923, -0.241283, -5.720255],
    [0.272917, 0.376573, 0.006732, 0.123961, 0.577236, 0.218504, -0.257859, -0.424959, 0.454258, -1.19446, 0.360986, -0.00596, 0.525815, 0.081117, 0.100362, 0.186491, -0.134902, -0.159163, 0.241905, 0.548833, 0.555552, 0.648877, -0.021494, -0.170081, -0.124184, 0.162235, 0.944366, -0.23214, -5.777966],
    [0.249643, 0.443107, -0.006641, 0.102351, 0.552143, 0.255199, -0.350205, -0.509198, 0.420929, -1.295557, 0.465715, -0.02721, 0.624711, 0.053081, 0.087075, 0.200376, -0.043582, -0.149504, 0.31968, 0.595552, 0.582397, 0.744358, -0.038835, -0.095681, -0.235609, 0.158813, 0.794981, -0.179492, -5.749577],
]


def _sigmoid(x):
    """Logistic function, overflow-safe on both tails."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _ols_slope(xs, ys):
    """Least-squares slope of ys against xs; 0.0 when undefined."""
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


def _log_slope(daily, lo, hi):
    """Slope of log daily visits over indices [lo, hi); None when too
    few positive days exist to fit a line."""
    xs = []
    ys = []
    for i in range(lo, hi):
        if daily[i] > 0:
            xs.append(float(i))
            ys.append(math.log(daily[i]))
    if len(xs) < 3:
        return None
    return _ols_slope(xs, ys)


def _project30(daily, rate_cap, damp):
    """Project the next 30 days of visits from a damped log-linear fit.

    The daily growth rate starts at the fitted log slope (clipped) and
    shrinks by `damp` every day, so a hot streak cools geometrically.
    """
    n = len(daily)
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return float(daily[-1]) * 30.0 if n else 0.0
    slope = _ols_slope(xs, ys)
    slope = max(-0.25, min(rate_cap, slope))
    level = math.exp(ys[-1] - slope * xs[-1] + slope * (n - 1))
    total = 0.0
    rate = slope
    for _ in range(30):
        rate *= damp
        level *= math.exp(rate)
        total += level
    return total


def _game_features(g):
    """The 21 per-game features that need no snapshot context.

    A game released fewer than 14 days ago has its daily array padded
    with leading zeros. Those zeros are not days with zero visits, so
    the real history is the last `age` entries: the dispersion window
    reads off it, while the first-week mean and the non-zero share
    keep the raw 14 slots, exactly as the fitted model was trained.
    """
    daily = [float(v) for v in (g.get("daily_visits") or [])]
    n = len(daily)
    visits = float(g.get("visits") or 0)
    favs = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0.0)
    age = float(g.get("days_since_release") or 1)
    if age < 1.0:
        age = 1.0
    needed = max(1.0, TARGET_VISITS - visits)

    hist_start = max(0, n - int(age)) if age < n else 0
    hist = daily[hist_start:]

    total = sum(daily)
    tail7 = daily[-7:] if n >= 7 else daily
    tail3 = daily[-3:] if n >= 3 else daily
    head7 = daily[:7] if n >= 7 else daily
    last7 = sum(tail7) / len(tail7) if tail7 else 0.0
    last3 = sum(tail3) / len(tail3) if tail3 else 0.0
    first7 = sum(head7) / len(head7) if head7 else 0.0
    last1 = daily[-1] if n else 0.0

    window = hist[-7:]
    mean_w = sum(window) / len(window) if window else 0.0
    if window and mean_w > 0.0:
        var = sum((v - mean_w) ** 2 for v in window) / len(window)
        cv = math.sqrt(var) / mean_w
    else:
        cv = 0.0
    spike = (max(daily) / total) if total > 0.0 else 0.0

    s14 = _log_slope(daily, 0, n)
    slope14 = 0.0 if s14 is None else max(-0.3, min(0.45, s14))
    s7 = _log_slope(daily, max(0, n - 7), n)
    slope7 = slope14 if s7 is None else max(-0.3, min(0.45, s7))

    proj_a = _project30(daily, 0.30, 0.995)
    proj_b = _project30(daily, 0.30, 0.97)
    proj_c = _project30(daily, 0.18, 0.99)
    log_needed = math.log(needed)

    return {
        "log_visits": math.log1p(visits),
        "log_needed": log_needed,
        "log_last7": math.log1p(last7),
        "log_last3": math.log1p(last3),
        "log_last1": math.log1p(last1),
        "slope14": slope14,
        "slope7": slope7,
        "log_ratio73": math.log((last7 + 1.0) / (first7 + 1.0)),
        "log_ratio37": math.log((last3 + 1.0) / (last7 + 1.0)),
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
        "log_flat": math.log1p(last7 * 30.0) - log_needed,
    }


def _platform_drift(games):
    """Median and aggregate log ratio of second-week to first-week
    visits, over the games that carry a full 14-day history."""
    ratios = []
    sum_first = 0.0
    sum_last = 0.0
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) >= 14:
            first = float(sum(d[:7]))
            last = float(sum(d[-7:]))
            sum_first += first
            sum_last += last
            if first > 0.0:
                ratios.append(math.log((last + 1.0) / (first + 1.0)))
    if not ratios:
        return 0.0, 0.0
    ratios.sort()
    m = len(ratios)
    if m % 2 == 1:
        med = ratios[m // 2]
    else:
        med = 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])
    agg = math.log((sum_last + 1.0) / (sum_first + 1.0)) \
        if sum_first > 0.0 else 0.0
    return med, agg


def _z_stats(values):
    """Mean and standard deviation; the deviation is floored at 1.0
    so a constant snapshot cannot divide by zero."""
    n = len(values)
    if n == 0:
        return 0.0, 1.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    sd = math.sqrt(var)
    return mean, (sd if sd > 0.0 else 1.0)


def _build_rows(games):
    """Feature vectors for every game, in snapshot order, plus the
    platform median drift shared by the whole snapshot."""
    plat_med, plat_agg = _platform_drift(games)
    raw = [_game_features(g) for g in games]
    elig = [i for i, g in enumerate(games)
            if float(g.get("visits") or 0) < ELIGIBLE_BELOW]
    fav_m, fav_s = _z_stats([raw[i]["fav_share"] for i in elig])
    ses_m, ses_s = _z_stats([raw[i]["sess"] for i in elig])
    rows = []
    for r in raw:
        fav_z = (r["fav_share"] - fav_m) / fav_s
        sess_z = (r["sess"] - ses_m) / ses_s
        row = dict(r)
        row["fav_z"] = fav_z
        row["sess_z"] = sess_z
        row["slope_x_fav"] = r["slope7"] * fav_z
        row["slope_x_sess"] = r["slope7"] * sess_z
        row["slope14_x_sess"] = r["slope14"] * sess_z
        row["plat_med"] = plat_med
        row["plat_agg"] = plat_agg
        rows.append([row[name] for name in FEATURES])
    return rows, plat_med

def _breakout_probability(vec):
    """Mean breakout probability over the 25 fitted bags."""
    total = 0.0
    for w in BAGS:
        z = w[-1]
        for i, x in enumerate(vec):
            z += w[i] * (x - MU[i]) / SD[i]
        total += _sigmoid(max(-30.0, min(30.0, z)))
    return total / len(BAGS)


def _choose_shortlist(ids, probs, plat_med):
    """Expected-score shortlist policy.

    A dead week (platform median drift below the threshold) is
    answered with the empty list. Otherwise the candidates are
    ordered by probability, ties broken by id, and the list length
    that maximises the expected contest score is picked: each extra
    pick adds its probability times its rank weight to the numerator,
    while the denominator grows with the expected number of breakouts
    (at least the list length). The empty list is worth the chance
    that nothing at all breaks out.
    """
    if plat_med < DEAD_WEEK_DRIFT or not ids:
        return []
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    ranked_ids = [ids[i] for i in order]
    ranked_p = [float(probs[i]) for i in order]
    silence = 1.0
    for p in ranked_p:
        silence *= (1.0 - p)
    t_hat = max(1, min(MAX_PICKS, int(round(sum(ranked_p)))))
    best_k, best_e = 0, silence
    gain = 0.0
    for k in range(1, MAX_PICKS + 1):
        if k > len(ranked_p) or ranked_p[k - 1] < MIN_PROB:
            break
        gain += ranked_p[k - 1] * RANK_WEIGHTS[k - 1]
        denom = sum(RANK_WEIGHTS[:max(k, t_hat)])
        e = gain / denom
        if e > best_e:
            best_e, best_k = e, k
    return ranked_ids[:best_k]


def rank_snapshot(snapshot):
    """Rank the snapshot's eligible games by breakout probability."""
    games = snapshot.get("games") or []
    rows, plat_med = _build_rows(games)
    ids = []
    probs = []
    for g, vec in zip(games, rows):
        gid = g.get("id")
        if gid is None:
            continue
        if float(g.get("visits") or 0) >= ELIGIBLE_BELOW:
            continue
        ids.append(str(gid))
        probs.append(_breakout_probability(vec))
    return _choose_shortlist(ids, probs, plat_med)


def _run():
    """Read every <id>.in from the input directory, write <id>.out."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(in_path, encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank_snapshot(snapshot)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")


if __name__ == "__main__":
    _run()
