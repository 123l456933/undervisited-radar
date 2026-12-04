"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON per case from the input directory
(MAKEFUN_INPUT_DIR, default /input), writes {"ranked": [...]} to the
matching file in the output directory (MAKEFUN_OUTPUT_DIR, default /output).

Method
------
For every game under 25,000 visits we estimate the probability that it
passes 100,000 visits within 30 days, with an ensemble of logistic
regressions (25 bags) over hand-built features of the snapshot:

* level and momentum of the 14 daily counts (means of the last 7 / 3 / 1
  days, log-linear slopes, week-over-week ratios),
* three geometric projections of the daily curve that carry the fitted
  growth forward 30 days with different rate caps and fade rates, each
  compared against the visits still needed to reach 100,000,
* staying-power proxies: favorites share and average session length, both
  raw and as within-snapshot z-scores, plus their interaction with the
  recent growth slope,
* shape penalties: coefficient of variation and single-day spike share,
* platform context: the median week-over-week drift of every game in the
  snapshot (established ones included).

The ensemble's weights were fitted offline on the 12 public practice
snapshots shipped in the competition kit (about 2,300 eligible games with
known outcomes) and are embedded below as data.

Picking the list: the score rewards correct picks weighted by rank and
divides by the same weights summed over max(#picks, #breakouts), so extra
picks are free while the list is no longer than the number of breakouts
and costly beyond it. We therefore choose the list length that maximises
the expected score under the model's own probabilities, taking the
expected breakout count as the sum of all probabilities, and we keep the
empty list as a candidate worth the probability that nothing breaks out,
prod(1 - p_i) over all eligible games. On top of that, a week whose
whole platform drifts down hard (median ratio below -0.09, the signature
of the simulated "nothing broke out" weeks, which are weaker than merely
quiet weeks) gets an empty list outright: any pick there scores 0.

Everything is deterministic: fixed weights, sorted iteration, ties broken
by game id. Standard library only.
"""

import json
import math
import os
import sys

# Fitted ensemble (feature order, standardisation, per-bag weights/bias).
_WEIGHTS = json.loads(r"""{"features":["cv","fav_share","fav_z","log_age","log_fav_share","log_flat","log_last1","log_last3","log_last7","log_needed","log_proj_a","log_proj_b","log_proj_c","log_ratio37","log_ratio73","log_visits","nz_frac","plat_agg_ratio","plat_med_ratio","recent_share","sess","sess_z","slope14","slope7","slope7_z","slope_x_fav","slope_x_sess","spike"],"mu":[0.740038,0.052467,0.0,3.572775,-3.106906,-3.451369,4.727516,4.712229,4.624823,11.446982,-2.91646,-3.072845,-3.040107,0.087406,1.081104,8.060291,0.852258,0.198322,0.020148,0.547756,13.89871,0.0,0.015304,0.015721,0.0,0.003821,0.003841,0.205903],"sd":[0.791649,0.029847,1.0,1.581743,0.582591,1.582688,1.571009,1.546112,1.50224,0.071477,2.450416,2.155358,2.212123,0.399649,1.931331,1.31499,0.287697,0.16247,0.135099,0.369869,7.748136,1.0,0.086717,0.129024,1.0,0.122493,0.125498,0.183199],"bags":[{"w":[-0.220389,0.120925,0.083991,-0.190505,0.254741,0.046843,0.285583,0.136828,0.057167,0.092795,0.31321,0.327967,0.551002,0.31446,-0.114653,0.029897,-0.004929,0.375262,0.591574,0.134612,0.037464,0.040045,0.259499,-0.234259,-0.334415,0.026693,-0.01568,-0.126008],"b":-4.861914},{"w":[-0.213182,0.072725,0.03984,-0.197133,0.207515,0.011316,0.364759,0.105339,0.029689,0.228619,0.380613,0.37611,0.33378,0.295926,-0.134095,0.092743,-0.005088,0.136381,0.422886,0.104939,0.145625,0.150749,0.249383,-0.194069,-0.300684,0.165534,-0.034357,-0.068603],"b":-4.832975},{"w":[-0.290187,0.158446,0.146411,-0.161681,0.274936,-0.010672,0.340397,0.153112,-0.000369,0.193782,0.353992,0.352733,0.448927,0.593728,-0.067408,0.024979,-0.041894,0.585399,0.662632,-0.11742,-0.007998,0.043888,0.166241,-0.189644,-0.368046,-0.214856,0.102319,-0.161535],"b":-4.559339},{"w":[-0.269197,0.052425,0.113906,-0.335209,0.347891,-0.061003,0.441759,0.118485,-0.042215,0.335208,0.489136,0.460871,0.323776,0.617062,-0.358529,0.105027,-0.050406,-0.004201,0.420744,-0.081447,0.093912,0.194176,0.300956,-0.294323,-0.428745,-0.103451,-0.026453,-0.054808],"b":-4.674244},{"w":[-0.231757,0.117385,0.117204,-0.178682,0.322653,-0.038758,0.320661,0.122492,-0.028913,0.151644,0.392472,0.376697,0.538212,0.582563,-0.14206,-0.004282,-0.002021,0.144672,0.526526,-0.048115,0.024423,0.075679,0.196944,-0.280883,-0.420386,-0.148947,0.047455,-0.080616],"b":-4.66859},{"w":[-0.363475,0.091928,0.10407,-0.150148,0.325944,0.017188,0.364347,0.151911,0.038622,0.285853,0.462332,0.424468,0.285601,0.442516,-0.113103,0.137152,-0.059148,-0.048552,0.487923,-0.015921,0.019968,0.06842,0.343495,-0.191102,-0.353797,-0.038347,0.039437,-0.275892],"b":-4.766671},{"w":[-0.228005,0.116355,0.139299,-0.205518,0.298326,-0.051584,0.342458,0.099414,-0.037404,0.262254,0.380367,0.382619,0.54631,0.525199,-0.229102,0.028015,0.00957,0.168922,0.512265,-0.054832,0.040688,0.075553,0.238081,-0.301989,-0.376293,-0.093517,-0.00842,-0.045586],"b":-4.66297},{"w":[-0.254203,0.057582,0.034584,-0.361327,0.39646,-0.054002,0.445129,0.11404,-0.035304,0.281274,0.514363,0.471613,0.301244,0.573888,-0.374628,0.09024,-0.047065,0.004513,0.309578,0.022151,0.125974,0.242175,0.307648,-0.283964,-0.459079,-0.063537,-0.055373,-0.05295],"b":-4.681927},{"w":[-0.144375,0.070455,0.069751,-0.26794,0.278813,-0.058502,0.312022,0.061355,-0.048999,0.121365,0.373477,0.376842,0.624254,0.421545,-0.215076,-0.005554,-0.010513,0.102876,0.431327,0.10794,0.134568,0.146949,0.233016,-0.339273,-0.393615,-0.002834,-0.029122,0.031519],"b":-4.78896},{"w":[-0.339933,0.096144,0.067727,-0.070792,0.323648,0.092036,0.293969,0.219552,0.107692,0.082735,0.404084,0.346008,0.258609,0.444573,0.013592,0.07682,0.020528,0.220989,0.337117,0.088198,0.0176,0.038584,0.21694,-0.209311,-0.323973,-0.001032,0.075252,-0.347043],"b":-4.877833},{"w":[-0.34687,0.143119,0.108936,-0.219575,0.339686,-0.032704,0.372339,0.148114,-0.02153,0.156093,0.406666,0.406456,0.531069,0.653933,-0.168287,0.047802,-0.088167,0.19941,0.577044,-0.098792,-0.00647,0.050078,0.232523,-0.257742,-0.431026,-0.187967,0.09756,-0.182959],"b":-4.636957},{"w":[-0.281712,0.112762,0.069153,-0.100259,0.321252,0.051508,0.313039,0.184204,0.062844,0.053043,0.364152,0.342551,0.459812,0.476401,-0.016396,0.03625,0.007824,0.140349,0.391253,0.067207,0.009186,0.022144,0.198164,-0.277158,-0.379583,-0.01758,0.079666,-0.197427],"b":-4.801353},{"w":[-0.289938,0.11803,0.068066,-0.164561,0.229334,0.011609,0.346416,0.137312,0.02359,0.131851,0.37014,0.366522,0.387075,0.442543,-0.013239,0.082555,-0.063326,0.142946,0.537268,-0.005689,0.065942,0.068673,0.218486,-0.205813,-0.325701,0.047677,0.070967,-0.173688],"b":-4.745831},{"w":[-0.251157,0.107936,0.059307,-0.258373,0.288694,-0.064084,0.41653,0.0815,-0.047971,0.28873,0.395275,0.416454,0.564694,0.495615,-0.279332,0.06953,-0.044021,-0.068795,0.47654,-0.001463,0.076507,0.159065,0.259392,-0.302941,-0.439064,-0.000318,-0.033003,0.011799],"b":-4.679809},{"w":[-0.26525,0.141342,0.116017,-0.305478,0.281568,-0.077821,0.367276,0.095865,-0.065785,0.284338,0.403948,0.40281,0.451813,0.61815,-0.207621,0.067839,-0.094885,0.21464,0.573188,-0.172978,0.068101,0.132872,0.232738,-0.223339,-0.399479,-0.213255,0.049609,-0.047268],"b":-4.670103},{"w":[-0.267463,0.094746,0.069537,-0.327773,0.311102,-0.0522,0.39662,0.088348,-0.036395,0.237899,0.421204,0.430791,0.478518,0.478598,-0.338591,0.098263,-0.090637,-0.074907,0.478442,0.033486,0.106002,0.146975,0.320153,-0.273997,-0.401419,-0.018883,-0.046185,-0.052285],"b":-4.729658},{"w":[-0.150698,0.072032,0.092554,-0.245669,0.288432,-0.033108,0.26402,0.073934,-0.018752,0.180469,0.426132,0.379283,0.389521,0.356513,-0.15522,0.043796,-0.055561,0.21908,0.383354,0.105593,0.122951,0.159438,0.283324,-0.238121,-0.331955,-0.054003,-0.022447,-0.040206],"b":-4.931398},{"w":[-0.220723,0.074549,0.052056,-0.279375,0.285138,-0.015905,0.332463,0.088752,-0.0017,0.145097,0.39412,0.390202,0.479688,0.349741,-0.213712,0.066782,-0.061041,0.073939,0.416953,0.142814,0.125717,0.130333,0.296259,-0.271818,-0.347565,0.045594,-0.028932,-0.061379],"b":-4.860707},{"w":[-0.279079,0.114642,0.046985,-0.257787,0.315881,-0.004972,0.36375,0.128711,0.013515,0.246445,0.442871,0.410382,0.265266,0.447142,-0.218887,0.119791,-0.072095,0.083118,0.449271,0.023713,0.100894,0.150297,0.31177,-0.201838,-0.345255,-0.024221,-0.040124,-0.15504],"b":-4.805456},{"w":[-0.155979,0.118858,0.053605,-0.22278,0.258735,-0.023998,0.318598,0.083213,-0.013423,0.146978,0.311012,0.339205,0.609983,0.372381,-0.219947,0.003043,0.014819,0.133971,0.535621,0.106527,0.088067,0.111702,0.230143,-0.276093,-0.392958,0.040852,-0.05818,0.019915],"b":-4.742866},{"w":[-0.295167,0.112519,0.129082,-0.255035,0.241945,-0.037376,0.356484,0.118987,-0.021417,0.304586,0.413248,0.3916,0.315588,0.540824,-0.09251,0.131391,-0.138799,0.071373,0.678296,-0.144638,0.06889,0.124469,0.26187,-0.172563,-0.352107,-0.170486,0.078053,-0.116836],"b":-4.771007},{"w":[-0.271561,0.134741,0.142942,-0.180445,0.287976,-0.012917,0.284628,0.119968,0.0001,0.210055,0.363388,0.354442,0.496959,0.463739,-0.129543,0.044265,-0.052734,0.389969,0.679459,-0.016446,0.000211,0.027497,0.272936,-0.22367,-0.332928,-0.121563,0.02952,-0.160997],"b":-4.734112},{"w":[-0.274381,0.114599,0.077683,-0.136781,0.294313,0.00593,0.347914,0.110565,0.026797,0.316158,0.357774,0.371923,0.517421,0.327014,-0.216766,0.074607,0.034326,0.0192,0.451832,0.069772,0.025947,0.057279,0.317003,-0.252032,-0.377596,0.063012,-0.0788,-0.094136],"b":-4.749067},{"w":[-0.247256,0.12326,0.071068,-0.154034,0.271372,0.047276,0.31698,0.153769,0.055711,0.041643,0.33759,0.351826,0.578276,0.385474,-0.055745,0.029815,0.00725,0.352533,0.6296,0.088674,0.026179,0.020535,0.238627,-0.268356,-0.378415,0.027389,0.04996,-0.150412],"b":-4.779092},{"w":[-0.192492,0.083012,0.098773,-0.258393,0.319913,-0.078746,0.297655,0.073499,-0.068984,0.159541,0.431283,0.402332,0.568089,0.543646,-0.16035,0.011519,-0.056111,0.036329,0.502179,-0.008541,0.097412,0.140452,0.235059,-0.301992,-0.420279,-0.141628,0.030791,-0.021521],"b":-4.772821}]}""")
_FEATURES = _WEIGHTS["features"]
_MU = _WEIGHTS["mu"]
_SD = _WEIGHTS["sd"]
_BAGS = _WEIGHTS["bags"]

_RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]
_PLAT_EMPTY = -0.09
_P_FLOOR = 0.02


def _slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _geo_proj(daily, rate_cap, damp, days=30):
    """Project the next `days` visits: log-linear fit on the positive days,
    slope capped, then step forward shrinking the daily growth rate."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return float(daily[-1] * days) if daily else 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    slope = _slope(xs, ys)
    level = ys[-1] - slope * xs[-1]
    slope = max(-0.25, min(rate_cap, slope))
    last_x = len(daily) - 1
    cur = math.exp(level + slope * last_x)
    tot = 0.0
    r = slope
    for _ in range(days):
        r *= damp
        cur *= math.exp(r)
        tot += cur
    return tot


def _game_features(g):
    d = [float(v) for v in g.get("daily_visits", [])]
    n = len(d)
    visits = float(g.get("visits", 0))
    favs = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0.0))
    age = float(g.get("days_since_release", 1))
    needed = max(1.0, 100000.0 - visits)

    total14 = sum(d)
    last7 = sum(d[-7:]) / 7.0 if n >= 7 else (total14 / n if n else 0.0)
    first7 = sum(d[:7]) / 7.0 if n >= 7 else 0.0
    last3 = sum(d[-3:]) / 3.0 if n >= 3 else (total14 / n if n else 0.0)
    last1 = d[-1] if n else 0.0
    mean14 = total14 / n if n else 0.0
    var = sum((v - mean14) ** 2 for v in d) / n if n else 0.0
    cv = (math.sqrt(var) / mean14) if mean14 > 0 else 0.0
    spike = (max(d) / total14) if total14 > 0 else 0.0
    nz = [v for v in d if v > 0]
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    slope14 = _slope([p[0] for p in pts], [p[1] for p in pts]) if len(pts) >= 3 else 0.0
    pts7 = [(i, math.log(v)) for i, v in enumerate(d[-7:], start=max(0, n - 7)) if v > 0]
    slope7 = _slope([p[0] for p in pts7], [p[1] for p in pts7]) if len(pts7) >= 3 else slope14

    proj_a = _geo_proj(d, 0.30, 0.995)
    proj_b = _geo_proj(d, 0.30, 0.97)
    proj_c = _geo_proj(d, 0.18, 0.99)

    return {
        "log_visits": math.log1p(visits),
        "log_needed": math.log(needed),
        "log_last7": math.log1p(last7),
        "log_last3": math.log1p(last3),
        "log_last1": math.log1p(last1),
        "slope14": max(-0.3, min(0.45, slope14)),
        "slope7": max(-0.3, min(0.45, slope7)),
        "log_ratio73": math.log((last7 + 1.0) / (first7 + 1.0)),
        "log_ratio37": math.log((last3 + 1.0) / (last7 + 1.0)),
        "cv": cv,
        "spike": spike,
        "fav_share": (favs / visits) if visits > 0 else 0.0,
        "log_fav_share": math.log((favs + 1.0) / (visits + 20.0)),
        "sess": sess,
        "log_age": math.log(age),
        "recent_share": (total14 / visits) if visits > 0 else 1.0,
        "nz_frac": (len(nz) / n) if n else 0.0,
        "log_proj_a": math.log1p(proj_a) - math.log(needed),
        "log_proj_b": math.log1p(proj_b) - math.log(needed),
        "log_proj_c": math.log1p(proj_c) - math.log(needed),
        "log_flat": math.log1p(last7 * 30.0) - math.log(needed),
    }


def _snapshot_context(games):
    ratios = []
    tot_first = 0.0
    tot_last = 0.0
    for g in games:
        d = g.get("daily_visits", [])
        if len(d) >= 14:
            f = sum(d[:7])
            l = sum(d[-7:])
            tot_first += f
            tot_last += l
            if f > 0:
                ratios.append(math.log((l + 1.0) / (f + 1.0)))
    ratios.sort()
    med = ratios[len(ratios) // 2] if ratios else 0.0
    agg = math.log((tot_last + 1.0) / (tot_first + 1.0)) if tot_first > 0 else 0.0
    return med, agg


def _zstats(vals):
    n = len(vals)
    if n == 0:
        return 0.0, 1.0
    m = sum(vals) / n
    v = sum((x - m) ** 2 for x in vals) / n
    s = math.sqrt(v)
    return m, (s if s > 0 else 1.0)


def _build_rows(games):
    med, agg = _snapshot_context(games)
    base = [_game_features(g) for g in games]
    elig = [i for i, g in enumerate(games) if float(g.get("visits", 0)) < 25000]
    fav_m, fav_s = _zstats([base[i]["fav_share"] for i in elig])
    ses_m, ses_s = _zstats([base[i]["sess"] for i in elig])
    slp_m, slp_s = _zstats([base[i]["slope7"] for i in elig])
    for f in base:
        f["plat_med_ratio"] = med
        f["plat_agg_ratio"] = agg
        f["fav_z"] = (f["fav_share"] - fav_m) / fav_s
        f["sess_z"] = (f["sess"] - ses_m) / ses_s
        f["slope7_z"] = (f["slope7"] - slp_m) / slp_s
        f["slope_x_fav"] = f["slope7"] * f["fav_z"]
        f["slope_x_sess"] = f["slope7"] * f["sess_z"]
    return base, med


def _predict(f):
    z = [(f[name] - _MU[j]) / _SD[j] for j, name in enumerate(_FEATURES)]
    tot = 0.0
    for bag in _BAGS:
        logit = bag["b"]
        for wj, zj in zip(bag["w"], z):
            logit += wj * zj
        logit = max(-30.0, min(30.0, logit))
        tot += 1.0 / (1.0 + math.exp(-logit))
    return tot / len(_BAGS)


def rank_games(games):
    """Return the ranked shortlist of game ids for one snapshot."""
    rows, plat_med = _build_rows(games)
    if plat_med < _PLAT_EMPTY:
        return []
    scored = []
    for g, f in zip(games, rows):
        if float(g.get("visits", 0)) >= 25000:
            continue
        scored.append((str(g.get("id", "")), _predict(f)))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[1], t[0]))
    sump = sum(p for _, p in scored)
    t_hat = max(1, min(10, int(round(sump))))
    best_k = 0
    best_e = 1.0
    for _, p in scored:
        best_e *= 1.0 - p
    num = 0.0
    for k in range(1, 11):
        if k > len(scored) or scored[k - 1][1] < _P_FLOOR:
            break
        num += scored[k - 1][1] * _RANK_W[k - 1]
        e = num / sum(_RANK_W[:max(k, t_hat)])
        if e > best_e:
            best_e = e
            best_k = k
    return [gid for gid, _ in scored[:best_k]]


def _answer(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return {"ranked": []}
    return {"ranked": rank_games(games)}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                snapshot = json.load(fh)
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
                fh.write(json.dumps(_answer(snapshot)) + "\n")
        return
    # Fallback for manual runs: snapshot on stdin, answer on stdout.
    try:
        data = sys.stdin.read()
        if data.strip():
            sys.stdout.write(json.dumps(_answer(json.loads(data))) + "\n")
    except Exception:
        pass


if __name__ == "__main__":
    main()
