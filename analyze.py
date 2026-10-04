"""Steps 2-4: audit, labels, four kinds of detector (seven versions), and how well each finds the labelled days.

    ~/tools/venv/bin/python analyze.py     -> results/*.csv   (about 3 minutes: the isolation forests are refitted every week)

THE SERIES. y[t] = yellow-taxi pickups in clock hour t (New York local time as stamped, hour 0 = 2022-01-01 00:00), x[t] = ln(1 + y[t]).
The clock is naive, so each year has two false anomalies: the spring-forward hour (02:00, no trips) and the fall-back hour (01:00, two hours of trips in
one). Both are repaired (neighbours' mean; half) so the baselines are not poisoned, and both are masked: no detector may raise an alarm in them.

THE LABELS (results/events.csv, fixed before any detector ran). Calendar days that something unusual happened in New York, as windows of whole days:
  holiday   the 11 US federal holidays (5 U.S.C. 6103) on their calendar date (an observed Friday or Monday is NOT labelled);
  marathon  the TCS New York City Marathon, the first Sunday of November;
  snow      Central Park daily snowfall >= 4 in (102 mm), NOAA GHCN-Daily USW00094728 (adjacent days merged into one window);
  flood     Central Park daily rain >= 2.5 in (63.5 mm), same station (includes the 29 Sep 2023 flooding).
Thresholds are round inch values set after looking at the Central Park record but before any taxi count was looked at. No blackout or outage with a
citable date falls in the window.

THE DETECTORS (past only, two-sided, score = how far out; an alarm is a score above a threshold):
  rz   rolling z-score of x against the previous 168 hours (knows nothing about the weekly cycle);
  sz   seasonal-residual z: r = x - median of the same hour on the previous 6 same-weekday days; z = |r - m| / (1.4826 MAD) over the previous 21 days'
       residuals at that hour (an STL-style split into seasonal part and remainder, but causal: a real STL fit uses the future);
  si   Tukey fence on that same residual: how many IQRs outside [Q1, Q3] of the previous 21 days' residuals at that hour;
  if   isolation forest (scikit-learn, 100 trees, seed 0) on [hour, weekday, x, x - x(24 h ago), x - x(168 h ago)], refitted every Monday on the
       previous 84 days (so its training window carries whatever events fell in it); score = 2^(-E[h]/c), alarm above 0.5 (sklearn's default offset).
  Each of sz, si, if also has a holiday-aware version (szh, sih, ifh). szh and sih compare a federal holiday with the same hour on the same holiday in the
  previous (up to 3) years when it fell on the same kind of day (weekday, Saturday or Sunday), since holidays recur; the first time, with the previous ordinary
  Sundays (Saturdays for a Saturday holiday); past holidays never enter an ordinary day's baseline. ifh takes a weekday holiday's weekday to be Sunday (a forest cannot
  look up last year).
Contamination: sz_mean is sz with mean and standard deviation in place of median and MAD; if_clean is the isolation forest refitted on windows from
which every labelled day has been removed.

SCORING (day level, one definition for every table). An alarm day is a calendar day with at least one alarm hour. A window is found if any day in it is an
alarm day. Recall = windows found / windows. Precision = alarm days inside a positive window / all alarm days. F1 = their harmonic mean. False alarms per
week = alarm days outside every positive window / weeks. Two views: A, every label is a positive; B, only the disruptions (marathon, snow, flood) are
positives, and an alarm on a federal holiday counts as a false alarm (the calendar already explains it). Timeliness is NAB-style: the first alarm hour at
relative position y in [-1, 0] of its window earns 2/(1+e^(5y)) - 1 (0.99 at the start, 0 at the end), a missed window -1, a false-alarm day -0.11
(the NAB 'standard' weights, applied per day), normalised so that 0 is a detector that never alarms and 100 is every window found in its first hour with
no false alarms. Development period: 11 Apr to 31 Dec 2022 (after 100 days of warm-up); test period: 2023-01-01 to 2026-08-31. Thresholds are never
chosen on the test period except for the 'best on test' row, which is labelled as the optimistic bound.
"""
import csv
import gzip
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
T0 = date(2022, 1, 1)
EVAL_DAY, TEST_DAY = 100, 365                       # first scored day (11 Apr 2022), first test day (1 Jan 2023)
K, MIN_K, BACK, SCALE_DAYS, FLOOR, RZ_WIN = 6, 4, 70, 21, 0.01, 168
IF_TRAIN_DAYS, IF_STEP = 84, 7
A_FP, A_FN = 0.11, 1.0
SNOW_MM, RAIN_TENTH_MM = 102, 635
MARATHONS = {2022: date(2022, 11, 6), 2023: date(2023, 11, 5), 2024: date(2024, 11, 3), 2025: date(2025, 11, 2)}   # NYRR / TCS NYC Marathon, as published
CONV = {"rz": 3.0, "sz": 3.0, "szh": 3.0, "si": 1.5, "sih": 1.5, "if": 0.5, "ifh": 0.5, "sz_mean": 3.0, "if_clean": 0.5}
GRID = {"z": [round(1.0 + 0.25 * i, 2) for i in range(37)], "iqr": [round(0.25 * i, 2) for i in range(41)], "if": [round(0.40 + 0.01 * i, 2) for i in range(41)]}
KIND = {"rz": "z", "sz": "z", "szh": "z", "sz_mean": "z", "si": "iqr", "sih": "iqr", "if": "if", "ifh": "if", "if_clean": "if"}
LABEL = {"rz": "rolling z-score", "sz": "seasonal z", "szh": "seasonal z + holidays", "si": "seasonal IQR", "sih": "seasonal IQR + holidays", "if": "isolation forest",
         "ifh": "isolation forest + holidays as Sundays", "sz_mean": "seasonal z, mean/sd", "if_clean": "isolation forest, events removed"}
MAIN = ["rz", "sz", "szh", "si", "sih", "if", "ifh"]
VIEWS = {"A": {"holiday", "marathon", "snow", "flood"}, "B": {"marathon", "snow", "flood"}}


# ---------------------------------------------------------------- the series
def load_counts():
    rows = list(csv.reader(open(D / "hourly_counts.csv")))[1:]
    raw = np.array([int(r[1]) for r in rows], dtype=float)
    assert rows[0][0] == "2022-01-01 00:00" and len(rows) % 24 == 0
    return raw


def nth_weekday(y, m, wd, n):                       # n-th (1-based) weekday wd (Mon=0) of month m; n=-1 is the last
    if n > 0:
        d = date(y, m, 1)
        d += timedelta(days=(wd - d.weekday()) % 7 + 7 * (n - 1))
        return d
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def dst_hours(nd):
    """(spring-forward hours, fall-back hours) as hour indices inside the series."""
    sp, fb = [], []
    for y in range(2022, 2027):
        for lst, d, h in ((sp, nth_weekday(y, 3, 6, 2), 2), (fb, nth_weekday(y, 11, 6, 1), 1)):
            t = (d - T0).days * 24 + h
            if t < nd * 24: lst.append(t)
    return sp, fb


def repair(raw):
    y, nd = raw.copy(), len(raw) // 24
    sp, fb = dst_hours(nd)
    mask = np.zeros(len(raw), bool)
    for t in sp: y[t] = (raw[t - 1] + raw[t + 1]) / 2; mask[t] = True
    for t in fb: y[t] = raw[t] / 2; mask[t] = True
    return y, mask, sp, fb


def federal_holidays(y):
    h = {date(y, 1, 1): "New Year's Day", nth_weekday(y, 1, 0, 3): "Martin Luther King Jr. Day", nth_weekday(y, 2, 0, 3): "Washington's Birthday",
         nth_weekday(y, 5, 0, -1): "Memorial Day", date(y, 6, 19): "Juneteenth", date(y, 7, 4): "Independence Day", nth_weekday(y, 9, 0, 1): "Labor Day",
         nth_weekday(y, 10, 0, 2): "Columbus Day", date(y, 11, 11): "Veterans Day", nth_weekday(y, 11, 3, 4): "Thanksgiving", date(y, 12, 25): "Christmas Day"}
    return h


def ghcnd(code):
    """{date: value} for one element of the Central Park file, quality-flagged rows dropped (and counted)."""
    out, flagged = {}, 0
    for r in csv.reader(gzip.open(D / "USW00094728.csv.gz", "rt")):
        if r[2] != code or not ("20220101" <= r[1] <= "20260831"): continue
        if r[5]: flagged += 1; continue
        out[date(int(r[1][:4]), int(r[1][4:6]), int(r[1][6:]))] = int(r[3])
    return out, flagged


def build_events(nd):
    last = T0 + timedelta(days=nd - 1)
    ev = []
    for y in range(2022, 2027):
        for d, nm in federal_holidays(y).items(): ev.append(["holiday", nm, d, d, "5 U.S.C. 6103 (OPM federal holidays), calendar date"])
    for y, d in MARATHONS.items():
        assert d == nth_weekday(y, 11, 6, 1)        # the published dates are each the first Sunday of November
        ev.append(["marathon", "TCS New York City Marathon", d, d, "New York Road Runners, first Sunday of November"])
    snow, _ = ghcnd("SNOW"); rain, _ = ghcnd("PRCP")
    for cls, dat, thr, nm, src in (("snow", snow, SNOW_MM, "Snowstorm", f"NOAA GHCN-Daily USW00094728 SNOW >= {SNOW_MM} mm"),
                                   ("flood", rain, RAIN_TENTH_MM, "Heavy rain", f"NOAA GHCN-Daily USW00094728 PRCP >= {RAIN_TENTH_MM / 10:.1f} mm")):
        days = sorted(d for d, v in dat.items() if v >= thr)
        for d in days:
            if ev and ev[-1][0] == cls and ev[-1][3] == d - timedelta(days=1): ev[-1][3] = d
            else: ev.append([cls, nm, d, d, src])
    ev = sorted((e for e in ev if e[2] <= last), key=lambda e: e[2])
    out = []
    for i, (cls, nm, a, b, src) in enumerate(ev):
        if cls == "flood" and a == date(2023, 9, 29): nm = "September 2023 flooding"
        out.append({"id": i, "cls": cls, "label": nm, "start": a.isoformat(), "end": b.isoformat(), "sd": (a - T0).days, "ed": (b - T0).days, "source": src})
    return out


# ---------------------------------------------------------------- detectors
def baseline(X2, dt, agg=np.median):
    """B[d, h]: the median (or other agg) of the same hour on the previous K days of the same day type, looking back at most BACK days; NaN if < MIN_K found."""
    B = np.full(X2.shape, np.nan)
    for d in range(len(dt)):
        prev = []
        for e in range(d - 1, max(d - BACK, 0) - 1, -1):
            if dt[e] == dt[d]:
                prev.append(e)
                if len(prev) == K: break
        if len(prev) >= MIN_K: B[d] = agg(X2[prev], axis=0)
    return B


def baseline_hol(X2, dow, hname):
    """Holiday-aware baseline. hname[d] is the holiday's name or ''. Ordinary days: as baseline(), with holidays left out of every weekday's history. A holiday: the median of the
    same hour on the same holiday in the previous (up to 3) years that fell on the same kind of day (Mon-Fri, Sat, Sun); failing that, the median of the previous (up to K) ordinary
    Sundays (Saturdays if the holiday is a Saturday)."""
    nd = len(dow)
    dt = np.where(hname != "", 100 + np.arange(nd), dow)              # a unique type per holiday: it never matches another day
    B = baseline(X2, dt)
    for d in np.nonzero(hname != "")[0]:
        kind = lambda e: 0 if dow[e] < 5 else dow[e]
        prev = [e for e in range(d) if hname[e] == hname[d] and kind(e) == kind(d)][-3:]
        if not prev:
            prev, fb = [], 5 if dow[d] == 5 else 6
            for e in range(d - 1, max(d - BACK, 0) - 1, -1):
                if dt[e] == fb:
                    prev.append(e)
                    if len(prev) == K: break
            if len(prev) < MIN_K: continue
        B[d] = np.median(X2[prev], axis=0)
    return B


def resid_scores(Rz, kind):
    nd = len(Rz)
    S = np.full(Rz.shape, np.nan)
    for d in range(SCALE_DAYS, nd):
        W = Rz[d - SCALE_DAYS:d]
        if kind == "z":
            m = np.median(W, axis=0); s = 1.4826 * np.median(np.abs(W - m), axis=0); S[d] = np.abs(Rz[d] - m) / np.maximum(s, FLOOR)
        elif kind == "mean":
            m = W.mean(axis=0); s = W.std(axis=0); S[d] = np.abs(Rz[d] - m) / np.maximum(s, FLOOR)
        else:
            q1, q3 = np.percentile(W, [25, 75], axis=0); iqr = np.maximum(q3 - q1, FLOOR); S[d] = np.maximum(q1 - Rz[d], Rz[d] - q3) / iqr
    return S


def rolling_z(x):
    N = len(x); S = np.full(N, np.nan)
    W = sliding_window_view(x, RZ_WIN)[:-1]
    S[RZ_WIN:] = np.abs(x[RZ_WIN:] - W.mean(axis=1)) / W.std(axis=1)
    return S


def if_features(x, dtk):
    N = len(x); t = np.arange(N)
    F = np.full((N, 5), np.nan)
    F[168:, 0] = t[168:] % 24; F[168:, 1] = dtk[168:]; F[168:, 2] = x[168:]; F[168:, 3] = x[168:] - x[144:-24]; F[168:, 4] = x[168:] - x[:-168]
    return F


def if_scores(x, dtk, mask, ev, clean):
    N = len(x); F = if_features(x, np.repeat(dtk, 24)); S = np.full(N, np.nan)
    inev = np.zeros(N, bool)
    for e in ev: inev[e["sd"] * 24:(e["ed"] + 1) * 24] = True
    nd = N // 24; share = []
    for b in range(EVAL_DAY, nd, IF_STEP):
        lo, hi = 24 * (b - IF_TRAIN_DAYS), 24 * b
        ok = ~mask[lo:hi] & ~(inev[lo:hi] if clean else np.zeros(hi - lo, bool))
        share.append(inev[lo:hi][~mask[lo:hi]].mean())
        m = IsolationForest(n_estimators=100, random_state=0, n_jobs=2).fit(F[lo:hi][ok])
        a, z = hi, min(24 * (b + IF_STEP), N)
        S[a:z] = -m.score_samples(F[a:z])
    return S, float(np.mean(share))


def all_scores(y, mask, ev, nd):
    x = np.log1p(y); X2 = x.reshape(nd, 24)
    dow = np.array([(T0 + timedelta(days=d)).weekday() for d in range(nd)])
    hname = np.full(nd, "", dtype=object)
    for yr in range(2022, 2027):
        for d, nm in federal_holidays(yr).items():
            if (d - T0).days < nd: hname[(d - T0).days] = nm
    dta = np.where((hname != "") & (dow < 5), 6, dow)
    S = {"rz": rolling_z(x)}
    for tag, B in (("", baseline(X2, dow)), ("h", baseline_hol(X2, dow, hname))):
        Rz = X2 - B
        S["sz" + tag] = resid_scores(Rz, "z").ravel(); S["si" + tag] = resid_scores(Rz, "iqr").ravel()
    S["sz_mean"] = resid_scores(X2 - baseline(X2, dow, np.mean), "mean").ravel()
    for k in S: S[k][:EVAL_DAY * 24] = np.nan; S[k][mask] = np.nan
    return S, x, dow, dta


# ---------------------------------------------------------------- scoring
def day_max(s):
    nd = len(s) // 24; out = np.full(nd, np.nan)
    for d in range(nd):
        v = s[24 * d:24 * d + 24]; v = v[~np.isnan(v)]
        if len(v): out[d] = v.max()
    return out


def metrics(dm, s, th, ev, lo, hi, pos):
    """Day-level scoring of one detector at one threshold over days [lo, hi) with positive classes pos."""
    alarm = np.zeros(len(dm), bool); ok = ~np.isnan(dm); alarm[ok] = dm[ok] > th
    W = [e for e in ev if lo <= e["sd"] and e["ed"] < hi]
    P = [e for e in W if e["cls"] in pos]
    posday = np.zeros(len(dm), bool)
    for e in P: posday[e["sd"]:e["ed"] + 1] = True
    inper = np.zeros(len(dm), bool); inper[lo:hi] = True
    a_pos = int((alarm & posday & inper).sum()); fp = int((alarm & ~posday & inper).sum())
    tp, raw = 0, 0.0
    for e in P:
        a, b = 24 * e["sd"], 24 * (e["ed"] + 1)
        hit = np.nonzero(~np.isnan(s[a:b]) & (s[a:b] > th))[0]
        if len(hit):
            tp += 1; y = (hit[0] - (b - a)) / (b - a)        # position of the first alarm hour: -1 at the window's first hour, towards 0 at its end
            raw += 2 / (1 + math.exp(5 * y)) - 1
        else: raw -= A_FN
    raw -= A_FP * fp
    n = len(P); prec = a_pos / (a_pos + fp) if a_pos + fp else 0.0; rec = tp / n if n else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    perfect = n * (2 / (1 + math.exp(-5)) - 1); null = -A_FN * n
    return {"n_pos": n, "tp": tp, "alarm_days_in": a_pos, "fp_days": fp, "precision": prec, "recall": rec, "f1": f1,
            "fa_per_week": fp / ((hi - lo) / 7), "alarm_days_per_week": (a_pos + fp) / ((hi - lo) / 7), "nab": 100 * (raw - null) / (perfect - null) if n else 0.0}


def write(name, rows):
    with open(R / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def best(rows, key="f1"):                           # highest rounded score; ties -> the highest threshold
    return max(rows, key=lambda r: (round(r[key], 12), r["threshold"]))


def main():
    R.mkdir(exist_ok=True)
    raw = load_counts(); nd = len(raw) // 24
    y, mask, sp, fb = repair(raw)
    ev = build_events(nd)
    write("events.csv", [{k: e[k] for k in ("id", "cls", "label", "start", "end", "source")} for e in ev])
    S, x, dow, dta = all_scores(y, mask, ev, nd)
    # isolation forests (library fits: scores stored, every metric below is computed from the stored, rounded scores)
    scores = {}
    for name, dtk, clean in (("if", dow, False), ("ifh", dta, False), ("if_clean", dow, True)):
        S[name], share = if_scores(x, dtk, mask, ev, clean); S[name][mask] = np.nan
        if name == "if": share_events = share
    t_eval = np.arange(EVAL_DAY * 24, len(raw))
    with open(R / "if_scores.csv", "w") as f:
        f.write("t,if,ifh,if_clean\n")
        for t in t_eval:
            f.write(f"{t}," + ",".join("" if np.isnan(S[k][t]) else f"{S[k][t]:.6f}" for k in ("if", "ifh", "if_clean")) + "\n")
    for k in ("if", "ifh", "if_clean"):
        S[k] = np.array([float(v) if v != "" else np.nan for v in [r[k] for r in csv.DictReader(open(R / "if_scores.csv"))]])
        S[k] = np.concatenate([np.full(EVAL_DAY * 24, np.nan), S[k]])
    DM = {k: day_max(v) for k, v in S.items()}
    # audit ---------------------------------------------------------------------------------
    pull = json.load(open(R / "pull.json")); daily_tot = raw.reshape(nd, 24).sum(1)
    tlc = [v for k, v in pull["files"].items() if k.endswith(".parquet")]
    snow, snow_flag = ghcnd("SNOW"); rain, rain_flag = ghcnd("PRCP")
    aud = [("months of trip files", len(tlc)), ("trip records read", sum(v["rows"] for v in tlc)), ("trips kept (stamped inside their file's month)", sum(v["rows_in_month"] for v in tlc)),
           ("trips dropped (stamped outside their file's month)", sum(v["rows_outside_month"] for v in tlc)), ("hours in the series", len(raw)), ("days", nd),
           ("hours with no trips", int((raw == 0).sum())), ("spring-forward hours (no trips), masked", len(sp)), ("fall-back hours (two hours of trips), masked", len(fb)),
           ("spring-forward hours: trips in the hour before / after (mean)", float(np.mean([(raw[t - 1] + raw[t + 1]) / 2 for t in sp]))),
           ("fall-back hours: trips in the hour (mean)", float(np.mean([raw[t] for t in fb]))), ("fall-back hours: the same hour a week earlier (mean)", float(np.mean([raw[t - 168] for t in fb]))),
           ("fall-back hours that fall on marathon day", sum(1 for t in fb if T0 + timedelta(days=t // 24) in MARATHONS.values())),
           ("Central Park days with SNOW / PRCP", f"{len(snow)} / {len(rain)}"), ("Central Park values dropped for a quality flag", snow_flag + rain_flag),
           ("lowest daily total", float(raw.reshape(nd, 24).sum(1).min())), ("date of the lowest daily total", (T0 + timedelta(days=int(raw.reshape(nd, 24).sum(1).argmin()))).isoformat()),
           ("days with fewer than 10,000 trips (a typical day has about 116,000; the feed collapsed)", int((daily_tot < 10000).sum())),
           ("their dates", " ".join((T0 + timedelta(days=int(d))).isoformat() for d in np.nonzero(daily_tot < 10000)[0])),
           ("hours scored (test period)", int((~np.isnan(S["sz"][TEST_DAY * 24:])).sum())), ("share of isolation-forest training hours inside labelled windows (mean)", share_events)]
    write("audit.csv", [{"check": a, "value": b} for a, b in aud])
    daily = raw.reshape(nd, 24).sum(1)
    write("daily.csv", [{"date": (T0 + timedelta(days=d)).isoformat(), "pickups": int(daily[d]), "repaired": int(round(y.reshape(nd, 24).sum(1)[d]))} for d in range(nd)])
    # threshold sweep -------------------------------------------------------------------------
    periods = {"dev": (EVAL_DAY, TEST_DAY), "test": (TEST_DAY, nd)}
    sweep, byk = [], {}
    for k in CONV:
        for th in GRID[KIND[k]]:
            for vw, pos in VIEWS.items():
                for pn, (lo, hi) in periods.items():
                    r = {"detector": k, "view": vw, "period": pn, "threshold": th, **metrics(DM[k], S[k], th, ev, lo, hi, pos)}
                    sweep.append(r); byk.setdefault((k, vw, pn), []).append(r)
    write("sweep.csv", sweep)
    # operating points ----------------------------------------------------------------------
    op = []
    for k in CONV:
        devA = byk[(k, "A", "dev")]
        tuned = best(devA)["threshold"]
        budget = min([r["threshold"] for r in devA if r["alarm_days_per_week"] <= 1.0] or [GRID[KIND[k]][-1]])
        for vw, pos in VIEWS.items():
            orc = best(byk[(k, vw, "test")])["threshold"]
            for pt, th in (("conventional", CONV[k]), ("tuned on 2022", tuned), ("1 alarm day a week (2022)", budget), ("best on test", orc)):
                op.append({"detector": k, "view": vw, "point": pt, "threshold": th, **metrics(DM[k], S[k], th, ev, TEST_DAY, nd, pos)})
    write("operating.csv", op)
    # which windows each detector found (conventional threshold) ----------------------------------
    det = []
    labelled = np.zeros(nd, bool)
    for e in ev: labelled[e["sd"]:e["ed"] + 1] = True
    pool = [d for d in range(TEST_DAY, nd) if not labelled[d]]
    for e in ev:
        for k in CONV:
            a, b = 24 * e["sd"], 24 * (e["ed"] + 1)
            v = S[k][a:b]; hit = np.nonzero(~np.isnan(v) & (v > CONV[k]))[0]
            mx = float(np.nanmax(v)) if (~np.isnan(v)).any() else float("nan")
            rank = int(np.nansum(DM[k][pool] > mx)) if e["sd"] >= TEST_DAY else ""      # unlabelled test days whose highest hourly score beats this window's
            det.append({"id": e["id"], "detector": k, "found": int(len(hit) > 0), "first_alarm_hour": int(hit[0]) if len(hit) else "", "max_score": mx, "unlabelled_days_above": rank})
    write("events_detect.csv", det)
    # alarms on real but unlabelled days -----------------------------------------------------
    groups = {"days with < 10,000 trips (the feed collapsed)": [], "Christmas Eve": [], "New Year's Eve": [], "Friday after Thanksgiving": [], "week of the congestion fee (5-11 Jan 2025)": [], "all other unlabelled test days": []}
    for d in range(TEST_DAY, nd):
        dd = T0 + timedelta(days=d)
        if daily_tot[d] < 10000: groups["days with < 10,000 trips (the feed collapsed)"].append(d)
        elif (dd.month, dd.day) == (12, 24): groups["Christmas Eve"].append(d)
        elif (dd.month, dd.day) == (12, 31): groups["New Year's Eve"].append(d)
        elif dd == nth_weekday(dd.year, 11, 3, 4) + timedelta(days=1): groups["Friday after Thanksgiving"].append(d)
        elif date(2025, 1, 5) <= dd <= date(2025, 1, 11): groups["week of the congestion fee (5-11 Jan 2025)"].append(d)
        elif not labelled[d]: groups["all other unlabelled test days"].append(d)
    unl = []
    for g, days in groups.items():
        for k in MAIN:
            dm = DM[k][days]; ok = ~np.isnan(dm)
            unl.append({"group": g, "detector": k, "days": int(ok.sum()), "alarm_days": int((dm[ok] > CONV[k]).sum())})
    write("unlabelled.csv", unl)
    # summary -----------------------------------------------------------------------------
    cnt = lambda lo, hi, cls: sum(1 for e in ev if lo <= e["sd"] and e["ed"] < hi and e["cls"] == cls)
    summ = [("test days", nd - TEST_DAY), ("test weeks", (nd - TEST_DAY) / 7), ("dev days", TEST_DAY - EVAL_DAY), ("first scored day", (T0 + timedelta(days=EVAL_DAY)).isoformat()), ("last day", (T0 + timedelta(days=nd - 1)).isoformat())]
    for cls in ("holiday", "marathon", "snow", "flood"):
        summ += [(f"{cls} windows, test", cnt(TEST_DAY, nd, cls)), (f"{cls} windows, dev", cnt(EVAL_DAY, TEST_DAY, cls)), (f"{cls} windows, warm-up", cnt(0, EVAL_DAY, cls))]
    write("summary.csv", [{"key": a, "value": b} for a, b in summ])
    print("done", len(ev), "windows")


if __name__ == "__main__":
    main()
