"""Step 5: recount every number in results/ with different code, in plain Python (csv, gzip, json, math, calendar, loops: no pandas, numpy or scikit-learn).

    ~/tools/venv/bin/python check.py     -> "check.py: N recomputed numbers agree with results/"  (about 3 minutes in plain Python)

Starting point: data/hourly_counts.csv, the per-hour pickup counts that download.py made from the Parquet files (plain Python cannot read Parquet). Its integrity is checked
against the Parquet files' own row counts (data/months/*.json): the hours of each month must sum to the trips kept for that month. From the counts it re-derives the holiday
dates, the marathon dates and the snow and rain labels (from the raw NOAA file), the DST repair, every detector except the isolation forest (rolling z, seasonal z and IQR,
holiday versions, mean/sd version), and every metric of every table, threshold sweep and operating point. The isolation forest is a library fit that cannot be hand-written:
its stored scores (results/if_scores.csv) are checked by properties (a score for every scored hour except the masked DST hours, all between 0 and 1), and all its metrics
are recomputed from those stored scores.
"""
import calendar
import csv
import glob
import gzip
import json
import math
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
START = date(2022, 1, 1)
N_OK = 0


def agree(got, want, what):
    global N_OK
    want = want.strip() if isinstance(want, str) else want
    try:
        w = float(want)
        ok = got == w if isinstance(got, int) else abs(got - w) <= 1e-8 * max(abs(w), abs(got)) + 1e-12
        N_OK += 1
    except (TypeError, ValueError):
        ok = str(got) == str(want)
        if isinstance(got, (int, float)) and want == "": ok = False
    assert ok, (what, got, want)


def read(name):
    return list(csv.DictReader(open(R / name)))


# ------------------------------------------------------------------ counts, integrity
lines = open(D / "hourly_counts.csv").read().split("\n")[1:-1]
RAW = [float(l.split(",")[1]) for l in lines]
NH = len(RAW); ND = NH // 24
assert lines[0].startswith("2022-01-01 00:00") and lines[-1].startswith("2026-08-31 23:00") and NH == ND * 24
per_month = {}
for l in lines:
    per_month[l[:7]] = per_month.get(l[:7], 0) + int(l.split(",")[1])
for f in glob.glob(str(D / "months" / "*.json")):
    meta = json.load(open(f))
    assert per_month[Path(f).stem] == meta["rows_in_month"], f
pull = json.load(open(R / "pull.json"))
tlc = [v for k, v in pull["files"].items() if k.endswith(".parquet")]
for k, v in pull["files"].items():
    if k.endswith(".parquet"): assert per_month[k[-15:-8]] == v["rows_in_month"], k
N_OK += len(tlc)


def nth(y, m, wd, n):
    ds = [d for d in range(1, calendar.monthrange(y, m)[1] + 1) if date(y, m, d).weekday() == wd]
    return date(y, m, ds[n - 1] if n > 0 else ds[-1])


def hidx(d, h): return (d - START).days * 24 + h


SPRING = [hidx(nth(y, 3, 6, 2), 2) for y in range(2022, 2027)]
FALL = [hidx(nth(y, 11, 6, 1), 1) for y in range(2022, 2027) if hidx(nth(y, 11, 6, 1), 1) < NH]
Y = RAW[:]
MASK = [False] * NH
for t in SPRING: Y[t] = (RAW[t - 1] + RAW[t + 1]) / 2; MASK[t] = True
for t in FALL: Y[t] = RAW[t] / 2; MASK[t] = True
X = [math.log(1 + v) for v in Y]

# ------------------------------------------------------------------ labels
HOL = {}
for y in range(2022, 2027):
    for d, nm in ((date(y, 1, 1), "New Year's Day"), (nth(y, 1, 0, 3), "Martin Luther King Jr. Day"), (nth(y, 2, 0, 3), "Washington's Birthday"),
                  (nth(y, 5, 0, -1), "Memorial Day"), (date(y, 6, 19), "Juneteenth"), (date(y, 7, 4), "Independence Day"), (nth(y, 9, 0, 1), "Labor Day"),
                  (nth(y, 10, 0, 2), "Columbus Day"), (date(y, 11, 11), "Veterans Day"), (nth(y, 11, 3, 4), "Thanksgiving"), (date(y, 12, 25), "Christmas Day")):
        HOL[d] = nm
MARATHON = [date(2022, 11, 6), date(2023, 11, 5), date(2024, 11, 3), date(2025, 11, 2)]
for d in MARATHON: assert d.weekday() == 6 and d.month == 11 and d.day <= 7
snow, rain, flagged = {}, {}, 0
for line in gzip.open(D / "USW00094728.csv.gz", "rt"):
    f = line.rstrip("\n").split(",")
    if f[2] not in ("SNOW", "PRCP") or not ("20220101" <= f[1] <= "20260831"): continue
    if f[5] != "": flagged += 1; continue
    (snow if f[2] == "SNOW" else rain)[date(int(f[1][:4]), int(f[1][4:6]), int(f[1][6:8]))] = int(f[3])
LAST = START + timedelta(days=ND - 1)
raw_ev = []
for d in sorted(HOL): raw_ev.append(("holiday", HOL[d], d, d, "5 U.S.C. 6103 (OPM federal holidays), calendar date"))
for d in MARATHON: raw_ev.append(("marathon", "TCS New York City Marathon", d, d, "New York Road Runners, first Sunday of November"))
for cls, tab, thr, nm, src in (("snow", snow, 102, "Snowstorm", "NOAA GHCN-Daily USW00094728 SNOW >= 102 mm"), ("flood", rain, 635, "Heavy rain", "NOAA GHCN-Daily USW00094728 PRCP >= 63.5 mm")):
    cur = None
    for d in sorted(tab):
        if tab[d] < thr: continue
        if cur and cur[3] == d - timedelta(days=1): cur[3] = d
        else:
            cur = [cls, nm, d, d, src]; raw_ev.append(cur)
raw_ev = sorted((list(e) for e in raw_ev if e[2] <= LAST), key=lambda e: e[2])
EV = []
for i, (cls, nm, a, b, src) in enumerate(raw_ev):
    if a == date(2023, 9, 29) and cls == "flood": nm = "September 2023 flooding"
    EV.append({"id": i, "cls": cls, "label": nm, "start": a, "end": b, "sd": (a - START).days, "ed": (b - START).days, "source": src})
rows = read("events.csv"); assert len(rows) == len(EV)
for r, e in zip(rows, EV):
    for k in ("id", "cls", "label", "source"): agree(e[k], r[k], ("events", k, e["id"]))
    agree(e["start"].isoformat(), r["start"], "start"); agree(e["end"].isoformat(), r["end"], "end")
LAB = [False] * ND
for e in EV:
    for d in range(e["sd"], e["ed"] + 1): LAB[d] = True

DOW = [(START + timedelta(days=d)).weekday() for d in range(ND)]
HN = [HOL.get(START + timedelta(days=d), "") for d in range(ND)]
DAILY_RAW = [sum(RAW[24 * d:24 * d + 24]) for d in range(ND)]
DAILY_FIX = [sum(Y[24 * d:24 * d + 24]) for d in range(ND)]

# ------------------------------------------------------------------ detectors
EVAL, TEST, KB, MINK, BACK, SW, FLOOR, RZW = 100, 365, 6, 4, 70, 21, 0.01, 168


def med(v):
    v = sorted(v); n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def quant(v, q):
    v = sorted(v); p = (len(v) - 1) * q; i = int(math.floor(p)); j = min(i + 1, len(v) - 1)
    return v[i] + (v[j] - v[i]) * (p - i)


def day_x(d): return X[24 * d:24 * d + 24]


def base_blind(agg):
    out = []
    for d in range(ND):
        prev = [d - 7 * j for j in range(1, KB + 1) if d - 7 * j >= 0 and d - 7 * j >= d - BACK]
        out.append([agg([X[24 * e + h] for e in prev]) for h in range(24)] if len(prev) >= MINK else None)
    return out


def base_aware():
    out = []
    kind = lambda e: 0 if DOW[e] < 5 else DOW[e]
    for d in range(ND):
        if HN[d]:
            prev = [e for e in range(d) if HN[e] == HN[d] and kind(e) == kind(d)][-3:]
            if not prev:
                want = 5 if DOW[d] == 5 else 6
                prev = []
                for e in range(d - 1, max(d - BACK, 0) - 1, -1):
                    if DOW[e] == want and not HN[e]:
                        prev.append(e)
                        if len(prev) == KB: break
                if len(prev) < MINK: out.append(None); continue
        else:
            prev = []
            for e in range(d - 1, max(d - BACK, 0) - 1, -1):
                if DOW[e] == DOW[d] and not HN[e]:
                    prev.append(e)
                    if len(prev) == KB: break
            if len(prev) < MINK: out.append(None); continue
        out.append([med([X[24 * e + h] for e in prev]) for h in range(24)])
    return out


def resid_scores(B, kind):
    res = [None if B[d] is None else [X[24 * d + h] - B[d][h] for h in range(24)] for d in range(ND)]
    S = [None] * NH
    for d in range(EVAL, ND):
        if res[d] is None: continue
        for h in range(24):
            t = 24 * d + h
            if MASK[t]: continue
            w = [res[e][h] if res[e] is not None else None for e in range(d - SW, d)]
            if None in w: continue
            r = res[d][h]
            if kind == "z":
                m = med(w); s = 1.4826 * med([abs(v - m) for v in w]); S[t] = abs(r - m) / max(s, FLOOR)
            elif kind == "mean":
                m = sum(w) / SW; s = math.sqrt(sum((v - m) ** 2 for v in w) / SW); S[t] = abs(r - m) / max(s, FLOOR)
            else:
                q1, q3 = quant(w, 0.25), quant(w, 0.75); S[t] = max(q1 - r, r - q3) / max(q3 - q1, FLOOR)
    return S


def rolling():
    S = [None] * NH
    for t in range(max(EVAL * 24, RZW), NH):
        if MASK[t]: continue
        w = X[t - RZW:t]; m = sum(w) / RZW; sd = math.sqrt(sum((v - m) ** 2 for v in w) / RZW)
        S[t] = abs(X[t] - m) / sd
    return S


SC = {"rz": rolling()}
bb = base_blind(med); ba = base_aware()
SC["sz"] = resid_scores(bb, "z"); SC["si"] = resid_scores(bb, "iqr")
SC["szh"] = resid_scores(ba, "z"); SC["sih"] = resid_scores(ba, "iqr")
SC["sz_mean"] = resid_scores(base_blind(lambda v: sum(v) / len(v)), "mean")
ifr = list(csv.DictReader(open(R / "if_scores.csv")))
assert len(ifr) == NH - EVAL * 24
for name in ("if", "ifh", "if_clean"):
    S = [None] * NH
    for r in ifr:
        t = int(r["t"]); v = r[name]
        assert (v == "") == MASK[t], (name, t)
        if v != "":
            S[t] = float(v); assert 0.3 < S[t] < 1.0
    SC[name] = S
pass  # the stored scores are checked by properties above, not counted as recomputed numbers

CONV = {"rz": 3.0, "sz": 3.0, "szh": 3.0, "si": 1.5, "sih": 1.5, "if": 0.5, "ifh": 0.5, "sz_mean": 3.0, "if_clean": 0.5}
KIND = {"rz": "z", "sz": "z", "szh": "z", "sz_mean": "z", "si": "iqr", "sih": "iqr", "if": "if", "ifh": "if", "if_clean": "if"}
GRID = {"z": [round(1.0 + 0.25 * i, 2) for i in range(77)], "iqr": [round(0.25 * i, 2) for i in range(81)], "if": [round(0.40 + 0.01 * i, 2) for i in range(41)]}
MAIN = ["rz", "sz", "szh", "si", "sih", "if", "ifh"]
POS = {"A": ("holiday", "marathon", "snow", "flood"), "B": ("marathon", "snow", "flood")}

DM = {}
for k, S in SC.items():
    DM[k] = []
    for d in range(ND):
        v = [s for s in S[24 * d:24 * d + 24] if s is not None]
        DM[k].append(max(v) if v else None)


def metrics(k, th, lo, hi, pos):
    dm, S = DM[k], SC[k]
    alarm = [v is not None and v > th for v in dm]
    W = [e for e in EV if lo <= e["sd"] and e["ed"] < hi]
    P = [e for e in W if e["cls"] in pos]
    posday = [False] * ND
    for e in P:
        for d in range(e["sd"], e["ed"] + 1): posday[d] = True
    a_pos = sum(1 for d in range(lo, hi) if alarm[d] and posday[d]); fp = sum(1 for d in range(lo, hi) if alarm[d] and not posday[d])
    tp, raw = 0, 0.0
    for e in P:
        a, b = 24 * e["sd"], 24 * (e["ed"] + 1); L = b - a
        first = next((i for i in range(L) if S[a + i] is not None and S[a + i] > th), None)
        if first is None: raw -= 1.0
        else:
            tp += 1; y = (first - L) / L; raw += 2 / (1 + math.exp(5 * y)) - 1
    raw -= 0.11 * fp
    n = len(P); prec = a_pos / (a_pos + fp) if a_pos + fp else 0.0; rec = tp / n if n else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    perfect = n * (2 / (1 + math.exp(-5)) - 1); null = -1.0 * n
    return {"n_pos": n, "tp": tp, "alarm_days_in": a_pos, "fp_days": fp, "precision": prec, "recall": rec, "f1": f1, "fa_per_week": fp / ((hi - lo) / 7),
            "alarm_days_per_week": (a_pos + fp) / ((hi - lo) / 7), "nab": 100 * (raw - null) / (perfect - null) if n else 0.0}


PER = {"dev": (EVAL, TEST), "test": (TEST, ND)}
# ------------------------------------------------------------------ sweep
sweep = {}
for r in read("sweep.csv"): sweep[(r["detector"], r["view"], r["period"], float(r["threshold"]))] = r
byk = {}
for k in CONV:
    for th in GRID[KIND[k]]:
        for vw in POS:
            for pn, (lo, hi) in PER.items():
                m = metrics(k, th, lo, hi, POS[vw]); byk.setdefault((k, vw, pn), []).append({"threshold": th, **m})
                row = sweep[(k, vw, pn, th)]
                for key, v in m.items(): agree(v, row[key], ("sweep", k, vw, pn, th, key))
assert len(sweep) == sum(len(GRID[KIND[k]]) for k in CONV) * 4


def best(rows): return max(rows, key=lambda r: (round(r["f1"], 12), r["threshold"]))


for r in read("operating.csv"):
    k, vw, pt = r["detector"], r["view"], r["point"]
    devA = byk[(k, "A", "dev")]
    if pt == "conventional": th = CONV[k]
    elif pt == "tuned on 2022": th = best(devA)["threshold"]
    elif pt == "1 alarm day a week (2022)": th = min([x["threshold"] for x in devA if x["alarm_days_per_week"] <= 1.0] or [GRID[KIND[k]][-1]])
    else: th = best(byk[(k, vw, "test")])["threshold"]
    agree(th, r["threshold"], ("operating threshold", k, vw, pt))
    for key, v in metrics(k, th, TEST, ND, POS[vw]).items(): agree(v, r[key], ("operating", k, vw, pt, key))

# ------------------------------------------------------------------ per-window detection
pool = [d for d in range(TEST, ND) if not LAB[d]]
for r in read("events_detect.csv"):
    e = EV[int(r["id"])]; k = r["detector"]; S = SC[k]
    a, b = 24 * e["sd"], 24 * (e["ed"] + 1)
    hit = [i for i in range(b - a) if S[a + i] is not None and S[a + i] > CONV[k]]
    vals = [s for s in S[a:b] if s is not None]
    agree(int(bool(hit)), r["found"], ("found", e["id"], k)); agree(hit[0] if hit else "", r["first_alarm_hour"] if hit else "", ("first", e["id"], k)) if hit else None
    if not hit: assert r["first_alarm_hour"] == ""
    if vals: agree(max(vals), r["max_score"], ("max", e["id"], k))
    else: assert r["max_score"] == "nan"
    if e["sd"] >= TEST: agree(sum(1 for d in pool if DM[k][d] is not None and DM[k][d] > max(vals)), r["unlabelled_days_above"], ("rank", e["id"], k))
    else: assert r["unlabelled_days_above"] == ""

# ------------------------------------------------------------------ unlabelled days
GROUPS = {"days with < 10,000 trips (the feed collapsed)": [], "Christmas Eve": [], "New Year's Eve": [], "Friday after Thanksgiving": [], "week of the congestion fee (5-11 Jan 2025)": [],
          "all other unlabelled test days": []}
for d in range(TEST, ND):
    dd = START + timedelta(days=d)
    if DAILY_RAW[d] < 10000: GROUPS["days with < 10,000 trips (the feed collapsed)"].append(d)
    elif (dd.month, dd.day) == (12, 24): GROUPS["Christmas Eve"].append(d)
    elif (dd.month, dd.day) == (12, 31): GROUPS["New Year's Eve"].append(d)
    elif dd == nth(dd.year, 11, 3, 4) + timedelta(days=1): GROUPS["Friday after Thanksgiving"].append(d)
    elif date(2025, 1, 5) <= dd <= date(2025, 1, 11): GROUPS["week of the congestion fee (5-11 Jan 2025)"].append(d)
    elif not LAB[d]: GROUPS["all other unlabelled test days"].append(d)
unl = read("unlabelled.csv"); assert len(unl) == len(GROUPS) * len(MAIN)
for r in unl:
    days = [d for d in GROUPS[r["group"]] if DM[r["detector"]][d] is not None]
    agree(len(days), r["days"], ("unl days", r["group"])); agree(sum(1 for d in days if DM[r["detector"]][d] > CONV[r["detector"]]), r["alarm_days"], ("unl alarms", r["group"], r["detector"]))

# ------------------------------------------------------------------ daily, summary, audit
for r, d in zip(read("daily.csv"), range(ND)):
    assert r["date"] == (START + timedelta(days=d)).isoformat()
    agree(int(DAILY_RAW[d]), r["pickups"], "daily"); agree(int(round(DAILY_FIX[d])), r["repaired"], "daily repaired")
cnt = lambda lo, hi, cls: sum(1 for e in EV if lo <= e["sd"] and e["ed"] < hi and e["cls"] == cls)
summ = {"test days": ND - TEST, "test weeks": (ND - TEST) / 7, "dev days": TEST - EVAL, "first scored day": (START + timedelta(days=EVAL)).isoformat(), "last day": LAST.isoformat()}
for cls in ("holiday", "marathon", "snow", "flood"):
    summ[f"{cls} windows, test"] = cnt(TEST, ND, cls); summ[f"{cls} windows, dev"] = cnt(EVAL, TEST, cls); summ[f"{cls} windows, warm-up"] = cnt(0, EVAL, cls)
for r in read("summary.csv"): agree(summ[r["key"]], r["value"], ("summary", r["key"]))
# the share of isolation-forest training hours that lie in a labelled window
shares = []
for b in range(EVAL, ND, 7):
    hrs = [t for t in range(24 * (b - 84), 24 * b) if not MASK[t]]
    shares.append(sum(1 for t in hrs if LAB[t // 24]) / len(hrs))
low = [d for d in range(ND) if DAILY_RAW[d] < 10000]
aud = {"months of trip files": len(tlc), "trip records read": sum(v["rows"] for v in tlc), "trips kept (stamped inside their file's month)": sum(v["rows_in_month"] for v in tlc),
       "trips dropped (stamped outside their file's month)": sum(v["rows"] - v["rows_in_month"] for v in tlc), "hours in the series": NH, "days": ND, "hours with no trips": sum(1 for v in RAW if v == 0),
       "spring-forward hours (no trips), masked": len(SPRING), "fall-back hours (two hours of trips), masked": len(FALL),
       "spring-forward hours: trips in the hour before / after (mean)": sum((RAW[t - 1] + RAW[t + 1]) / 2 for t in SPRING) / len(SPRING),
       "fall-back hours: trips in the hour (mean)": sum(RAW[t] for t in FALL) / len(FALL), "fall-back hours: the same hour a week earlier (mean)": sum(RAW[t - 168] for t in FALL) / len(FALL),
       "fall-back hours that fall on marathon day": sum(1 for t in FALL if START + timedelta(days=t // 24) in MARATHON),
       "Central Park days with SNOW / PRCP": f"{len(snow)} / {len(rain)}", "Central Park values dropped for a quality flag": flagged,
       "lowest daily total": min(DAILY_RAW), "date of the lowest daily total": (START + timedelta(days=DAILY_RAW.index(min(DAILY_RAW)))).isoformat(),
       "days with fewer than 10,000 trips (a typical day has about 116,000; the feed collapsed)": len(low), "their dates": " ".join((START + timedelta(days=d)).isoformat() for d in low),
       "hours scored (test period)": sum(1 for s in SC["sz"][TEST * 24:] if s is not None), "share of isolation-forest training hours inside labelled windows (mean)": sum(shares) / len(shares)}
rows = read("audit.csv"); assert len(rows) == len(aud)
for r in rows: agree(aud[r["check"]], r["value"], ("audit", r["check"]))
print(f"check.py: {N_OK:,} recomputed numbers agree with results/")
