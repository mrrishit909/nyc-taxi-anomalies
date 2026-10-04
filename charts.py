"""Step 6: charts.   ~/tools/venv/bin/python charts.py -> charts/00_cover.png, 01_series.png, 02_events.png, 03_detectors.png, 04_threshold.png, 05_contamination.png"""
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze as A

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
SW = pd.read_csv(R / "sweep.csv"); OP = pd.read_csv(R / "operating.csv"); EV = pd.read_csv(R / "events.csv"); DET = pd.read_csv(R / "events_detect.csv"); DAILY = pd.read_csv(R / "daily.csv", parse_dates=["date"])
COL = {"rz": GRAY, "sz": BLUE, "szh": BLUE, "si": GREEN, "sih": GREEN, "if": ORANGE, "ifh": ORANGE, "sz_mean": "#c9a227", "if_clean": "#d9a0f0"}
NAME = {"rz": "rolling z", "sz": "seasonal z", "szh": "seasonal z + holidays", "si": "seasonal IQR", "sih": "seasonal IQR + holidays", "if": "isolation forest", "ifh": "isolation forest + holidays", "sz_mean": "seasonal z, mean/sd", "if_clean": "forest, events removed"}


def save(fig, name, dpi=150):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=dpi); plt.close(fig)


def op(k, vw, pt, col): return float(OP[(OP.detector == k) & (OP.view == vw) & (OP.point == pt)][col].iloc[0])


def sw(k, vw, pn="test"): return SW[(SW.detector == k) & (SW.view == vw) & (SW.period == pn)].sort_values("threshold")


# ---- data for the event panels
raw = A.load_counts(); y, mask, sp, fb = A.repair(raw); nd = len(raw) // 24
x = np.log1p(y); X2 = x.reshape(nd, 24); dow = np.array([(A.T0 + timedelta(days=d)).weekday() for d in range(nd)])
B = A.baseline(X2, dow); S = A.resid_scores(X2 - B, "z").ravel(); BASE = (np.expm1(B)).ravel()


def zoom(ax, d0, d1, th=A.CONV["sz"], title=""):
    a, b = (d0 - A.T0).days * 24, (d1 - A.T0).days * 24
    t = pd.date_range(d0, periods=b - a, freq="h")
    ax.plot(t, raw[a:b] / 1000, color=BLUE, linewidth=1.6, label="taxi pickups an hour")
    ax.plot(t, BASE[a:b] / 1000, color=GRAY, linewidth=1.3, linestyle="--", label="usual: median of the last 6 same weekdays")
    al = np.nan_to_num(S[a:b], nan=0) > th
    ax.scatter(t[al], raw[a:b][al] / 1000, s=14, color=ORANGE, zorder=4, label=f"alarm (z > {th:g})")
    ax.set_ylabel("thousand pickups an hour"); ax.set_title(title, fontsize=12); ax.set_ylim(bottom=0)


# ---- 01 the series with its labels
fig, ax = plt.subplots(figsize=(10, 3.9))
ax.plot(DAILY.date, DAILY.pickups / 1000, color=BLUE, linewidth=0.9)
cols = {"holiday": GRAY, "marathon": ORANGE, "snow": "#8fd0ff", "flood": GREEN}; mk = {"holiday": "|", "marathon": "v", "snow": "*", "flood": "D"}
for cls in ("holiday", "marathon", "snow", "flood"):
    e = EV[EV.cls == cls]; dd = pd.to_datetime(e.start); v = DAILY.set_index("date").pickups.reindex(dd).values / 1000
    ax.scatter(dd, v, color=cols[cls], marker=mk[cls], s=70 if cls != "holiday" else 60, zorder=3, label={"holiday": "federal holiday", "marathon": "marathon", "snow": "snow >= 4 in", "flood": "rain >= 2.5 in"}[cls])
au = pd.read_csv(R / "audit.csv").set_index("check")["value"]
gaps = [pd.Timestamp(s) for s in au["their dates"].split()]
ax.scatter(gaps, DAILY.set_index("date").pickups.reindex(gaps).values / 1000, color="#ff5c5c", marker="x", s=55, zorder=4, label="trip feed collapsed (unlabelled)")
ax.axvline(pd.Timestamp("2025-01-05"), color=DIM, linestyle=":"); ax.text(pd.Timestamp("2025-01-14"), 8, "congestion fee begins\n5 Jan 2025", color=DIM, fontsize=8.5, va="bottom")
ax.set_ylim(0, 190); ax.set_ylabel("thousand pickups a day"); ax.legend(frameon=False, labelcolor=INK, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), columnspacing=1.0, handletextpad=0.3)
save(fig, "01_series.png")

# ---- 02 two events
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
zoom(axes[0], date(2026, 2, 19), date(2026, 2, 27), title="Blizzard, 22-23 Feb 2026")
zoom(axes[1], date(2023, 9, 20), date(2023, 10, 2), title="Feed outage 22-24 Sep, flood 29 Sep 2023")
h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, labelcolor=INK, fontsize=8.5, ncol=3, loc="lower center"); axes[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b")); axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
axes[0].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2)); axes[1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(HERE / "charts" / "02_events.png", dpi=150); plt.close(fig)

# ---- 03 detectors, and what holiday knowledge does to the holidays
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
ax = axes[0]; ks = ["rz", "sz", "szh", "si", "sih", "if", "ifh"]; xs = np.arange(len(ks)); w = 0.27
for j, (pt, c, lab) in enumerate((("conventional", GRAY, "conventional threshold"), ("1 alarm day a week (2022)", BLUE, "budget of 1 alarm day a week, set on 2022"), ("best on test", GREEN, "best on test (optimistic)"))):
    v = [op(k, "A", pt, "f1") for k in ks]; ax.bar(xs + (j - 1) * w, v, width=w * 0.92, color=c, label=lab)
    for xi, vi in zip(xs + (j - 1) * w, v): ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=6.5, color=INK, rotation=90, va="bottom")
ax.set_xticks(xs); ax.set_xticklabels(["rolling\nz", "seasonal\nz", "+hol.", "seasonal\nIQR", "+hol.", "forest", "+hol."], fontsize=8); ax.set_ylim(0, 0.75); ax.set_ylabel("F1 on all 48 labelled test windows"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, labelcolor=INK, fontsize=7.5, loc="upper right"); ax.set_title("F1 by detector (alarm days)", fontsize=12)
ax = axes[1]
hol = EV[(EV.cls == "holiday") & (EV.start >= "2023-01-01")].id.values
for k, c, ls in (("sz", BLUE, "-"), ("szh", GREEN, "-")):
    v = np.sort(DET[(DET.detector == k) & DET.id.isin(hol)].max_score.values)[::-1]
    ax.plot(np.arange(1, len(v) + 1), v, color=c, linewidth=2.2, label=NAME[k], marker="o", markersize=3.5)
ax.axhline(3, color=ORANGE, linestyle="--", linewidth=1.3); ax.text(1, 3.2, "z = 3", color=ORANGE, fontsize=8.5, ha="left", va="bottom")
ax.set_yscale("log"); ax.set_ylim(1, 60); ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(["1", "3", "10", "30"]); ax.set_xlabel("the 39 federal holidays of 2023 to 2026, most unusual first"); ax.set_ylabel("highest hourly z-score that day")
ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right"); ax.set_title("Knowing the holidays shrinks their scores", fontsize=12)
save(fig, "03_detectors.png")

# ---- 04 threshold: recall against false alarms
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, vw, ttl in ((axes[0], "A", "All 48 labelled windows"), (axes[1], "B", "9 disruptions only (marathon, snow, rain)")):
    for k in ("rz", "sz", "si", "if", "szh"):
        d = sw(k, vw); fa = d.fa_per_week.clip(lower=0.004)
        ax.plot(fa, d.recall, color=COL[k], linewidth=2 if k != "szh" else 1.6, linestyle="--" if k == "szh" else "-", label=NAME[k], zorder=2)
        ax.scatter([max(op(k, vw, "conventional", "fa_per_week"), 0.004)], [op(k, vw, "conventional", "recall")], color=COL[k], s=70, marker="o", edgecolor=INK, zorder=4)
        ax.scatter([max(op(k, vw, "1 alarm day a week (2022)", "fa_per_week"), 0.004)], [op(k, vw, "1 alarm day a week (2022)", "recall")], color=COL[k], s=70, marker="D", edgecolor=INK, zorder=4)
    ax.set_xscale("log"); ax.set_xlim(0.004, 10); ax.set_xticks([0.004, 0.01, 0.1, 1, 10]); ax.set_xticklabels(["0", "0.01", "0.1", "1", "10"]); ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("false-alarm days a week (log)"); ax.set_ylabel("share of windows found"); ax.set_title(ttl, fontsize=11.5)
axes[0].legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left"); axes[1].text(0.02, 0.97, "circle: conventional threshold\ndiamond: 1 alarm day a week,\nthreshold set on 2022", color=DIM, fontsize=8, transform=axes[1].transAxes, va="top", ha="left")
save(fig, "04_threshold.png")

# ---- 05 contamination: F1 against threshold
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
for ax, pair, xl in ((axes[0], ("sz", "sz_mean"), "z threshold"), (axes[1], ("if", "if_clean"), "forest score threshold")):
    for k, ls in zip(pair, ("-", "--")):
        d = sw(k, "A"); ax.plot(d.threshold, d.f1, color=COL[k], linewidth=2.2, linestyle=ls, label=NAME[k]); i = d.f1.idxmax(); ax.scatter([d.loc[i, "threshold"]], [d.loc[i, "f1"]], color=COL[k], s=45, zorder=4, edgecolor=INK)
        ax.axvline(A.CONV[k], color=COL[k], linestyle=":", linewidth=1.2)
    ax.set_xlabel(xl + " (dotted: conventional)"); ax.set_ylabel("F1, all labelled windows (test)"); ax.set_ylim(0, 0.6); ax.legend(frameon=False, labelcolor=INK, fontsize=8.5, loc="upper right")
axes[0].set_title("Baseline made of mean and sd vs median and MAD", fontsize=11); axes[1].set_title("Forest trained with and without the events", fontsize=11)
save(fig, "05_contamination.png")

# ---- 00 cover
fig, axes = plt.subplots(1, 2, figsize=(14, 8))
BUD = "1 alarm day a week (2022)"
facts = {k: (op("sz", "A", "conventional", k), op("sz", "A", BUD, k)) for k in ("f1", "fa_per_week")}
fig.suptitle(f"A z-score cries wolf {facts['fa_per_week'][0]:.1f} days a week; a threshold of {op('sz', 'A', BUD, 'threshold'):.0f} instead of 3 cuts that to {facts['fa_per_week'][1]:.1f} and triples F1", fontsize=19, fontweight="bold", x=0.04, ha="left", y=0.975)
zoom(axes[0], date(2026, 2, 19), date(2026, 2, 27), title="NYC taxi pickups in the 22-23 Feb 2026 blizzard"); axes[0].legend(frameon=False, labelcolor=INK, fontsize=10, loc="upper left")
axes[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b")); axes[0].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2))
ax = axes[1]; d = sw("sz", "A"); ax.plot(d.threshold, d.f1, color=BLUE, linewidth=3, label="seasonal z: F1 on labelled days"); ax2 = ax.twinx(); ax2.plot(d.threshold, d.fa_per_week, color=ORANGE, linewidth=3, label="false-alarm days a week"); ax2.set_ylim(0, 6.5); ax2.grid(False); ax2.spines["right"].set_visible(True); ax2.set_ylabel("false-alarm days a week", color=ORANGE); ax2.tick_params(axis="y", colors=ORANGE)
ax.axvline(3, color=DIM, linestyle=":"); ax.text(3.15, 0.6, "conventional z = 3", color=DIM, fontsize=11, rotation=90, va="top"); ax.axvline(8, color=GREEN, linestyle=":"); ax.text(8.15, 0.6, "z = 8 (1 alarm day a week)", color=GREEN, fontsize=11, rotation=90, va="top"); ax.set_xlim(1, 14); ax.set_ylim(0, 0.6); ax.set_xlabel("z threshold"); ax.set_ylabel("F1", color=BLUE); ax.set_title("Same detector, eight times fewer false alarms from the threshold alone", fontsize=14)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, frameon=False, labelcolor=INK, fontsize=11, loc="center right")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)
print("charts done")
