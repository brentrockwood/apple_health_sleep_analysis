# %% [markdown]
# # Step 2: Circadian & Ultradian Rhythm Analysis
#
# Answers: *When should I work? When should I rest?*
#
# Uses sleep staging, heart rate, HRV, and step count to map your body's
# natural energy and recovery rhythms across the 24-hour cycle.
#
# **Run 01_extract.py first.**

# %%
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # change to "inline" inside a Jupyter notebook
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from collections import defaultdict
import os

ANALYSIS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")

# Colour scheme (dark theme)
DARK   = "#0d1117"; PANEL  = "#161b22"; TEXT   = "#e6edf3"; DIM    = "#8b949e"
GRID   = "#21262d"; C_SLEEP = "#bb86fc"; C_HR  = "#ff7b72"; C_HRV  = "#56d364"
C_STEPS = "#58a6ff"; C_ALERT = "#ffa657"; C_NAP = "#f78166"

# %%
# ── Helpers ───────────────────────────────────────────────────────────────────

LOCAL_TZ = "America/New_York"   # change to your timezone

def load(name, numeric_value=True):
    df = pd.read_csv(f"{ANALYSIS_DIR}/{name}.csv", parse_dates=["startDate", "endDate"])
    df["startDate"] = pd.to_datetime(df["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["endDate"]   = pd.to_datetime(df["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)
    if numeric_value and "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df

def hour_of_day(s):
    return s.dt.hour + s.dt.minute / 60

def circular_mean_hours(h):
    """Mean hour accounting for midnight wrap-around."""
    a = h.values * 2 * np.pi / 24
    return (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) * 24 / (2 * np.pi)) % 24

def fmt_h(h):
    h = h % 24
    return f"{int(h):02d}:{int((h % 1) * 60):02d}"

def hourly_mean(df, val="value", time="startDate"):
    df = df.copy(); df["hour"] = df[time].dt.hour
    return df.groupby("hour")[val].mean()

def norm(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0

def style_ax(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=10, fontweight="bold", pad=7)
    ax.tick_params(colors=DIM, labelsize=8)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]: ax.spines[sp].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.5, alpha=0.8)
    ax.yaxis.label.set_color(DIM); ax.xaxis.label.set_color(DIM)

def hour_xticks(ax):
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 2)], rotation=45, ha="right", fontsize=7.5)
    ax.set_xlim(-0.5, 23.5)

# %%
# ── Load data ─────────────────────────────────────────────────────────────────

sleep_raw = pd.read_csv(f"{ANALYSIS_DIR}/SleepAnalysis.csv", parse_dates=["startDate", "endDate"])
sleep_raw["startDate"] = pd.to_datetime(sleep_raw["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
sleep_raw["endDate"]   = pd.to_datetime(sleep_raw["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)

hrv    = load("HeartRateVariabilitySDNN")
hr     = load("HeartRate")
rhr    = load("RestingHeartRate")
steps  = load("StepCount")
energy = load("ActiveEnergyBurned")
rr     = load("RespiratoryRate")

# %%
# ── Build sleep episodes ──────────────────────────────────────────────────────
# Apple Health records sleep in many short intervals by stage. We merge intervals
# that are within 30 minutes of each other into a single "episode", then classify
# episodes as "main sleep" (≥3h) or "nap" (<3h).

ASLEEP_STAGES = {
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
}

asleep = sleep_raw[sleep_raw["value"].isin(ASLEEP_STAGES)].copy()
asleep["dur_h"]    = (asleep["endDate"] - asleep["startDate"]).dt.total_seconds() / 3600
asleep = asleep.sort_values("startDate").reset_index(drop=True)

# Merge adjacent intervals
episodes = []
cs, ce = asleep.iloc[0]["startDate"], asleep.iloc[0]["endDate"]
for _, row in asleep.iloc[1:].iterrows():
    gap = (row["startDate"] - ce).total_seconds() / 60
    if gap <= 30:
        ce = max(ce, row["endDate"])
    else:
        episodes.append((cs, ce)); cs, ce = row["startDate"], row["endDate"]
episodes.append((cs, ce))

ep = pd.DataFrame(episodes, columns=["start", "end"])
ep["dur_h"]   = (ep["end"] - ep["start"]).dt.total_seconds() / 3600
ep["start_h"] = hour_of_day(ep["start"])
ep["end_h"]   = hour_of_day(ep["end"])
ep["is_nap"]  = ep["dur_h"] < 3.0

main_sleeps = ep[~ep["is_nap"]]
naps        = ep[ep["is_nap"]]

print(f"Sleep episodes: {len(ep)} total — {len(main_sleeps)} main (≥3h), {len(naps)} naps (<3h)")
print(f"Main sleep:  avg start {fmt_h(circular_mean_hours(main_sleeps['start_h']))}, "
      f"avg end {fmt_h(circular_mean_hours(main_sleeps['end_h']))}, "
      f"avg duration {main_sleeps['dur_h'].mean():.1f}h")
print(f"Naps:        avg start {fmt_h(circular_mean_hours(naps['start_h']))}, "
      f"avg duration {naps['dur_h'].mean()*60:.0f} min")

# %%
# ── Sleep probability by half-hour ───────────────────────────────────────────
# For each 30-minute bin, what fraction of days was the person asleep?
# Uses a per-date set to avoid counting multiple episodes twice (polyphasic-safe).

bins = np.arange(0, 24, 0.5)
total_days = (asleep["startDate"].max() - asleep["startDate"].min()).days + 1

date_bins = defaultdict(set)
for _, row in asleep.iterrows():
    sh = hour_of_day(pd.Series([row["startDate"]]))[0]
    eh = hour_of_day(pd.Series([row["endDate"]]))[0]
    dk = row["startDate"].date()
    if eh < sh: eh += 24
    for i, b in enumerate(bins):
        be = b + 0.5
        ov = max(0, min(be, eh) - max(b, sh))
        if ov <= 0 and eh > 24:
            ov = max(0, min(be, eh - 24) - max(b, sh - 24))
        if ov > 0:
            date_bins[dk].add(i)

sleep_counts = np.zeros(len(bins))
for db in date_bins.values():
    for i in db: sleep_counts[i] += 1
sleep_prob = sleep_counts / total_days

# %%
# ── Hourly metrics ────────────────────────────────────────────────────────────

hours = np.arange(24)
hr_by_hour     = hourly_mean(hr)
hrv_by_hour    = hourly_mean(hrv)
steps_by_hour  = hourly_mean(steps)
energy_by_hour = hourly_mean(energy)
rr_by_hour     = hourly_mean(rr)

# Daily summaries for trend chart
hrv["date"]  = pd.to_datetime(hrv["startDate"].dt.date)
hrv_daily    = hrv.groupby("date")["value"].mean().reset_index()
hrv_daily.columns = ["date", "hrv"]

rhr["date"]  = pd.to_datetime(rhr["startDate"].dt.date)
rhr_daily    = rhr.groupby("date")["value"].mean().reset_index()
rhr_daily.columns = ["date", "rhr"]

# %%
# ── Alertness index ───────────────────────────────────────────────────────────
# Composite of activity (steps + energy) weighted by time spent awake.
# Ranges 0–1; higher = your body is physically and behaviourally more active.

sleep_ph  = pd.Series(sleep_prob[::2], index=hours)   # one value per hour
steps_n   = norm(steps_by_hour.reindex(hours, fill_value=np.nan).interpolate())
energy_n  = norm(energy_by_hour.reindex(hours, fill_value=np.nan).interpolate())
awake_n   = norm(1 - sleep_ph)
alertness = steps_n * 0.4 + energy_n * 0.4 + awake_n * 0.2

top4 = alertness.nlargest(4).index.tolist()
print(f"\nPeak alertness hours: {', '.join(f'{h:02d}:00' for h in sorted(top4))}")
print(f"Sleep probability peak: {bins[sleep_prob.argmax()]:04.1f}h at {sleep_prob.max():.1%}")

# %%
# ── Plot ──────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 22))
fig.patch.set_facecolor(DARK)
gs = GridSpec(5, 2, figure=fig, hspace=0.52, wspace=0.32,
              top=0.965, bottom=0.04, left=0.07, right=0.97)

# A: Sleep probability across the day
ax = fig.add_subplot(gs[0, :])
style_ax(ax, "Sleep Probability by Half-Hour of Day  —  fraction of days you were asleep at that time")
ax.fill_between(bins, sleep_prob * 100, alpha=0.5, color=C_SLEEP, step="post")
ax.step(bins, sleep_prob * 100, color=C_SLEEP, linewidth=1.8, where="post")
ax.axhline(50, color=DIM, ls="--", lw=0.7, alpha=0.6)
ax.set_ylabel("% of days asleep", color=DIM)
ax.set_xticks(range(0, 25, 1))
ax.set_xticklabels([f"{h:02d}h" for h in range(0, 25)], rotation=45, ha="right", fontsize=7)
ax.set_xlim(0, 24); ax.set_ylim(0, 105)
peak_start = None
for i in range(1, len(bins) - 1):   # shade regions >35%
    if sleep_prob[i] > 0.35 and sleep_prob[i-1] <= 0.35:
        peak_start = bins[i]
    if sleep_prob[i] <= 0.35 and sleep_prob[i-1] > 0.35 and peak_start is not None:
        ax.axvspan(peak_start, bins[i], alpha=0.12, color=C_SLEEP, zorder=0)
        peak_start = None
if peak_start is not None:  # handle region that extends to end of axis
    ax.axvspan(peak_start, 24, alpha=0.12, color=C_SLEEP, zorder=0)

# B: Sleep episodes scatter
ax = fig.add_subplot(gs[1, 0])
style_ax(ax, "Sleep Episodes: Start Time vs Duration")
ax.scatter(main_sleeps["start_h"], main_sleeps["dur_h"],
           color=C_SLEEP, s=45, alpha=0.8, edgecolors="none",
           label=f"Main sleep ≥3h  (n={len(main_sleeps)})", zorder=3)
ax.scatter(naps["start_h"], naps["dur_h"],
           color=C_NAP, s=28, alpha=0.65, edgecolors="none", marker="^",
           label=f"Nap <3h  (n={len(naps)})", zorder=3)
ax.axhline(3, color=GRID, ls="--", lw=0.8)
ax.set_xlabel("Start hour"); ax.set_ylabel("Duration (hours)")
ax.set_xticks(range(0, 25, 2))
ax.set_xticklabels([f"{h:02d}h" for h in range(0, 25, 2)], rotation=45, ha="right", fontsize=7.5)
ax.set_xlim(-0.5, 24)
ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=8, framealpha=0.8, edgecolor=GRID)

# C: Nap frequency histogram
ax = fig.add_subplot(gs[1, 1])
style_ax(ax, f"Nap Frequency by Start Hour  (n={len(naps)}, avg {naps['dur_h'].mean()*60:.0f} min each)")
nap_hist = [((naps["start_h"] >= h) & (naps["start_h"] < h + 1)).sum() for h in range(24)]
ax.bar(range(24), nap_hist, color=C_NAP, alpha=0.85, width=0.8, edgecolor="none")
hour_xticks(ax); ax.set_ylabel("Count")
peak_h = int(np.argmax(nap_hist))
ax.annotate(f"Peak\n{peak_h:02d}h",
            xy=(peak_h, nap_hist[peak_h]),
            xytext=(peak_h + 1.5, nap_hist[peak_h] + 0.3),
            color=TEXT, fontsize=8,
            arrowprops=dict(arrowstyle="->", color=DIM, lw=0.8))

# D: Heart rate by hour
ax = fig.add_subplot(gs[2, 0])
style_ax(ax, "Avg Heart Rate by Hour of Day")
hr_vals = hr_by_hour.reindex(hours)
ax.bar(hours, hr_vals, color=C_HR, alpha=0.85, width=0.8, edgecolor="none")
ax.axhline(hr_vals.mean(), color=DIM, ls="--", lw=0.8, alpha=0.7)
hour_xticks(ax); ax.set_ylabel("BPM")

# E: HRV by hour
ax = fig.add_subplot(gs[2, 1])
style_ax(ax, "Avg HRV (SDNN) by Hour of Day  —  higher = more recovered")
hrv_vals = hrv_by_hour.reindex(hours)
ax.bar(hours, hrv_vals, color=C_HRV, alpha=0.85, width=0.8, edgecolor="none")
ax.axhline(hrv_vals.mean(), color=DIM, ls="--", lw=0.8, alpha=0.7)
hour_xticks(ax); ax.set_ylabel("ms")

# F: Steps by hour
ax = fig.add_subplot(gs[3, 0])
style_ax(ax, "Avg Steps by Hour of Day")
ax.bar(hours, steps_by_hour.reindex(hours), color=C_STEPS, alpha=0.85, width=0.8, edgecolor="none")
hour_xticks(ax); ax.set_ylabel("Steps")

# G: Alertness index
ax = fig.add_subplot(gs[3, 1])
style_ax(ax, "Alertness Index by Hour  (steps + active energy + time awake, normalized 0–1)")
ax.fill_between(hours, alertness, alpha=0.4, color=C_ALERT)
ax.plot(hours, alertness, color=C_ALERT, lw=2)
for h in top4:
    ax.axvspan(h - 0.5, h + 0.5, alpha=0.15, color=C_ALERT, zorder=0)
hour_xticks(ax); ax.set_ylabel("Index (0–1)"); ax.set_ylim(0, 1.05)
ax.text(0.99, 0.95, f"Peak work hours: {', '.join(f'{h:02d}h' for h in sorted(top4))}",
        transform=ax.transAxes, color=TEXT, fontsize=8, ha="right", va="top",
        bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"))

# H: HRV + RHR daily trend
ax = fig.add_subplot(gs[4, :])
style_ax(ax, "Daily HRV (SDNN) & Resting Heart Rate — trend  (dashed = 7-day rolling avg)")
ax2 = ax.twinx()
ax.fill_between(hrv_daily["date"], hrv_daily["hrv"], alpha=0.18, color=C_HRV)
ax.plot(hrv_daily["date"], hrv_daily["hrv"], color=C_HRV, lw=1.2, alpha=0.7, label="HRV SDNN (ms)")
if len(hrv_daily) >= 7:
    ax.plot(hrv_daily["date"], hrv_daily["hrv"].rolling(7).mean(), color=C_HRV, lw=2.5, ls="--")
ax2.plot(rhr_daily["date"], rhr_daily["rhr"], color=C_HR, lw=1.2, alpha=0.7, label="RHR (bpm)")
if len(rhr_daily) >= 7:
    ax2.plot(rhr_daily["date"], rhr_daily["rhr"].rolling(7).mean(), color=C_HR, lw=2.5, ls="--")
ax.set_ylabel("HRV SDNN (ms)", color=C_HRV)
ax2.set_ylabel("Resting HR (bpm)", color=C_HR)
ax2.tick_params(colors=C_HR, labelsize=8)
for sp in ["top"]: ax2.spines[sp].set_visible(False)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(C_HR)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1+l2, lb1+lb2, facecolor=PANEL, labelcolor=TEXT, fontsize=8,
          loc="upper left", framealpha=0.9, edgecolor=GRID)

date_range = f"{asleep['startDate'].min().date()} – {asleep['startDate'].max().date()}"
fig.suptitle(f"Apple Health — Chronobiology & Daily Rhythm Analysis  ({date_range})",
             color=TEXT, fontsize=13, fontweight="bold")

out = os.path.join(ANALYSIS_DIR, "chronobiology.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
print(f"\nSaved: {out}")
plt.close()

# %%
# ── Summary printout ──────────────────────────────────────────────────────────

print("\n" + "="*65)
print("CHRONOBIOLOGY SUMMARY")
print("="*65)

print(f"\n▶ SLEEP  ({total_days} days, {asleep['dur_h'].sum():.0f} h total, "
      f"{asleep['dur_h'].sum()/total_days:.1f} h/day avg)")

print(f"\n  Main blocks (≥3h): {len(main_sleeps)}")
print(f"    avg start:    {fmt_h(circular_mean_hours(main_sleeps['start_h']))}")
print(f"    avg end:      {fmt_h(circular_mean_hours(main_sleeps['end_h']))}")
print(f"    avg duration: {main_sleeps['dur_h'].mean():.1f} h")

print(f"\n  Naps (<3h): {len(naps)}")
print(f"    avg duration: {naps['dur_h'].mean()*60:.0f} min")
print(f"    clusters (≥3 naps in that hour):")
for h in range(24):
    n = ((naps["start_h"] >= h) & (naps["start_h"] < h + 1)).sum()
    if n >= 3:
        avg_d = naps[(naps["start_h"] >= h) & (naps["start_h"] < h+1)]["dur_h"].mean() * 60
        print(f"      {h:02d}:00  →  {n} naps, avg {avg_d:.0f} min")

print(f"\n▶ CARDIOVASCULAR")
print(f"  HRV (SDNN)  mean: {hrv['value'].mean():.1f} ms  (std {hrv['value'].std():.1f} ms)")
print(f"  Resting HR  mean: {rhr['value'].mean():.1f} bpm")
print(f"  Overall HR  mean: {hr['value'].mean():.1f} bpm")
print(f"  Best HRV hours:  {', '.join(f'{h:02d}h' for h in hrv_by_hour.nlargest(4).index)}")
print(f"  Lowest HR hours: {', '.join(f'{h:02d}h' for h in hr_by_hour.nsmallest(3).index)}")

print(f"\n▶ ACTIVITY")
daily_steps = steps.groupby(steps["startDate"].dt.date)["value"].sum()
print(f"  Avg steps/day: {daily_steps.mean():.0f}  (median {daily_steps.median():.0f})")
print(f"  Peak activity: {', '.join(f'{h:02d}h' for h in steps_by_hour.nlargest(5).index)}")

print(f"\n▶ ALERTNESS INDEX (top hours for focused work)")
for h, v in alertness.nlargest(6).items():
    sp = sleep_ph.get(h, 0)
    print(f"  {h:02d}:00  score={v:.2f}  (sleep prob {sp:.1%})")
