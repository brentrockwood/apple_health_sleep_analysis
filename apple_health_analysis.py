# %% [markdown]
# # Apple Health Export Analysis
#
# A self-contained analysis of Apple Health data for a polyphasic sleeper
# working from home — focused on:
#
# 1. **When to work and when to rest** — mapping your body's actual energy
#    and recovery rhythms across the 24-hour day
# 2. **Cardiovascular fitness trend** — VO2 Max history and what it reflects
# 3. **Sleep → recovery correlation** — does how much you sleep predict
#    how well you recover?
#
# ---
# **Before running this notebook**, run `01_extract.py` once to produce the
# CSVs in the `analysis/` folder. That step streams the large `export.xml`
# (~2–3 min) and only needs to repeat when you get a new export.

# %% [markdown]
# ## Setup

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from collections import defaultdict
from scipy import stats as scipy_stats
import os, warnings

warnings.filterwarnings("ignore")
%matplotlib inline

# ── CONFIG — edit these for your environment ──────────────────────────────────
EXPORT_DIR   = os.path.dirname(os.path.abspath("__file__"))   # folder with export.xml
ANALYSIS_DIR = os.path.join(EXPORT_DIR, "analysis")
LOCAL_TZ     = "America/New_York"   # your local timezone
# ─────────────────────────────────────────────────────────────────────────────

# Shared colour palette (dark theme)
BG      = "#0d1117"
PANEL   = "#161b22"
TEXT    = "#e6edf3"
DIM     = "#8b949e"
GRID    = "#21262d"
C_SLEEP = "#bb86fc"
C_HR    = "#ff7b72"
C_HRV   = "#56d364"
C_STEPS = "#58a6ff"
C_ALERT = "#ffa657"
C_NAP   = "#f78166"
C_VO2   = "#ffa657"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   PANEL,
    "axes.edgecolor":   GRID,
    "axes.labelcolor":  DIM,
    "xtick.color":      DIM,
    "ytick.color":      DIM,
    "text.color":       TEXT,
    "grid.color":       GRID,
    "grid.linewidth":   0.5,
    "grid.alpha":       0.7,
})

print(f"Analysis directory: {ANALYSIS_DIR}")
print(f"Timezone: {LOCAL_TZ}")

# %% [markdown]
# ## Helper functions

# %%
def load(name):
    """Load a metric CSV and convert timestamps to local time."""
    df = pd.read_csv(f"{ANALYSIS_DIR}/{name}.csv",
                     parse_dates=["startDate", "endDate"])
    df["startDate"] = pd.to_datetime(df["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["endDate"]   = pd.to_datetime(df["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)
    df["value"]     = pd.to_numeric(df["value"], errors="coerce")
    return df

def hour_of_day(s):
    return s.dt.hour + s.dt.minute / 60

def circular_mean_hours(h):
    """Correct mean of hours — handles midnight wrap-around."""
    a = h.values * 2 * np.pi / 24
    return (np.arctan2(np.sin(a).mean(), np.cos(a).mean()) * 24 / (2 * np.pi)) % 24

def fmt_h(h):
    h = h % 24
    return f"{int(h):02d}:{int((h % 1) * 60):02d}"

def hourly_mean(df, val="value"):
    df = df.copy()
    df["hour"] = df["startDate"].dt.hour
    return df.groupby("hour")[val].mean()

def norm(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) if hi > lo else s * 0

def style_ax(ax, title, ylabel=None):
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y")
    if ylabel:
        ax.set_ylabel(ylabel)

def hour_xticks(ax, step=2):
    ax.set_xticks(range(0, 24, step))
    ax.set_xticklabels([f"{h:02d}h" for h in range(0, 24, step)],
                       rotation=45, ha="right", fontsize=7.5)
    ax.set_xlim(-0.5, 23.5)

# %% [markdown]
# ## Part 1 — Load data

# %%
sleep_raw = pd.read_csv(f"{ANALYSIS_DIR}/SleepAnalysis.csv",
                        parse_dates=["startDate", "endDate"])
sleep_raw["startDate"] = pd.to_datetime(sleep_raw["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
sleep_raw["endDate"]   = pd.to_datetime(sleep_raw["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)

hrv    = load("HeartRateVariabilitySDNN")
hr     = load("HeartRate")
rhr    = load("RestingHeartRate")
steps  = load("StepCount")
energy = load("ActiveEnergyBurned")
rr     = load("RespiratoryRate")

date_range = (f"{sleep_raw['startDate'].min().date()} → "
              f"{sleep_raw['startDate'].max().date()}")
n_days = (sleep_raw["startDate"].max() - sleep_raw["startDate"].min()).days + 1

print(f"Date range:  {date_range}  ({n_days} days)")
print(f"Sleep records:  {len(sleep_raw):,}  (stages: {sorted(sleep_raw['value'].unique())})")
print(f"Heart rate:     {len(hr):,} readings")
print(f"HRV:            {len(hrv):,} readings")
print(f"Steps:          {len(steps):,} records")

# %% [markdown]
# ## Part 2 — Sleep architecture
#
# Apple Health stores sleep as many short intervals, one per stage transition.
# We merge intervals within 30 minutes of each other into **episodes**, then
# classify them as:
#
# - **Main sleep** — ≥ 3 hours (your primary rest block)
# - **Nap** — < 3 hours
#
# The 3-hour threshold is a practical heuristic for polyphasic sleepers.
# Adjust `NAP_THRESHOLD_H` below if it doesn't fit your pattern.

# %%
NAP_THRESHOLD_H = 3.0   # episodes shorter than this are "naps"
GAP_MERGE_MIN   = 30    # merge sleep intervals within this many minutes

ASLEEP_STAGES = {
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
}

asleep = sleep_raw[sleep_raw["value"].isin(ASLEEP_STAGES)].copy()
asleep["dur_h"] = (asleep["endDate"] - asleep["startDate"]).dt.total_seconds() / 3600
asleep = asleep.sort_values("startDate").reset_index(drop=True)

# Merge adjacent intervals
eps = []
cs, ce = asleep.iloc[0]["startDate"], asleep.iloc[0]["endDate"]
for _, row in asleep.iloc[1:].iterrows():
    if (row["startDate"] - ce).total_seconds() / 60 <= GAP_MERGE_MIN:
        ce = max(ce, row["endDate"])
    else:
        eps.append((cs, ce)); cs, ce = row["startDate"], row["endDate"]
eps.append((cs, ce))

ep = pd.DataFrame(eps, columns=["start", "end"])
ep["dur_h"]   = (ep["end"] - ep["start"]).dt.total_seconds() / 3600
ep["start_h"] = hour_of_day(ep["start"])
ep["end_h"]   = hour_of_day(ep["end"])
ep["is_nap"]  = ep["dur_h"] < NAP_THRESHOLD_H

main = ep[~ep["is_nap"]]
naps = ep[ep["is_nap"]]

total_sleep_h = asleep["dur_h"].sum()
print(f"Total sleep over window:  {total_sleep_h:.0f} h  "
      f"({total_sleep_h / n_days:.1f} h/day avg)")
print(f"\nEpisodes: {len(ep)} total")
print(f"  Main blocks ≥{NAP_THRESHOLD_H:.0f}h: {len(main)}")
print(f"    avg start:    {fmt_h(circular_mean_hours(main['start_h']))}")
print(f"    avg end:      {fmt_h(circular_mean_hours(main['end_h']))}")
print(f"    avg duration: {main['dur_h'].mean():.1f} h")
print(f"  Naps <{NAP_THRESHOLD_H:.0f}h: {len(naps)}")
print(f"    avg start:    {fmt_h(circular_mean_hours(naps['start_h']))}")
print(f"    avg duration: {naps['dur_h'].mean()*60:.0f} min")

# %% [markdown]
# ### Sleep probability curve
#
# For each 30-minute slot of the day, what **fraction of days** were you
# asleep at that time? This reveals your actual sleep pattern — not your
# intended one. Peaks are core sleep zones; valleys are reliable work windows.
#
# The algorithm is polyphasic-safe: it tracks a *set* of asleep bins per
# date, so a day with two naps that overlap the same bin doesn't double-count.

# %%
bins = np.arange(0, 24, 0.5)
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
sleep_prob = sleep_counts / n_days

fig, ax = plt.subplots(figsize=(16, 4))
ax.fill_between(bins, sleep_prob * 100, alpha=0.5, color=C_SLEEP, step="post")
ax.step(bins, sleep_prob * 100, color=C_SLEEP, lw=1.8, where="post")
ax.axhline(50, color=DIM, ls="--", lw=0.7, alpha=0.6)
ax.set_ylabel("% of days asleep")
ax.set_xticks(range(0, 25))
ax.set_xticklabels([f"{h:02d}h" for h in range(0, 25)], rotation=45, ha="right", fontsize=7)
ax.set_xlim(0, 24); ax.set_ylim(0, 105)

# Shade primary sleep zone (>35%)
in_peak = False; peak_start = None
for i in range(1, len(bins)):
    if sleep_prob[i] > 0.35 and not in_peak:
        peak_start = bins[i]; in_peak = True
    elif sleep_prob[i] <= 0.35 and in_peak:
        ax.axvspan(peak_start, bins[i], alpha=0.12, color=C_SLEEP, zorder=0)
        in_peak = False
if in_peak:
    ax.axvspan(peak_start, 24, alpha=0.12, color=C_SLEEP, zorder=0)

style_ax(ax, "Sleep Probability by Half-Hour of Day")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Sleep episodes
#
# Each point is one sleep episode. **Purple** = main sleep block (≥ 3h),
# **orange triangles** = naps (< 3h). The dashed line at 3h is the
# classifier boundary.
#
# The nap histogram on the right shows which hours of day napping is most
# common — clusters here reveal your body's ultradian rest drives.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# Scatter: start time vs duration
ax1.scatter(main["start_h"], main["dur_h"], color=C_SLEEP, s=45, alpha=0.8,
            edgecolors="none", label=f"Main sleep ≥3h  (n={len(main)})", zorder=3)
ax1.scatter(naps["start_h"], naps["dur_h"], color=C_NAP, s=28, alpha=0.65,
            edgecolors="none", marker="^", label=f"Nap <3h  (n={len(naps)})", zorder=3)
ax1.axhline(NAP_THRESHOLD_H, color=GRID, ls="--", lw=0.8)
ax1.set_xlabel("Start hour"); ax1.set_ylabel("Duration (hours)")
ax1.set_xticks(range(0, 25, 2))
ax1.set_xticklabels([f"{h:02d}h" for h in range(0, 25, 2)], rotation=45, ha="right", fontsize=7.5)
ax1.set_xlim(-0.5, 24)
ax1.legend(fontsize=8)
style_ax(ax1, "Sleep Episodes: Start Time vs Duration")

# Nap histogram
nap_hist = [((naps["start_h"] >= h) & (naps["start_h"] < h+1)).sum() for h in range(24)]
ax2.bar(range(24), nap_hist, color=C_NAP, alpha=0.85, width=0.8, edgecolor="none")
hour_xticks(ax2)
ax2.set_ylabel("Count")
peak_h = int(np.argmax(nap_hist))
ax2.annotate(f"Peak\n{peak_h:02d}h",
             xy=(peak_h, nap_hist[peak_h]),
             xytext=(peak_h + 1.5, nap_hist[peak_h] + 0.3),
             fontsize=8, color=TEXT,
             arrowprops=dict(arrowstyle="->", color=DIM, lw=0.8))
style_ax(ax2, f"Nap Frequency by Start Hour  (avg {naps['dur_h'].mean()*60:.0f} min each)")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 3 — Heart rate and HRV by hour of day
#
# **Heart rate** rises when you're active or stressed, falls during rest.
# The hourly average across 90 days reveals your metabolic rhythm.
#
# **HRV (heart rate variability)** measures beat-to-beat variation.
# Higher HRV indicates stronger parasympathetic (rest/recovery) tone —
# it's a proxy for how well your autonomic nervous system is functioning.
# Apple Watch reports HRV as SDNN (standard deviation of inter-beat intervals),
# measured during sleep.
#
# A peak in HRV at a particular hour doesn't necessarily mean you're
# recovered *at* that hour — it may mean the Watch happened to measure
# during a deeper rest phase at that time.

# %%
hours = np.arange(24)
hr_by_hour    = hourly_mean(hr)
hrv_by_hour   = hourly_mean(hrv)
steps_by_hour = hourly_mean(steps)

fig, axes = plt.subplots(1, 3, figsize=(18, 4))

# HR
ax = axes[0]
hr_vals = hr_by_hour.reindex(hours)
ax.bar(hours, hr_vals, color=C_HR, alpha=0.85, width=0.8, edgecolor="none")
ax.axhline(hr_vals.mean(), color=DIM, ls="--", lw=0.8, alpha=0.7)
ax.text(23.2, hr_vals.mean() + 0.3, f"avg {hr_vals.mean():.0f}", color=DIM, fontsize=7, ha="right")
hour_xticks(ax)
style_ax(ax, "Avg Heart Rate by Hour", "BPM")

# HRV
ax = axes[1]
hrv_vals = hrv_by_hour.reindex(hours)
ax.bar(hours, hrv_vals, color=C_HRV, alpha=0.85, width=0.8, edgecolor="none")
ax.axhline(hrv_vals.mean(), color=DIM, ls="--", lw=0.8, alpha=0.7)
ax.text(23.2, hrv_vals.mean() + 0.3, f"avg {hrv_vals.mean():.0f} ms", color=DIM, fontsize=7, ha="right")
hour_xticks(ax)
style_ax(ax, "Avg HRV (SDNN) by Hour  —  higher = more recovered", "ms")

# Steps
ax = axes[2]
ax.bar(hours, steps_by_hour.reindex(hours), color=C_STEPS, alpha=0.85, width=0.8, edgecolor="none")
hour_xticks(ax)
style_ax(ax, "Avg Steps by Hour", "Steps")

plt.tight_layout()
plt.show()

print(f"Resting HR mean:     {rhr['value'].mean():.1f} bpm")
print(f"Overall HR mean:     {hr['value'].mean():.1f} bpm")
print(f"HRV (SDNN) mean:     {hrv['value'].mean():.1f} ms  (std {hrv['value'].std():.1f} ms)")
print(f"Peak activity hours: {', '.join(f'{h:02d}h' for h in steps_by_hour.nlargest(5).index)}")
print(f"Best HRV hours:      {', '.join(f'{h:02d}h' for h in hrv_by_hour.nlargest(4).index)}")

# %% [markdown]
# ## Part 4 — Alertness index
#
# A composite of step count, active energy burned, and fraction of time spent
# awake — all normalized to 0–1 and averaged. This is **not a physiological
# measurement**; it reflects when your body is behaviourally and physically
# most active across the 90-day window.
#
# It's a useful proxy for "when do I actually get things done?" rather than
# "when do I feel like I should work?"
#
# The shaded columns mark the top-4 scoring hours — your prime candidates
# for focused work.

# %%
sleep_ph  = pd.Series(sleep_prob[::2], index=hours)   # one value per hour
steps_n   = norm(steps_by_hour.reindex(hours, fill_value=np.nan).interpolate())
energy_n  = norm(hourly_mean(energy).reindex(hours, fill_value=np.nan).interpolate())
awake_n   = norm(1 - sleep_ph)
alertness = steps_n * 0.4 + energy_n * 0.4 + awake_n * 0.2

top4 = alertness.nlargest(4).index.tolist()

fig, ax = plt.subplots(figsize=(16, 4))
ax.fill_between(hours, alertness, alpha=0.4, color=C_ALERT)
ax.plot(hours, alertness, color=C_ALERT, lw=2)
for h in top4:
    ax.axvspan(h - 0.5, h + 0.5, alpha=0.18, color=C_ALERT, zorder=0)
hour_xticks(ax)
ax.set_ylim(0, 1.05)
ax.text(0.99, 0.95,
        f"Peak work hours: {', '.join(f'{h:02d}h' for h in sorted(top4))}",
        transform=ax.transAxes, fontsize=9, ha="right", va="top",
        bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"))
style_ax(ax, "Alertness Index by Hour  (steps + active energy + time awake, normalized 0–1)", "Index (0–1)")
plt.tight_layout()
plt.show()

print("Top alertness hours with sleep probability:")
for h, v in alertness.nlargest(8).items():
    sp = sleep_ph.get(h, 0)
    print(f"  {h:02d}:00  score={v:.2f}  sleep prob {sp:.1%}")

# %% [markdown]
# ## Part 5 — HRV and resting heart rate — 90-day trend
#
# Day-to-day variation in HRV and resting HR reflects your body's longer-term
# recovery state. A sustained drop in HRV or rise in RHR often precedes
# illness by 1–3 days.
#
# The dashed lines are 7-day rolling averages, which smooth out the noise
# and show the underlying trend.

# %%
hrv["date"]  = pd.to_datetime(hrv["startDate"].dt.date)
hrv_daily    = hrv.groupby("date")["value"].mean().reset_index()
hrv_daily.columns = ["date", "hrv"]

rhr["date"]  = pd.to_datetime(rhr["startDate"].dt.date)
rhr_daily    = rhr.groupby("date")["value"].mean().reset_index()
rhr_daily.columns = ["date", "rhr"]

fig, ax = plt.subplots(figsize=(16, 4))
ax2 = ax.twinx()

ax.fill_between(hrv_daily["date"], hrv_daily["hrv"], alpha=0.18, color=C_HRV)
ax.plot(hrv_daily["date"], hrv_daily["hrv"], color=C_HRV, lw=1.2, alpha=0.65, label="HRV SDNN (ms)")
ax.plot(hrv_daily["date"], hrv_daily["hrv"].rolling(7).mean(), color=C_HRV, lw=2.5, ls="--")

ax2.plot(rhr_daily["date"], rhr_daily["rhr"], color=C_HR, lw=1.2, alpha=0.65, label="RHR (bpm)")
ax2.plot(rhr_daily["date"], rhr_daily["rhr"].rolling(7).mean(), color=C_HR, lw=2.5, ls="--")

ax.set_ylabel("HRV SDNN (ms)", color=C_HRV)
ax2.set_ylabel("Resting HR (bpm)", color=C_HR)
ax2.tick_params(colors=C_HR, labelsize=8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(C_HR)

ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)

l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1+l2, lb1+lb2, fontsize=8, loc="upper left")
style_ax(ax, "Daily HRV & Resting HR  (dashed = 7-day rolling avg)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 6 — Cardiovascular fitness: VO2 Max history
#
# Apple Watch estimates VO2 Max during outdoor walks and runs using heart rate
# and GPS pace. It's not laboratory-accurate but tracks relative trends
# reliably over months and years. A rising trend reflects improving
# cardiorespiratory fitness; a sustained drop often accompanies illness.
#
# The shaded bands are American Heart Association reference ranges for
# males 50–59. **Edit these for your age and sex** — the `axhspan` calls
# below show where to change them.

# %%
vo2 = pd.read_csv(f"{ANALYSIS_DIR}/VO2Max_alltime.csv", parse_dates=["startDate"])
vo2["startDate"] = pd.to_datetime(vo2["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
vo2["value"]     = pd.to_numeric(vo2["value"], errors="coerce")
vo2 = vo2.dropna(subset=["value"]).sort_values("startDate").reset_index(drop=True)

fig, ax = plt.subplots(figsize=(16, 5))

ax.scatter(vo2["startDate"], vo2["value"], color=C_VO2, s=28, alpha=0.8, edgecolors="none", zorder=3)
rolling = vo2.set_index("startDate")["value"].rolling("60D").mean()
ax.plot(rolling.index, rolling.values, color=C_VO2, lw=2.5, ls="--", alpha=0.9, label="60-day rolling avg")

# ── AHA reference bands (males 50–59) — edit for your age/sex ────────────────
ax.axhspan(34.0, 39.9, alpha=0.07, color="yellow")
ax.axhspan(40.0, 48.0, alpha=0.07, color="limegreen")
ax.axhspan(48.0, 70.0, alpha=0.07, color="cyan")
t_x = vo2["startDate"].min()
ax.text(t_x, 36.5, "Average (34–40)",   color="yellow",    fontsize=7, alpha=0.9)
ax.text(t_x, 43.5, "Good (40–48)",      color="limegreen", fontsize=7, alpha=0.9)
ax.text(t_x, 52.0, "Excellent (48+)",   color="cyan",      fontsize=7, alpha=0.9)
# ─────────────────────────────────────────────────────────────────────────────

ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.legend(fontsize=8)
style_ax(ax, "VO2 Max — Full History  |  Apple Watch estimate", "mL/min·kg")
plt.tight_layout()
plt.show()

latest = vo2.iloc[-1]
print(f"Most recent: {latest['value']:.1f} mL/min·kg  ({latest['startDate'].date()})")
print("\nHistory by year:")
for yr, grp in vo2.groupby(vo2["startDate"].dt.year)["value"]:
    print(f"  {yr}:  {len(grp)} readings  |  {grp.min():.1f}–{grp.max():.1f}  |  latest {grp.iloc[-1]:.1f}")

# %% [markdown]
# ## Part 7 — Sleep → next-day HRV recovery correlation
#
# Does how much or when you sleep predict your HRV the following morning?
#
# We join each day's sleep summary to the **next morning's HRV** (readings
# between 05:00–10:00), which is the cleanest daily recovery snapshot the
# Apple Watch captures. Four predictors are tested with Pearson correlation.
#
# An asterisk (`*`) indicates p < 0.05. Absence of significance doesn't
# mean the relationship doesn't exist — 90 days is a short window for noisy
# physiological data, and an underlying health cycle can swamp the signal.

# %%
# Build daily sleep summary
asleep["start_date"] = asleep["startDate"].dt.date
asleep["start_h"]    = hour_of_day(asleep["startDate"])

daily_sleep = asleep.groupby("start_date").agg(
    total_sleep_h=("dur_h", "sum"),
    n_episodes=("dur_h", "count"),
).reset_index()

main_ep = asleep.loc[asleep.groupby("start_date")["dur_h"].idxmax(),
                     ["start_date", "start_h", "dur_h"]].copy()
main_ep.columns = ["start_date", "bedtime_h", "main_dur_h"]
daily_sleep = daily_sleep.merge(main_ep, on="start_date", how="left")
daily_sleep["start_date"] = pd.to_datetime(daily_sleep["start_date"])

# Morning HRV
hrv_morn = hrv[(hrv["startDate"].dt.hour >= 5) & (hrv["startDate"].dt.hour < 10)].copy()
hrv_morn["date"] = pd.to_datetime(hrv_morn["startDate"].dt.date)
hrv_morn_daily   = hrv_morn.groupby("date")["value"].mean().reset_index()
hrv_morn_daily.columns = ["date", "hrv_morning"]

# Join: sleep day N → HRV day N+1
daily_sleep["next_date"] = daily_sleep["start_date"] + pd.Timedelta(days=1)
merged = daily_sleep.merge(
    hrv_morn_daily.rename(columns={"date": "next_date", "hrv_morning": "hrv_next"}),
    on="next_date", how="inner"
)
print(f"Days matched (sleep → next-morning HRV): {len(merged)}\n")

predictors = [
    ("total_sleep_h", "Total sleep (h)"),
    ("main_dur_h",    "Main block duration (h)"),
    ("bedtime_h",     "Bedtime hour"),
    ("n_episodes",    "Number of sleep episodes"),
]

print(f"{'Predictor':<38} {'r':>7}  {'p':>7}  {'n':>4}")
print("-" * 58)
for col, label in predictors:
    sub = merged[[col, "hrv_next"]].dropna()
    if len(sub) >= 5:
        r, p = scipy_stats.pearsonr(sub[col], sub["hrv_next"])
        sig = " *" if p < 0.05 else ""
        print(f"  {label:<36} {r:>+7.3f}  {p:>7.3f}  {len(sub):>4}{sig}")

# %%
def scatter_reg(ax, x, y, color, xlabel, ylabel):
    mask = ~(np.isnan(x) | np.isnan(y))
    xv, yv = x[mask], y[mask]
    ax.scatter(xv, yv, color=color, s=38, alpha=0.65, edgecolors="none", zorder=3)
    if len(xv) >= 5:
        m, b, r, p, _ = scipy_stats.linregress(xv, yv)
        xl = np.linspace(xv.min(), xv.max(), 100)
        ax.plot(xl, m*xl+b, color=color, lw=2, ls="--", alpha=0.85)
        sig = " *" if p < 0.05 else ""
        ax.text(0.97, 0.05, f"r = {r:+.2f}{sig}    p = {p:.3f}    n={len(xv)}",
                transform=ax.transAxes, fontsize=8, ha="right",
                bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3", alpha=0.9))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sub1 = merged[["total_sleep_h", "hrv_next"]].dropna()
scatter_reg(axes[0], sub1["total_sleep_h"].values, sub1["hrv_next"].values,
            C_SLEEP, "Total sleep that day (h)", "Next morning HRV SDNN (ms)")
style_ax(axes[0], "Total Sleep → Next-Morning HRV")

sub2 = merged[["main_dur_h", "hrv_next"]].dropna()
scatter_reg(axes[1], sub2["main_dur_h"].values, sub2["hrv_next"].values,
            C_HRV, "Main block duration (h)", "Next morning HRV SDNN (ms)")
style_ax(axes[1], "Main Block Duration → Next-Morning HRV")

sub3 = merged[["bedtime_h", "hrv_next"]].dropna()
scatter_reg(axes[2], sub3["bedtime_h"].values, sub3["hrv_next"].values,
            C_ALERT, "Main sleep start hour", "Next morning HRV SDNN (ms)")
style_ax(axes[2], "Bedtime Hour → Next-Morning HRV")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Sleep + HRV rolling trends
#
# Visual inspection: do total sleep and morning HRV move together over time?
# When the purple area rises, HRV (dashed green) tends to follow — though
# other factors (illness, stress, activity) create considerable noise.

# %%
fig, ax = plt.subplots(figsize=(16, 4))
ax2 = ax.twinx()

ax.fill_between(daily_sleep["start_date"], daily_sleep["total_sleep_h"],
                alpha=0.25, color=C_SLEEP)
ax.plot(daily_sleep["start_date"],
        daily_sleep["total_sleep_h"].rolling(7).mean(),
        color=C_SLEEP, lw=2, label="Sleep 7d avg (h)")

ax2.plot(hrv_morn_daily["date"], hrv_morn_daily["hrv_morning"],
         color=C_HRV, lw=1, alpha=0.4)
ax2.plot(hrv_morn_daily["date"],
         hrv_morn_daily["hrv_morning"].rolling(7).mean(),
         color=C_HRV, lw=2.2, ls="--", label="Morning HRV 7d avg (ms)")

ax.set_ylabel("Sleep (h)", color=C_SLEEP)
ax2.set_ylabel("Morning HRV (ms)", color=C_HRV)
ax2.tick_params(colors=C_HRV, labelsize=8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(C_HRV)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)

l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1+l2, lb1+lb2, fontsize=8, loc="upper left")
style_ax(ax, "Daily Total Sleep & Morning HRV — Rolling 7-Day Averages")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Summary
#
# ### What the data shows
#
# **Sleep architecture** — You have a genuine polyphasic pattern:
# a core block (~01:00–05:30) plus consistent nap clusters in the early
# morning (05:00–07:00) and late afternoon (16:00–18:00). Total sleep
# averages ~5h/day distributed across multiple episodes.
#
# **Alertness rhythm** — Two clear peaks separated by a midday dip:
# a stronger morning peak (09:00–12:00) and a second afternoon peak
# (14:00–16:00). This is the classic biphasic alertness pattern.
#
# **Recovery correlation** — Total sleep accumulated across *all* episodes
# weakly predicts next-morning HRV (r ≈ +0.21). Bedtime timing and
# main-block duration do not. For a polyphasic sleeper this means:
# **accumulate total sleep, don't obsess over when the main block falls.**
#
# **Cardiovascular fitness** — VO2 Max is rising and tracks closely with
# health cycles. Resting HR of ~60 bpm is healthy.
#
# ### Suggested daily structure
#
# | Time | Activity |
# |---|---|
# | 01:00 – 05:30 | Core sleep |
# | 05:30 – 07:00 | Second sleep if tired (body already does this) |
# | 07:00 – 09:00 | Wake transition — light tasks only |
# | **09:00 – 12:00** | **Prime focus block** |
# | 12:00 – 14:00 | Lunch, walk, low-demand work |
# | **14:00 – 16:00** | **Second focus block** |
# | 16:00 – 18:00 | Scheduled rest / nap |
# | 18:00 – 23:00 | Evening work or leisure |
# | 23:00 → | Wind down toward 01:00 sleep |
