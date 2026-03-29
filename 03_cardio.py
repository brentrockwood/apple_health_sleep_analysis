# %% [markdown]
# # Step 3: Cardiovascular Fitness Trend
#
# Plots VO2 Max history (full archive), step patterns by hour,
# and the 90-day HRV + resting heart rate trend.
#
# VO2 Max is Apple Watch's estimate of cardiorespiratory fitness.
# The watch calculates it during outdoor walks/runs using heart rate + GPS pace.
# It's not lab-accurate but is consistent enough to track trends over months/years.
#
# **Run 01_extract.py first.**

# %%
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # change to "inline" inside Jupyter
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

ANALYSIS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
LOCAL_TZ = "America/New_York"

DARK   = "#0d1117"; PANEL  = "#161b22"; TEXT   = "#e6edf3"; DIM    = "#8b949e"
GRID   = "#21262d"; C_HRV  = "#56d364"; C_HR   = "#ff7b72"; C_VO2  = "#ffa657"
C_STEPS = "#58a6ff"

# %%
def load(name, numeric_value=True):
    df = pd.read_csv(f"{ANALYSIS_DIR}/{name}.csv", parse_dates=["startDate", "endDate"])
    df["startDate"] = pd.to_datetime(df["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["endDate"]   = pd.to_datetime(df["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)
    if numeric_value and "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df

def style(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=10.5, fontweight="bold", pad=7)
    ax.tick_params(colors=DIM, labelsize=8)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]: ax.spines[sp].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.5, alpha=0.8)
    ax.yaxis.label.set_color(DIM); ax.xaxis.label.set_color(DIM)

# %%
# ── Load data ─────────────────────────────────────────────────────────────────

# VO2 Max: full archive (not just last 90 days)
vo2 = pd.read_csv(f"{ANALYSIS_DIR}/VO2Max_alltime.csv", parse_dates=["startDate"])
vo2["startDate"] = pd.to_datetime(vo2["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
vo2["value"]     = pd.to_numeric(vo2["value"], errors="coerce")
vo2 = vo2.dropna(subset=["value"]).sort_values("startDate").reset_index(drop=True)

# 90-day data
steps = load("StepCount")
steps["value"] = pd.to_numeric(steps["value"], errors="coerce")
steps["hour"]  = steps["startDate"].dt.hour
steps_by_hour  = steps.groupby("hour")["value"].mean()

hrv = load("HeartRateVariabilitySDNN")
hrv["date"]  = pd.to_datetime(hrv["startDate"].dt.date)
hrv_daily    = hrv.groupby("date")["value"].mean().reset_index()
hrv_daily.columns = ["date", "hrv"]

rhr = load("RestingHeartRate")
rhr["date"]  = pd.to_datetime(rhr["startDate"].dt.date)
rhr_daily    = rhr.groupby("date")["value"].mean().reset_index()
rhr_daily.columns = ["date", "rhr"]

# %%
# ── Print summary ─────────────────────────────────────────────────────────────

print("VO2 Max history:")
by_year = vo2.groupby(vo2["startDate"].dt.year)["value"]
for yr, grp in by_year:
    print(f"  {yr}: {len(grp)} readings  |  range {grp.min():.1f}–{grp.max():.1f}  |  latest {grp.iloc[-1]:.1f}")

latest = vo2.iloc[-1]
print(f"\nMost recent reading: {latest['value']:.1f} mL/min·kg  ({latest['startDate'].date()})")

# Age-adjusted context (edit these for your own demographics)
# Source: American Heart Association / Kaminsky et al. 2015
# For males 50-59: Below avg <34.0, Avg 34.0–39.9, Good 40.0–47.9, Excellent 48+
print("\nReference ranges for males 50–59 (AHA):")
print("  Below average: < 34.0")
print("  Average:       34.0 – 39.9")
print("  Good:          40.0 – 47.9")
print("  Excellent:     48.0+")

# %%
# ── Plot ──────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 1, figsize=(16, 15))
fig.patch.set_facecolor(DARK)

# Panel 1: VO2 Max full history
ax = axes[0]
style(ax, "VO2 Max (mL/min·kg) — Full History  |  Apple Watch estimate during outdoor walks/runs")
ax.scatter(vo2["startDate"], vo2["value"], color=C_VO2, s=28, alpha=0.8, edgecolors="none", zorder=3)
# 60-day rolling trend
vo2_idx = vo2.set_index("startDate")["value"]
rolling = vo2_idx.rolling("60D").mean()
ax.plot(rolling.index, rolling.values, color=C_VO2, lw=2.5, ls="--", alpha=0.85)

# Reference bands (edit for your age/sex — see comment above)
ax.axhspan(34.0, 39.9, alpha=0.07, color="yellow")
ax.axhspan(40.0, 48.0, alpha=0.07, color="limegreen")
ax.axhspan(48.0, 70.0, alpha=0.07, color="cyan")
ax.text(vo2["startDate"].min(), 36.5, "Average", color="yellow",   fontsize=7, alpha=0.8)
ax.text(vo2["startDate"].min(), 43.5, "Good",    color="limegreen", fontsize=7, alpha=0.8)
ax.text(vo2["startDate"].min(), 52.0, "Excellent",color="cyan",    fontsize=7, alpha=0.8)

ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.set_ylabel("VO2 Max (mL/min·kg)")

# Panel 2: Steps by hour (activity pattern)
ax = axes[1]
style(ax, "Avg Steps by Hour of Day  —  reveals walk/activity schedule")
colors = [C_HR if h in [4, 5, 6, 7] else C_STEPS if h in [9, 10, 11, 14, 15, 16] else DIM
          for h in range(24)]
ax.bar(range(24), steps_by_hour.reindex(range(24)), color=colors, alpha=0.85, width=0.8)
ax.set_xticks(range(24))
ax.set_xticklabels([f"{h:02d}h" for h in range(24)], rotation=45, ha="right", fontsize=7.5)
ax.set_xlim(-0.5, 23.5)
ax.set_ylabel("Avg steps per interval")

# Panel 3: HRV + RHR trend
ax = axes[2]
style(ax, "Daily HRV (SDNN) & Resting HR — 90-day trend  (dashed = 7-day rolling avg)")
ax2 = ax.twinx()

ax.fill_between(hrv_daily["date"], hrv_daily["hrv"], alpha=0.18, color=C_HRV)
ax.plot(hrv_daily["date"],  hrv_daily["hrv"],  color=C_HRV, lw=1.2, alpha=0.7, label="HRV SDNN (ms)")
ax2.plot(rhr_daily["date"], rhr_daily["rhr"],  color=C_HR,  lw=1.2, alpha=0.7, label="RHR (bpm)")

if len(hrv_daily) >= 7:
    ax.plot(hrv_daily["date"],  hrv_daily["hrv"].rolling(7).mean(),  color=C_HRV, lw=2.5, ls="--")
if len(rhr_daily) >= 7:
    ax2.plot(rhr_daily["date"], rhr_daily["rhr"].rolling(7).mean(),  color=C_HR,  lw=2.5, ls="--")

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

fig.suptitle("Cardiovascular Fitness Trend & Activity Detail", color=TEXT, fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.97])

out = os.path.join(ANALYSIS_DIR, "cardio_detail.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
print(f"\nSaved: {out}")
plt.close()
