# %% [markdown]
# # Step 4: Sleep → Next-Day HRV Recovery Correlation
#
# Does how much (or when) you sleep predict your HRV the next morning?
#
# HRV (heart rate variability) is a proxy for autonomic recovery — higher is
# generally better. Morning HRV, measured before you get up, is the cleanest
# daily snapshot of how well your body recovered overnight.
#
# This script tests four predictors:
#   - Total sleep accumulated across all episodes that day
#   - Duration of the single longest sleep block
#   - What hour the main block started (bedtime)
#   - Number of separate sleep episodes
#
# **Run 01_extract.py first.**

# %%
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # change to "inline" inside Jupyter
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats as scipy_stats
import os

ANALYSIS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
LOCAL_TZ = "America/New_York"

DARK   = "#0d1117"; PANEL  = "#161b22"; TEXT   = "#e6edf3"; DIM    = "#8b949e"
GRID   = "#21262d"; C_HRV  = "#56d364"; C_SLEEP = "#bb86fc"; C_ALERT = "#ffa657"

# %%
def load(name):
    df = pd.read_csv(f"{ANALYSIS_DIR}/{name}.csv", parse_dates=["startDate", "endDate"])
    df["startDate"] = pd.to_datetime(df["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["endDate"]   = pd.to_datetime(df["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)
    df["value"]     = pd.to_numeric(df["value"], errors="coerce")
    return df

def style(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=10, fontweight="bold", pad=7)
    ax.tick_params(colors=DIM, labelsize=8)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]: ax.spines[sp].set_color(GRID)
    ax.grid(color=GRID, lw=0.5, alpha=0.6)
    ax.yaxis.label.set_color(DIM); ax.xaxis.label.set_color(DIM)

def scatter_reg(ax, x, y, color, xlabel, ylabel):
    """Scatter plot with regression line and r/p annotation."""
    mask = ~(np.isnan(x) | np.isnan(y))
    xv, yv = x[mask], y[mask]
    ax.scatter(xv, yv, color=color, s=38, alpha=0.65, edgecolors="none", zorder=3)
    if len(xv) >= 5:
        m, b, r, p, _ = scipy_stats.linregress(xv, yv)
        xl = np.linspace(xv.min(), xv.max(), 100)
        ax.plot(xl, m * xl + b, color=color, lw=2, ls="--", alpha=0.85)
        sig = " *" if p < 0.05 else ""
        ax.text(0.97, 0.05, f"r = {r:+.2f}{sig}    p = {p:.3f}    n={len(xv)}",
                transform=ax.transAxes, color=TEXT, fontsize=8.5, ha="right",
                bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3", alpha=0.9))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

# %%
# ── Build daily sleep summary ─────────────────────────────────────────────────

ASLEEP_STAGES = {
    "HKCategoryValueSleepAnalysisAsleep",
    "HKCategoryValueSleepAnalysisAsleepCore",
    "HKCategoryValueSleepAnalysisAsleepDeep",
    "HKCategoryValueSleepAnalysisAsleepREM",
    "HKCategoryValueSleepAnalysisAsleepUnspecified",
}

sleep_raw = pd.read_csv(f"{ANALYSIS_DIR}/SleepAnalysis.csv", parse_dates=["startDate", "endDate"])
sleep_raw["startDate"] = pd.to_datetime(sleep_raw["startDate"], utc=True).dt.tz_convert(LOCAL_TZ)
sleep_raw["endDate"]   = pd.to_datetime(sleep_raw["endDate"],   utc=True).dt.tz_convert(LOCAL_TZ)

asleep = sleep_raw[sleep_raw["value"].isin(ASLEEP_STAGES)].copy()
asleep["dur_h"]     = (asleep["endDate"] - asleep["startDate"]).dt.total_seconds() / 3600
asleep["start_date"]= asleep["startDate"].dt.date
asleep["start_h"]   = asleep["startDate"].dt.hour + asleep["startDate"].dt.minute / 60

# Aggregate per day
daily_sleep = asleep.groupby("start_date").agg(
    total_sleep_h = ("dur_h", "sum"),
    n_episodes    = ("dur_h", "count"),
).reset_index()

# Add main-block stats (longest episode each day → bedtime proxy)
main_ep = asleep.loc[asleep.groupby("start_date")["dur_h"].idxmax(),
                     ["start_date", "start_h", "dur_h"]].copy()
main_ep.columns = ["start_date", "bedtime_h", "main_dur_h"]
daily_sleep = daily_sleep.merge(main_ep, on="start_date", how="left")
daily_sleep["start_date"] = pd.to_datetime(daily_sleep["start_date"])

# %%
# ── Load HRV — morning window ─────────────────────────────────────────────────
# Morning HRV (05:00–10:00) is the cleanest recovery signal.
# The Apple Watch measures HRV during sleep; readings cluster in early morning.

hrv = load("HeartRateVariabilitySDNN")
hrv_morning = hrv[(hrv["startDate"].dt.hour >= 5) & (hrv["startDate"].dt.hour < 10)].copy()
hrv_morning["date"] = pd.to_datetime(hrv_morning["startDate"].dt.date)
hrv_morn_daily = hrv_morning.groupby("date")["value"].mean().reset_index()
hrv_morn_daily.columns = ["date", "hrv_morning"]

hrv["date"] = pd.to_datetime(hrv["startDate"].dt.date)
hrv_all_daily = hrv.groupby("date")["value"].mean().reset_index()
hrv_all_daily.columns = ["date", "hrv_all"]

print(f"Morning HRV readings: {len(hrv_morning)} across {hrv_morn_daily['date'].nunique()} days")
print(f"Morning HRV mean: {hrv_morning['value'].mean():.1f} ms  "
      f"(std {hrv_morning['value'].std():.1f} ms)")

# %%
# ── Join: sleep on day N → HRV on day N+1 ────────────────────────────────────
daily_sleep["next_date"] = daily_sleep["start_date"] + pd.Timedelta(days=1)

merged = daily_sleep.merge(
    hrv_morn_daily.rename(columns={"date": "next_date", "hrv_morning": "hrv_next"}),
    on="next_date", how="inner"
)

print(f"\nDays matched (sleep day N → HRV day N+1): {len(merged)}")

# %%
# ── Correlations ─────────────────────────────────────────────────────────────

predictors = [
    ("total_sleep_h", "Total sleep (h)"),
    ("main_dur_h",    "Main block duration (h)"),
    ("bedtime_h",     "Bedtime hour (main block start)"),
    ("n_episodes",    "Number of sleep episodes"),
]

print("\nCorrelations with next-morning HRV:")
print(f"{'Predictor':<40} {'r':>7}  {'p':>7}  {'n':>4}  sig?")
print("-" * 65)
for col, label in predictors:
    sub = merged[[col, "hrv_next"]].dropna()
    if len(sub) >= 5:
        r, p = scipy_stats.pearsonr(sub[col], sub["hrv_next"])
        sig = "* p<0.05" if p < 0.05 else ""
        print(f"  {label:<38} {r:>+7.3f}  {p:>7.3f}  {len(sub):>4}  {sig}")

# %%
# ── Plot ──────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.patch.set_facecolor(DARK)

# Top-left: total sleep → next HRV
ax = axes[0, 0]
style(ax, "Total Sleep (h) → Next-Morning HRV")
sub = merged[["total_sleep_h", "hrv_next"]].dropna()
scatter_reg(ax, sub["total_sleep_h"].values, sub["hrv_next"].values,
            C_SLEEP, "Total sleep that day (hours)", "Next morning HRV SDNN (ms)")

# Top-right: main block → next HRV
ax = axes[0, 1]
style(ax, "Main Sleep Block Duration → Next-Morning HRV")
sub = merged[["main_dur_h", "hrv_next"]].dropna()
scatter_reg(ax, sub["main_dur_h"].values, sub["hrv_next"].values,
            C_HRV, "Main sleep block duration (hours)", "Next morning HRV SDNN (ms)")

# Bottom-left: bedtime → next HRV
ax = axes[1, 0]
style(ax, "Bedtime Hour → Next-Morning HRV")
sub = merged[["bedtime_h", "hrv_next"]].dropna()
scatter_reg(ax, sub["bedtime_h"].values, sub["hrv_next"].values,
            C_ALERT, "Main sleep start hour (0 = midnight)", "Next morning HRV SDNN (ms)")
ax.axvline(0, color=DIM, lw=0.7, ls=":", alpha=0.7)
ax.text(0.1, ax.get_ylim()[0] + 0.5, "midnight", color=DIM, fontsize=7)

# Bottom-right: time series — total sleep + HRV rolling averages
ax = axes[1, 1]
style(ax, "Daily Total Sleep & Morning HRV — rolling 7-day averages")
ax2 = ax.twinx()

ax.fill_between(daily_sleep["start_date"], daily_sleep["total_sleep_h"],
                alpha=0.25, color=C_SLEEP)
ax.plot(daily_sleep["start_date"],
        daily_sleep["total_sleep_h"].rolling(7).mean(),
        color=C_SLEEP, lw=2, label="Sleep 7d avg (h)")

ax2.plot(hrv_morn_daily["date"], hrv_morn_daily["hrv_morning"],
         color=C_HRV, lw=1, alpha=0.45)
ax2.plot(hrv_morn_daily["date"],
         hrv_morn_daily["hrv_morning"].rolling(7).mean(),
         color=C_HRV, lw=2.2, ls="--", label="HRV 7d avg (ms)")

ax.set_ylabel("Sleep (h)", color=C_SLEEP)
ax2.set_ylabel("Morning HRV (ms)", color=C_HRV)
ax2.tick_params(colors=C_HRV, labelsize=8)
for sp in ["top"]: ax2.spines[sp].set_visible(False)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(C_HRV)

ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7.5)
l1, lb1 = ax.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax.legend(l1+l2, lb1+lb2, facecolor=PANEL, labelcolor=TEXT, fontsize=8,
          loc="upper left", framealpha=0.9, edgecolor=GRID)

fig.suptitle("Sleep → Next-Day HRV Recovery Correlation  (90 days)",
             color=TEXT, fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.97])

out = os.path.join(ANALYSIS_DIR, "sleep_hrv_correlation.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=DARK)
print(f"\nSaved: {out}")
plt.close()

# %%
# ── Interpretation note ───────────────────────────────────────────────────────

print("\n── INTERPRETATION ────────────────────────────────────────────────────────")
print("""
For a polyphasic sleeper, these correlations are typically weak because:

1. HRV is inherently noisy — especially Apple Watch SDNN which measures
   across many readings at different activity levels.

2. If an underlying health cycle dominates (illness, recovery), it will
   swamp the night-to-night sleep variation.  HRV will track health
   state more than it tracks last night's sleep.

3. Polyphasic sleep distributes recovery across multiple episodes;
   'total sleep' captures this better than 'main block duration'.

Rule of thumb: trust 'total sleep' as your recovery lever, not bedtime
or main-block structure.  A missed nap matters more than a late bedtime.
""")
