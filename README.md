# Apple Health Export Analysis

A set of Python scripts for exploring your Apple Health data — focused on
circadian rhythms, sleep architecture, cardiovascular fitness, and recovery.

Originally built for a polyphasic sleeper working from home who wanted to
understand when their body naturally wants to rest versus work, and whether
sleep patterns predict next-day recovery.

---

## What you get

| Script | Output | Answers |
|---|---|---|
| `01_extract.py` | CSVs in `analysis/` | Pulls relevant data from the huge XML file |
| `02_rhythms.py` | `analysis/chronobiology.png` | When should I work? When should I rest? |
| `03_cardio.py`  | `analysis/cardio_detail.png` | How is my cardiovascular fitness trending? |
| `04_sleep_hrv.py` | `analysis/sleep_hrv_correlation.png` | Does how much I sleep predict recovery? |

---

## Prerequisites

### 1. Python 3.9+

Check with `python3 --version`. If you need it: https://python.org

### 2. Python packages

```bash
pip3 install pandas numpy matplotlib scipy
```

If you get a "managed environment" error on macOS (Python 3.11+):
```bash
pip3 install pandas numpy matplotlib scipy --break-system-packages
```

Or use a virtual environment (recommended for cleanliness):
```bash
python3 -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install pandas numpy matplotlib scipy
```

### 3. Your Apple Health export

On your iPhone:
1. Open the **Health** app
2. Tap your profile photo (top right)
3. Scroll down → **Export All Health Data**
4. Tap **Export** — this takes a few minutes
5. Share the resulting `.zip` to your Mac (AirDrop, iCloud, etc.)
6. Unzip it — you'll get a folder containing `export.xml`, `export_cda.xml`,
   `electrocardiograms/`, and `workout-routes/`
7. Put these scripts **in that same folder**

The `export.xml` file is typically 500 MB – 2 GB depending on how long
you've had an Apple Watch. The scripts use streaming XML parsing so it
never needs to fully load into memory.

---

## Setup

```bash
cd /path/to/your/apple_health_export
# (scripts should be in this same folder)
```

Edit the **CONFIG** section near the top of each script if needed:

| Setting | Where | Default |
|---|---|---|
| `DAYS_BACK` | `01_extract.py` | `90` (last 3 months) |
| `LOCAL_TZ` | `02_rhythms.py`, `03_cardio.py`, `04_sleep_hrv.py` | `"America/New_York"` |

**Change `LOCAL_TZ` to your timezone** — e.g. `"America/Chicago"`,
`"America/Los_Angeles"`, `"Europe/London"`. A full list:
`python3 -c "import zoneinfo; print(sorted(zoneinfo.available_timezones()))"`.

---

## Running the scripts

Run them in order. Step 1 only needs to run once (or when you get a new export).

```bash
python3 01_extract.py    # ~2-3 minutes — streams the XML
python3 02_rhythms.py    # ~30 seconds
python3 03_cardio.py     # ~10 seconds
python3 04_sleep_hrv.py  # ~10 seconds
```

Charts are saved to `analysis/`. Open them with any image viewer.

---

## Using in Jupyter

The scripts are structured with `# %%` cell markers, which Jupyter-compatible
tools understand natively.

**VS Code** (recommended): Install the Jupyter extension, open any `.py` file,
and click "Run Cell" above each `# %%` block. No `.ipynb` file needed.

**Classic Jupyter / JupyterLab**: Convert first with
[jupytext](https://jupytext.readthedocs.io/):
```bash
pip install jupytext
jupytext --to notebook 02_rhythms.py   # creates 02_rhythms.ipynb
jupyter lab
```

**Inline plots**: Change `matplotlib.use("Agg")` to `matplotlib.use("inline")`
(or just delete that line) at the top of each script when running in a notebook.

---

## What each script does

### `01_extract.py` — Data extraction

The `export.xml` file is 10+ million lines of XML. This script streams through
it once with `ET.iterparse`, keeping only the record types you care about, and
writes a small CSV per metric type. You end up with files like:
- `HeartRate.csv` — every individual HR reading
- `SleepAnalysis.csv` — sleep stage records
- `HeartRateVariabilitySDNN.csv` — HRV readings (measured during sleep by Apple Watch)
- `RestingHeartRate.csv` — daily resting HR calculated by the watch
- `StepCount.csv`, `ActiveEnergyBurned.csv` — activity
- `VO2Max_alltime.csv` — full fitness history (not limited to 90 days)

**To add more record types**, find the `TYPES_WANTED` set and add the
HealthKit type identifier. The full list is in the Apple documentation or
visible in the XML itself (`grep 'type="HK' export.xml | sort -u`).

### `02_rhythms.py` — Circadian & ultradian rhythm analysis

Builds a picture of your 24-hour body clock from the bottom up:

**Sleep probability curve**: For each 30-minute slot of the day, what fraction
of days were you asleep at that time? This reveals your actual sleep pattern
rather than your intended one. Works correctly for polyphasic sleepers — it
uses per-date deduplication so a day with two naps doesn't double-count.

**Sleep episode clustering**: Apple Health records sleep in many short
intervals (one per sleep stage transition). The script merges intervals within
30 minutes of each other into "episodes", then separates "main sleep" (≥3h)
from naps (<3h). You can adjust the 3h threshold.

**Alertness index**: A composite of step count, active energy, and
probability of being awake, normalized to 0–1. Not a physiological measurement
— it reflects when your body is physically and behaviourally most active.

**HRV and heart rate by hour**: Reveals your autonomic nervous system's
daily rhythm. Higher HRV = more parasympathetic (rest/recovery) dominance.

### `03_cardio.py` — Cardiovascular fitness trend

**VO2 Max history**: Apple Watch estimates VO2 Max during outdoor walks and
runs (it needs GPS + heart rate). The estimate is not laboratory-accurate but
is consistent enough to track trends across months and years. A rising trend
is meaningful; a sudden drop often precedes illness.

The script plots the full archive (not just 90 days) so you can see multi-year
patterns. The reference bands are from the American Heart Association for
males 50–59. **Edit these for your own age and sex** — they're in the
"Reference ranges" block in the script.

**Step pattern by hour**: Useful for cross-checking that activity spikes
match what you expect (e.g. dog walk at 04:00 shows up as a real peak).

### `04_sleep_hrv.py` — Sleep → recovery correlation

Tests whether sleep predicts next-morning HRV using Pearson correlation.
"Next morning HRV" uses readings from 05:00–10:00 on the day *after* sleep,
which is the cleanest recovery signal the Apple Watch captures.

Predictors tested:
- Total sleep accumulated across all episodes
- Duration of the single longest sleep block
- Hour when the main sleep block started
- Number of separate sleep episodes

An asterisk (`*`) next to a result means p < 0.05 (statistically significant
at the conventional threshold). Absence of significance does not mean the
relationship doesn't exist — it may mean 90 days isn't enough data, or that
other factors (health, stress) are driving more variance than sleep structure.

---

## Understanding the output charts

### `chronobiology.png`

- **Row 1** — Sleep probability curve. The shaded region shows when you're
  asleep on more than 35% of days. Peaks = your core sleep zones.
  Valleys = reliable work windows.

- **Row 2 left** — Each dot is one sleep episode. Purple = main sleep block,
  orange triangles = naps. The 3h dashed line is the classifier boundary.

- **Row 2 right** — Nap histogram. Shows which hours of day you most
  frequently start naps.

- **Rows 3–4** — Average heart rate, HRV, and step count by hour of day.
  These are means across the whole 90-day window, not a single day.

- **Row 4 right** — Alertness index. The highlighted hours are the top 4
  by score — candidate focus/work windows.

- **Row 5** — Daily HRV and resting HR trend over the full 90 days.
  The dashed line is the 7-day rolling average.

### `cardio_detail.png`

- **Top** — Full VO2 Max history. The dashed trend line is a 60-day
  rolling average. Reference bands show AHA fitness categories.

- **Middle** — Step count by hour. Red bars = early morning (potential
  dog/pet walk pattern); blue = daytime activity peaks.

- **Bottom** — Same HRV + RHR trend as in `chronobiology.png`.

### `sleep_hrv_correlation.png`

- **Three scatter plots** — Each point is one day. The dashed line is the
  linear regression fit. The annotation shows the Pearson r, p-value, and n.

- **Time series** — Rolling 7-day averages of total sleep and morning HRV.
  Visual inspection of whether they move together.

---

## Limitations and caveats

**Apple Watch HRV is SDNN**, not RMSSD (which most third-party sleep trackers
report). SDNN values are typically lower than RMSSD. Don't compare these
numbers directly to apps like Oura or Whoop.

**Sleep staging is approximate.** Apple Watch uses heart rate and
accelerometer, not EEG. Stage transitions may be off by several minutes,
and "Unspecified" sleep is common in older watch models or certain positions.

**VO2 Max requires outdoor GPS workouts.** If you primarily walk indoors or
don't take your phone/watch on walks, the watch won't update its estimate.
The estimate also degrades at very slow walking speeds.

**90 days is a short window** for detecting statistically significant
correlations in noisy physiological data. The scripts work with whatever
`DAYS_BACK` you set — increasing to 180 or 365 days will improve statistical
power at the cost of slower extraction.

**Timezone handling**: All dates are converted to `LOCAL_TZ` for analysis.
If your timezone changed during the data window (travel, DST), times near
those transitions may shift slightly.

---

## File layout after running

```
apple_health_export/
├── export.xml              # original Apple Health export (read-only)
├── export_cda.xml
├── electrocardiograms/
├── workout-routes/
├── 01_extract.py
├── 02_rhythms.py
├── 03_cardio.py
├── 04_sleep_hrv.py
└── analysis/
    ├── ActiveEnergyBurned.csv
    ├── BodyFatPercentage.csv
    ├── BodyMass.csv
    ├── HeartRate.csv
    ├── HeartRateVariabilitySDNN.csv
    ├── LeanBodyMass.csv
    ├── OxygenSaturation.csv
    ├── RespiratoryRate.csv
    ├── RestingHeartRate.csv
    ├── SleepAnalysis.csv
    ├── StepCount.csv
    ├── VO2Max.csv
    ├── VO2Max_alltime.csv
    ├── WalkingHeartRateAverage.csv
    ├── Workouts.csv
    ├── chronobiology.png       ← main rhythm chart
    ├── cardio_detail.png       ← VO2 Max + cardio trend
    └── sleep_hrv_correlation.png
```

---

## Extending the analysis

Some directions this naturally leads to:

- **Body composition trend** — `BodyMass.csv`, `BodyFatPercentage.csv`, and
  `LeanBodyMass.csv` are already extracted. A simple time-series plot shows
  weight and composition trends. The VO2 Max correlation with weight is
  particularly interesting.

- **Longer window** — Change `DAYS_BACK = 365` in `01_extract.py` and
  re-run. The rhythm charts will show seasonal variation; the correlation
  charts gain statistical power.

- **Sleep stage breakdown** — `SleepAnalysis.csv` has columns for Core,
  Deep, and REM sleep. Deep sleep in particular is correlated with physical
  recovery; REM with cognitive function.

- **Seasonal VO2 Max** — If you have years of data, plot VO2 Max by month
  to see whether your fitness has a seasonal cycle.

- **ECG analysis** — The `electrocardiograms/` folder contains individual
  CSV files (one per recording). Each has 500 Hz voltage samples and a
  classification label. Requires signal processing to do anything useful with.
