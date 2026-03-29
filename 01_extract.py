# %% [markdown]
# # Step 1: Extract from Apple Health export.xml
#
# Streams the (very large) XML export and writes each metric type to its own CSV.
# Uses iterparse so the whole file is never loaded into memory.
#
# **Edit the CONFIG block below, then run once. Takes ~2-3 minutes.**

# %%
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import csv, os

# ── CONFIG ────────────────────────────────────────────────────────────────────

# Path to the export folder Apple Health creates
EXPORT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_XML  = os.path.join(EXPORT_DIR, "export.xml")

# Where to write CSV files
OUT_DIR = os.path.join(EXPORT_DIR, "analysis")

# How many days back to extract (90 = last three months)
DAYS_BACK = 90

# ── END CONFIG ────────────────────────────────────────────────────────────────

CUTOFF = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)
os.makedirs(OUT_DIR, exist_ok=True)

print(f"Extracting records since {CUTOFF.date()} ({DAYS_BACK} days)")

# %%
# Record types to extract. Add or remove as needed.
# Full list of type identifiers: https://developer.apple.com/documentation/healthkit
TYPES_WANTED = {
    "HKCategoryTypeIdentifierSleepAnalysis",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
    "HKQuantityTypeIdentifierRestingHeartRate",
    "HKQuantityTypeIdentifierHeartRate",
    "HKQuantityTypeIdentifierStepCount",
    "HKQuantityTypeIdentifierActiveEnergyBurned",
    "HKQuantityTypeIdentifierRespiratoryRate",
    "HKQuantityTypeIdentifierOxygenSaturation",
    "HKQuantityTypeIdentifierWalkingHeartRateAverage",
    "HKQuantityTypeIdentifierVO2Max",           # included for cardio trend (all time)
    "HKQuantityTypeIdentifierBodyMass",
    "HKQuantityTypeIdentifierBodyFatPercentage",
    "HKQuantityTypeIdentifierLeanBodyMass",
}

def parse_date(s):
    """Parse Apple Health date string '2024-01-15 08:30:00 -0500' → UTC datetime."""
    if not s:
        return None
    try:
        dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        offset_str = s[20:] if len(s) > 20 else "+0000"
        sign = 1 if offset_str[0] == "+" else -1
        h, m = int(offset_str[1:3]), int(offset_str[3:5])
        return dt.replace(tzinfo=timezone(timedelta(hours=sign*h, minutes=sign*m))).astimezone(timezone.utc)
    except Exception:
        return None

# %%
# Open one CSV per record type
files, writers = {}, {}
for t in TYPES_WANTED:
    short = t.replace("HKQuantityTypeIdentifier", "").replace("HKCategoryTypeIdentifier", "")
    path  = os.path.join(OUT_DIR, f"{short}.csv")
    f     = open(path, "w", newline="")
    files[t]   = f
    writers[t] = csv.writer(f)
    writers[t].writerow(["startDate", "endDate", "value", "unit", "sourceName"])

# VO2 Max: keep ALL history (not just DAYS_BACK) for the trend chart
vo2_all_path = os.path.join(OUT_DIR, "VO2Max_alltime.csv")
vo2_all_file = open(vo2_all_path, "w", newline="")
vo2_all_writer = csv.writer(vo2_all_file)
vo2_all_writer.writerow(["startDate", "endDate", "value", "unit", "sourceName"])

# Workouts CSV
wf = open(os.path.join(OUT_DIR, "Workouts.csv"), "w", newline="")
workout_writer = csv.writer(wf)
workout_writer.writerow(["startDate", "endDate", "activityType",
                          "duration_min", "distance_km", "calories", "sourceName"])

# %%
print("Streaming export.xml — this takes a few minutes for large exports…")
count = workout_count = 0

for event, elem in ET.iterparse(EXPORT_XML, events=("end",)):

    if elem.tag == "Record":
        rtype = elem.get("type")

        # VO2 Max: write full history regardless of cutoff
        if rtype == "HKQuantityTypeIdentifierVO2Max":
            vo2_all_writer.writerow([
                elem.get("startDate"), elem.get("endDate"),
                elem.get("value"), elem.get("unit", ""), elem.get("sourceName", ""),
            ])

        if rtype in TYPES_WANTED:
            start = parse_date(elem.get("startDate"))
            if start and start >= CUTOFF:
                writers[rtype].writerow([
                    elem.get("startDate"), elem.get("endDate"),
                    elem.get("value"), elem.get("unit", ""), elem.get("sourceName", ""),
                ])
                count += 1
        elem.clear()

    elif elem.tag == "Workout":
        start = parse_date(elem.get("startDate"))
        if start and start >= CUTOFF:
            dur  = elem.get("duration")
            dist = elem.get("totalDistance")
            cal  = elem.get("totalEnergyBurned")
            dist_unit = elem.get("totalDistanceUnit", "")
            dist_km = round(float(dist) * 1.60934, 3) if dist and dist_unit == "mi" \
                      else (round(float(dist), 3) if dist else "")
            workout_writer.writerow([
                elem.get("startDate"), elem.get("endDate"),
                elem.get("workoutActivityType", "").replace("HKWorkoutActivityType", ""),
                round(float(dur), 2) if dur else "", dist_km,
                round(float(cal), 1) if cal else "", elem.get("sourceName", ""),
            ])
            workout_count += 1
        elem.clear()

for f in files.values():
    f.close()
vo2_all_file.close()
wf.close()

# %%
print(f"\nExtracted {count:,} records and {workout_count} workouts.")
print("\nOutput files:")
for fn in sorted(f for f in os.listdir(OUT_DIR) if f.endswith(".csv")):
    path  = os.path.join(OUT_DIR, fn)
    lines = sum(1 for _ in open(path)) - 1
    print(f"  {fn}: {lines:,} rows")
