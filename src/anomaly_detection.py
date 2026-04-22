"""
============================================================
BEVI Machine Anomaly Detection Pipeline
============================================================
Case Study: Unsupervised anomaly detection across a fleet of
75 beverage machines using sensor + usage data.

Pipeline Overview
-----------------
1. Data Loading & Type Casting
2. Sensor Pivot (wide format, daily aggregates)
3. Data Preparation (merge, filter weekends/holidays/Mondays)
4. CO2 Tank Switch Handling (segment-aware filtering)
5. Feature Engineering (day-scaled + weekday residuals)
6. Ensemble Anomaly Detection (IForest + KNN + LOF)
7. Strict Sensor Filter (removes usage-only false positives)
8. Trend Detection (Theil-Sen robust regression)
9. Business Risk Assignment (spike + trend rules)
10. Anomaly Driver Analysis (feature-level root cause)
============================================================
"""

# ── Standard Library ──────────────────────────────────────
import numpy as np
import pandas as pd
from pathlib import Path
import holidays

# ── Scikit / SciPy ────────────────────────────────────────
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import median_abs_deviation, theilslopes

# ── PyOD Outlier Detection ────────────────────────────────
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.utils.utility import standardizer
from pyod.models.combination import maximization

DATA_DIR = Path(__file__).parent.parent / "data"

# ════════════════════════════════════════════════════════════
# STEP 1 — Data Loading & Type Casting
# ════════════════════════════════════════════════════════════

sensor_dtype = {
    "PRIMARY_KEY":     "str",
    "UNIT_ID":         "str",
    "COMPONENT_TYPE":  "str",
    "METRIC_TYPE":     "str",
    "SEQUENCE_NUMBER": "int",
    "METRIC_VALUE":    "int",
}

usage_dtype = {
    "UNIT_ID":              "str",
    "WATER_TYPE":           "str",
    "WATER_ML":             "float",
    "CO2_TYPE":             "str",
    "CO2_PERCENT_REMAINING":"float",
}

sensor_data = pd.read_csv(
    DATA_DIR / "ds_2026_case_study_sensor_t.csv",
    dtype=sensor_dtype,
    parse_dates=["DATE_TIME"],
)
sensor_data.columns = sensor_data.columns.str.lower()

usage_data = pd.read_csv(
    DATA_DIR / "ds_2026_case_study_usage_t.csv",
    dtype=usage_dtype,
    parse_dates=["DATE"],
)
usage_data.columns = usage_data.columns.str.lower()


# ════════════════════════════════════════════════════════════
# STEP 2 — Sensor Pivot (daily aggregates, wide format)
# ════════════════════════════════════════════════════════════

daily_sensor = (
    sensor_data
    .groupby(["unit_id", sensor_data["date_time"].dt.date, "component_type"])["metric_value"]
    .agg(["mean", "max", "std"])
    .reset_index()
    .rename(columns={"date_time": "date"})
)

sensor_pivot = daily_sensor.pivot_table(
    index=["unit_id", "date"],
    columns="component_type",
    values=["mean", "max", "std"],
).reset_index()

sensor_pivot.columns.name = None
sensor_pivot.columns = [
    f"{col[0]}_{col[1]}" if col[1] != "" else col[0]
    for col in sensor_pivot.columns
]
sensor_pivot["date"] = pd.to_datetime(sensor_pivot["date"])


# ════════════════════════════════════════════════════════════
# STEP 3 — Data Preparation
# Merge sensor + usage; exclude weekends, holidays, Mondays
# ════════════════════════════════════════════════════════════

data = pd.merge(sensor_pivot, usage_data, on=["unit_id", "date"])
data["date"] = pd.to_datetime(data["date"])
data["day"]  = data["date"].dt.dayofweek                          # 0=Mon … 6=Sun

us_holidays = holidays.US(years=[2025, 2026])
data["is_holiday"] = data["date"].dt.date.isin(us_holidays).astype(int)

# Keep only Tue–Fri non-holidays (day != 0 removes Monday)
data = data[
    (data["day"] < 5) &
    (data["is_holiday"] == 0) &
    (data["day"] != 0)
].copy()

data = data.sort_values(["unit_id", "date"]).reset_index(drop=True)


# ════════════════════════════════════════════════════════════
# STEP 4 — CO2 Tank Switch Handling
# Segment by CO2 type; drop short segments (<14 days)
# Merge 5 lb & 10 lb tanks (similar sensor profiles)
# ════════════════════════════════════════════════════════════

data["segment"] = data.groupby("unit_id")["co2_type"].transform(
    lambda x: (x != x.shift()).cumsum()
)

segment_lengths = (
    data.groupby(["unit_id", "segment"])["date"]
    .count()
    .reset_index(name="n_days")
)
segment_lengths["keep"] = segment_lengths["n_days"] >= 14

data = data.merge(
    segment_lengths[["unit_id", "segment", "keep", "n_days"]],
    on=["unit_id", "segment"],
)
data = data[data["keep"]].copy()

data["co2_group"] = data["co2_type"].replace({"5 lb": "10 lb"})


# ════════════════════════════════════════════════════════════
# STEP 5 — Feature Engineering
# For each sensor: day-of-week scaling + weekday residuals
# ════════════════════════════════════════════════════════════
print(data.columns.tolist())


sensor_cols = {
    "mean_chiller":     "chiller",
    "mean_buffer tank": "buffer",
    "water_ml_dispensed":         "usage",
}

for raw_col, name in sensor_cols.items():

    # IQR-normalised deviation from each machine's typical day
    data[f"{name}_day_scaled"] = data.groupby(
        ["unit_id", "segment", "day"])[raw_col].transform(
        lambda x: (x - x.median()) / max(x.quantile(0.75) - x.quantile(0.25), 1e-6)
    )

    # Expanding median residual (how unusual vs. recent history)
    data[f"{name}_weekday_residual"] = data.groupby(
        ["unit_id", "segment", "day"])[raw_col].transform(
        lambda x: x - x.expanding().median()
    )

    # Normalise residuals by segment-level IQR
    data[f"{name}_weekday_residual"] = data.groupby(
        ["unit_id", "segment"])[f"{name}_weekday_residual"].transform(
        lambda x: x / max(x.quantile(0.75) - x.quantile(0.25), 1e-6)
    )

feature_cols = [
    "chiller_day_scaled",
    "buffer_day_scaled",
    "usage_day_scaled",
    "chiller_weekday_residual",
    "buffer_weekday_residual",
    "usage_weekday_residual",
]


# ════════════════════════════════════════════════════════════
# STEP 6 — Ensemble Anomaly Detection
# Models: IForest (200 trees) + KNN (median) + LOF
# Combination: maximization over standardised scores
# Threshold: MAD-based, tuned per CO2 group
# ════════════════════════════════════════════════════════════

# Alpha controls sensitivity; higher = fewer flagged machines
ALPHA_PER_GROUP = {
    "10 lb": 10.0,
    "20 lb": 12.0,
}

results = []

for co2, group in data.groupby("co2_group"):
    group = group.copy()
    X = group[feature_cols].fillna(0).values

    model_if  = IForest(n_estimators=200, random_state=42)
    model_knn = KNN(n_neighbors=5, method="median")
    model_lof = LOF(n_neighbors=5)

    model_if.fit(X)
    model_knn.fit(X)
    model_lof.fit(X)

    # Stack raw scores → standardise → maximise across models
    raw_scores = np.column_stack([
        model_if.decision_scores_,
        model_knn.decision_scores_,
        model_lof.decision_scores_,
    ])
    combined = maximization(standardizer(raw_scores))

    # Scale to [0, 1] so MAD threshold is consistent across groups
    scores_scaled = MinMaxScaler().fit_transform(
        combined.reshape(-1, 1)
    ).flatten()

    med = np.median(scores_scaled)
    mad = median_abs_deviation(scores_scaled)
    threshold = med + ALPHA_PER_GROUP[co2] * mad

    group["anomaly"]       = (scores_scaled > threshold).astype(int)
    group["anomaly_score"] = scores_scaled
    results.append(group)

df_result = pd.concat(results).sort_values(["unit_id", "date"]).reset_index(drop=True)


# ════════════════════════════════════════════════════════════
# STEP 7 — Strict Sensor Filter
# Removes usage-only flags (offline / low-demand days)
# A day is a *true* anomaly only if a hardware sensor also fires
# ════════════════════════════════════════════════════════════

df_result["anomaly_final"] = (
    (df_result["anomaly"] == 1) &
    (
        (df_result["chiller_day_scaled"].abs()       > 2) |
        (df_result["buffer_day_scaled"].abs()        > 2) |
        (df_result["chiller_weekday_residual"].abs() > 2) |
        (df_result["buffer_weekday_residual"].abs()  > 2)
    )
).astype(int)


# ════════════════════════════════════════════════════════════
# STEP 8 — Trend Detection (Theil-Sen per machine/segment)
# Flags gradual sensor drift missed by point-anomaly detectors
# Criteria: confident slope AND >15% total change over period
# ════════════════════════════════════════════════════════════

trend_results = []

for (machine, segment), group in df_result.groupby(["unit_id", "segment"]):
    group = group.sort_values("date").copy()
    x     = np.arange(len(group))
    co2   = group["co2_type"].iloc[0]

    if len(group) < 5:
        continue

    for sensor, col in [
    ("chiller", "mean_chiller"),       
    ("buffer",  "mean_buffer tank"),
    ("usage",   "water_ml_dispensed"),           
    ]:        
        vals = group[col].ffill().values
        slope, _, low_slope, high_slope = theilslopes(vals, x)

        median_val       = np.median(vals)
        total_pct_change = (slope / median_val * 100) * len(vals) if median_val != 0 else 0

        # "Confident" means CI does not cross zero
        confident = (low_slope > 0) == (high_slope > 0)

        trend_anomaly = confident and (
            (sensor == "usage" and total_pct_change < -15) or
            (sensor != "usage" and abs(total_pct_change) > 15)
        )

        trend_results.append({
            "unit_id":          machine,
            "segment":          segment,
            "co2_type":         co2,
            "sensor":           sensor,
            "slope":            slope,
            "total_pct_change": total_pct_change,
            "direction":        "increasing" if slope > 0 else "decreasing",
            "confident":        confident,
            "trend_anomaly":    trend_anomaly,
        })

df_trends = pd.DataFrame(trend_results)

trend_machines = (
    df_trends[df_trends["trend_anomaly"]]
    .groupby("unit_id")
    .agg(
        n_trending_sensors=("sensor", "count"),
        max_trend_pct=("total_pct_change", lambda x: x.abs().max()),
        trending_sensors=("sensor", lambda x: ", ".join(x.unique())),
    )
    .reset_index()
)


# ════════════════════════════════════════════════════════════
# STEP 9 — Business Risk Assignment
# Base tier from spike count; upgraded by trend signals
# ════════════════════════════════════════════════════════════

anomaly_summary = df_result.groupby(
    ["unit_id", "co2_type", "co2_group"]
).agg(
    total_days  =("date",          "count"),
    anomaly_days=("anomaly_final", "sum"),
    avg_score   =("anomaly_score", "mean"),
    max_score   =("anomaly_score", "max"),
).reset_index()

anomaly_summary["anomaly_rate"] = (
    anomaly_summary["anomaly_days"] / anomaly_summary["total_days"]
)

# Base tiers (spike count thresholds)
anomaly_summary["risk_tier"] = "normal"
anomaly_summary.loc[anomaly_summary["anomaly_days"] >= 3, "risk_tier"] = "monitor"
anomaly_summary.loc[anomaly_summary["anomaly_days"] >= 5, "risk_tier"] = "high"
anomaly_summary.loc[anomaly_summary["anomaly_days"] >= 7, "risk_tier"] = "critical"

# Merge trend metadata
anomaly_summary = anomaly_summary.merge(trend_machines, on="unit_id", how="left").fillna(0)

# Upgrade monitor → high if any trend detected
anomaly_summary.loc[
    (anomaly_summary["n_trending_sensors"] > 0) &
    (anomaly_summary["risk_tier"] == "monitor"),
    "risk_tier"
] = "high"

# Upgrade high → critical if trend is very large (>50% total change)
anomaly_summary.loc[
    (anomaly_summary["max_trend_pct"] > 50) &
    (anomaly_summary["risk_tier"] == "high"),
    "risk_tier"
] = "critical"


def failure_mode(row):
    """Classify the dominant failure pattern for a machine."""
    usage_trend = df_trends[
        (df_trends["unit_id"] == row["unit_id"]) &
        (df_trends["sensor"]  == "usage") &
        (df_trends["trend_anomaly"])
    ]
    sensor_trend = df_trends[
        (df_trends["unit_id"] == row["unit_id"]) &
        (df_trends["sensor"].isin(["chiller", "buffer"])) &
        (df_trends["trend_anomaly"])
    ]
    usage_is_bad  = len(usage_trend)  > 0 and usage_trend.iloc[0]["total_pct_change"] < 0
    sensor_is_bad = len(sensor_trend) > 0
    has_bad_trend = usage_is_bad or sensor_is_bad

    if   row["anomaly_days"] >= 5 and has_bad_trend: return "spike + trend"
    elif row["anomaly_days"] >= 5:                   return "repeated spikes"
    elif has_bad_trend:                              return "gradual drift"
    else:                                            return "isolated spikes"


anomaly_summary["failure_mode"] = anomaly_summary.apply(failure_mode, axis=1)
anomaly_summary["priority"]     = anomaly_summary["risk_tier"].map(
    {"critical": 1, "high": 2, "monitor": 3, "normal": 4}
)


# ════════════════════════════════════════════════════════════
# STEP 10 — Anomaly Driver Analysis
# Per-flagged machine: which feature deviated most on anomaly days?
# ════════════════════════════════════════════════════════════

anomaly_days     = df_result[df_result["anomaly_final"] == 1].copy()
normal_days      = df_result[df_result["anomaly_final"] == 0].copy()
flagged_machines = anomaly_summary[anomaly_summary["risk_tier"] != "normal"]["unit_id"].values

driver_results = []

for machine in flagged_machines:
    m_anomaly = anomaly_days[anomaly_days["unit_id"] == machine]
    m_normal  = normal_days[normal_days["unit_id"]  == machine]

    if len(m_anomaly) == 0:
        continue

    for feat in feature_cols:
        normal_med  = m_normal[feat].median()
        anomaly_med = m_anomaly[feat].median()

        driver_results.append({
            "unit_id":     machine,
            "feature":     feat,
            "normal_med":  normal_med,
            "anomaly_med": anomaly_med,
            "abs_diff":    abs(anomaly_med - normal_med),
        })

df_drivers = pd.DataFrame(driver_results)

top_drivers = (
    df_drivers.sort_values("abs_diff", ascending=False)
    .groupby("unit_id")
    .first()
    .reset_index()
)

risk_dedup  = anomaly_summary.drop_duplicates(subset="unit_id")[
    ["unit_id", "co2_type", "risk_tier", "failure_mode", "priority"]
]
top_drivers = top_drivers.merge(risk_dedup, on="unit_id")

FEATURE_LABELS = {
    "chiller_day_scaled":       "Chiller temp (vs typical day)",
    "buffer_day_scaled":        "Buffer pressure (vs typical day)",
    "usage_day_scaled":         "Water dispensed (vs typical day)",
    "chiller_weekday_residual": "Chiller temp (vs recent trend)",
    "buffer_weekday_residual":  "Buffer pressure (vs recent trend)",
    "usage_weekday_residual":   "Water dispensed (vs recent trend)",
}

COMPONENT_MAP = {
    "Chiller temp (vs typical day)":     "Chiller",
    "Chiller temp (vs recent trend)":    "Chiller",
    "Buffer pressure (vs typical day)":  "Buffer Tank",
    "Buffer pressure (vs recent trend)": "Buffer Tank",
    "Water dispensed (vs typical day)":  "Usage",
    "Water dispensed (vs recent trend)": "Usage",
}

top_drivers["driver"]    = top_drivers["feature"].map(FEATURE_LABELS)
top_drivers["direction"] = top_drivers["anomaly_med"].apply(lambda x: "high" if x > 0 else "low")
top_drivers["component"] = top_drivers["driver"].map(COMPONENT_MAP)

trend_driver_summary = (
    df_trends[df_trends["trend_anomaly"]]
    .groupby("unit_id")
    .apply(lambda x: ", ".join(x["sensor"] + " " + x["direction"]))
    .reset_index(name="trend_drivers")
)
top_drivers = top_drivers.merge(trend_driver_summary, on="unit_id", how="left")
top_drivers["trend_drivers"] = top_drivers["trend_drivers"].fillna("none")


# ════════════════════════════════════════════════════════════
# RESULTS — Console Summary
# ════════════════════════════════════════════════════════════

print("\n── Anomaly rate per CO2 group ──")
print(df_result.groupby("co2_group")["anomaly_final"].mean().round(4))

print("\n── Day of week balance ──")
day_names = {1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri"}
for co2, group in df_result.groupby("co2_group"):
    rates = group.groupby("day")["anomaly_final"].mean()
    rates.index = rates.index.map(day_names)
    print(f"\n{co2}:")
    print(rates.sort_values(ascending=False).round(4))

print("\n── Risk distribution ──")
print(anomaly_summary["risk_tier"].value_counts())

print("\n── Flagged machines ──")
print(
    anomaly_summary[anomaly_summary["risk_tier"] != "normal"]
    .sort_values(["priority", "anomaly_days"], ascending=[True, False])
    [["unit_id", "co2_type", "anomaly_days", "trending_sensors",
      "max_trend_pct", "risk_tier", "failure_mode"]]
    .to_string(index=False)
)

print("\n── Anomaly driver per machine ──")
print(
    top_drivers[top_drivers["risk_tier"] != "normal"]
    .sort_values("priority")
    [["unit_id", "co2_type", "risk_tier", "failure_mode",
      "driver", "direction", "trend_drivers"]]
    .to_string(index=False)
)

print("\n── Component breakdown ──")
print(
    top_drivers[top_drivers["risk_tier"] != "normal"]
    .groupby("component")["unit_id"].count()
    .sort_values(ascending=False)
)

print(f"\n── Fleet summary ──")
print(f"Total machines:         {anomaly_summary['unit_id'].nunique()}")
print(f"Critical:               {(anomaly_summary['risk_tier'] == 'critical').sum()}")
print(f"High:                   {(anomaly_summary['risk_tier'] == 'high').sum()}")
print(f"Monitor:                {(anomaly_summary['risk_tier'] == 'monitor').sum()}")
print(f"Normal:                 {(anomaly_summary['risk_tier'] == 'normal').sum()}")
print(f"Total anomaly days:     {df_result['anomaly_final'].sum()}")
print(f"Usage-only removed:     {df_result['anomaly'].sum() - df_result['anomaly_final'].sum()}")

# ── Export for dashboard ──────────────────────────────────
anomaly_summary.to_csv(DATA_DIR / "anomaly_summary.csv", index=False)
df_result.to_csv(DATA_DIR / "df_result.csv", index=False)