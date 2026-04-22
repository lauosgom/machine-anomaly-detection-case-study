# 🔧 BEVI Machine Anomaly Detection

Unsupervised anomaly detection pipeline for a fleet of 75 beverage machines, using sensor and usage telemetry to surface hardware issues before they escalate.

Built as a portfolio case study — end-to-end from raw CSVs to a live Streamlit monitoring dashboard.

---

## 📸 Dashboard Preview

> _Fleet overview, machine registry by risk tier, and per-machine sensor time-series with anomaly overlays._

![Dashboard Preview](assets/dashboard_preview.png)

---

## 🧩 Problem

Beverage machines generate continuous sensor readings (chiller temperature, buffer tank pressure) and daily usage logs (water dispensed, CO2 levels). The goal was to:

1. Detect **point anomalies** — sudden spikes in sensor or usage behavior
2. Detect **gradual drift** — slow degradation that spike detectors miss
3. Assign **actionable risk tiers** so field teams know where to act first

No labeled failure data was available, making this a purely **unsupervised** problem.

---

## 🏗️ Project Structure

```
bevi-anomaly-detection/
│
├── data/                          # Raw input files (not committed — see below)
│   ├── ds_2026_case_study_sensor_t.csv
│   └── ds_2026_case_study_usage_t.csv
│
├── notebooks/
│   └── bevi_study_case.ipynb      # Original exploratory notebook
│
├── src/
│   └── bevi_anomaly_detection.py  # Production-ready analysis pipeline
│
├── dashboard/
│   └── dashboard.py               # Streamlit monitoring dashboard
│
├── assets/
│   └── dashboard_preview.png      # Screenshot for README
│
├── presentation/
│   └── machine_anomaly_presentation.pptx
│
├── requirements.txt
├── .gitignore
└── README.md
```

> **Data**: The raw CSV files are excluded from version control (see `.gitignore`). The dashboard ships with synthetic representative data so it runs without them. To use real data, drop the CSVs into `data/` and run the pipeline script.

---

## ⚙️ Pipeline Overview

The analysis runs in 10 steps:

| Step | Description |
|------|-------------|
| 1 | **Data Loading** — sensor (1-min cadence) + daily usage CSVs |
| 2 | **Sensor Pivot** — aggregate to daily mean/max/std per component |
| 3 | **Data Preparation** — merge datasets; exclude weekends, US holidays, Mondays |
| 4 | **CO2 Segment Handling** — split by tank type; drop segments < 14 days; merge 5 lb → 10 lb |
| 5 | **Feature Engineering** — IQR-scaled day deviation + expanding-median weekday residuals |
| 6 | **Ensemble Detection** — IForest + KNN + LOF scores combined via maximization; MAD-based threshold |
| 7 | **Strict Sensor Filter** — removes usage-only flags (offline/low-demand days) |
| 8 | **Trend Detection** — Theil-Sen regression per machine; flags >15% confident slope change |
| 9 | **Risk Assignment** — spike count tiers upgraded by trend signals |
| 10 | **Driver Analysis** — feature-level root cause per flagged machine |

---

## 🚨 Risk Tiers

| Tier | Criteria | Action |
|------|----------|--------|
| 🔴 **Critical** | ≥ 7 anomaly days **or** trend > 50% change | Dispatch technician within 24h |
| 🟠 **High** | ≥ 5 anomaly days **or** monitor + confirmed trend | Schedule inspection within 1 week |
| 🟡 **Monitor** | ≥ 3 anomaly days | Increase check frequency |
| 🟢 **Normal** | < 3 anomaly days | Routine monitoring |

**Fleet results (10-week window):**
- 1 Critical · 5 High · 6 Monitor · 63 Normal out of 75 machines
- ~3–4% anomaly rate per hardware group (no bias by CO2 type or day of week)
- 15 usage-only false positives removed by strict sensor filter

---

## 📊 Dashboard

The Streamlit dashboard provides three views:

- **Fleet Overview** — risk distribution, anomaly day histogram, failure mode breakdown, CO2 cross-tab, anomaly score scatter
- **Machine Registry** — machines grouped by risk tier with detailed cards for flagged units
- **Machine Detail** — per-machine time-series for all 3 sensors with anomaly date overlays and score timeline

```bash
streamlit run dashboard/dashboard.py
```

---

## 🛠️ Installation

```bash
git clone https://github.com/lauosgom/machine-anomaly-detection-case-study.git
cd machine-anomaly-detection-case-study
uv sync
```

### Run the analysis pipeline
```bash
# Place CSVs in data/ first
python src/bevi_anomaly_detection.py
```

### Launch the dashboard
```bash
streamlit run dashboard/dashboard.py
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
pyod
scipy
holidays
streamlit
plotly
```

See `requirements.txt` for pinned versions.

---

## 🔬 Modeling Decisions

**Why an ensemble instead of a single model?**
IForest catches global outliers, KNN captures local density shifts, and LOF detects neighborhood anomalies. Combining via maximization means any one model flagging a point elevates its score — reducing missed detections without requiring majority agreement.

**Why Theil-Sen for trend detection?**
Linear regression is distorted by the same spikes we're detecting. Theil-Sen is robust to outliers and produces a confidence interval — allowing "confident slope" as a crisp filter rather than a soft threshold.

**Why exclude Mondays?**
Monday usage patterns are systematically lower (weekend carryover), which inflates anomaly rates without reflecting hardware issues.

**Why separate models per CO2 group?**
10 lb and 20 lb tanks have meaningfully different sensor profiles. A single model would learn a mixed distribution and underperform on both.

---

## 📁 Data Schema

**Sensor table** (`ds_2026_case_study_sensor_t.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `PRIMARY_KEY` | str | Row identifier |
| `UNIT_ID` | str | Machine ID |
| `COMPONENT_TYPE` | str | `chiller` or `buffer tank` |
| `METRIC_TYPE` | str | Sensor metric name |
| `METRIC_VALUE` | int | Raw sensor reading |
| `DATE_TIME` | datetime | 1-minute timestamp |

**Usage table** (`ds_2026_case_study_usage_t.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `UNIT_ID` | str | Machine ID |
| `DATE` | date | Daily date |
| `WATER_TYPE` | str | Water dispensing category |
| `WATER_ML` | float | Water dispensed (mL) |
| `CO2_TYPE` | str | Tank size (`5 lb`, `10 lb`, `20 lb`) |
| `CO2_PERCENT_REMAINING` | float | CO2 fill level |

---

## 📄 License

MIT — free to use, adapt, and build on.
