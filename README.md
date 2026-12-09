# ✈️ AeroEdge AI

### The Cockpit’s Digital Guardian
**Real-Time Aircraft Fault Detection & Predictive Maintenance | Team GARUDA**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask)
![Machine Learning](https://img.shields.io/badge/ML-Isolation%20Forest-orange)
![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS-blue)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)

## Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Machine Learning Approach](#machine-learning-approach)
- [Implementation and Execution Flow](#implementation-and-execution-flow)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Model Evaluation](#model-evaluation)
- [API and Telemetry](#api-and-telemetry)
- [Troubleshooting](#troubleshooting)
- [Limitations and Future Scope](#limitations-and-future-scope)

## Overview

AeroEdge AI is an edge-oriented aircraft engine health monitoring prototype developed by **Team GARUDA**. It combines machine learning, multivariate engine telemetry and an interactive cockpit-inspired dashboard to identify abnormal operating patterns and support predictive maintenance research.

The system replays NASA C-MAPSS FD001 simulated turbofan engine run-to-failure data, performs local anomaly inference using a pretrained Isolation Forest model, and streams health assessments to a web dashboard. No physical aircraft connection is required for the demonstration.

## Problem Statement

Engine degradation can develop gradually across multiple sensor measurements. Conventional fixed-threshold monitoring alone may miss unusual combinations of otherwise individually acceptable measurements. AeroEdge AI explores a hybrid approach combining unsupervised anomaly detection with explicit operating thresholds to provide interpretable alerts and maintenance-oriented feedback.

## Key Features

- **Dataset-driven telemetry:** Sequential replay of engine unit 1 from FD001, looping after its final cycle.
- **Local AI inference:** Pretrained Isolation Forest model for multivariate anomaly detection.
- **Hybrid fault detection:** Model predictions combined with parameter thresholds.
- **Live dashboard:** Five engine measurements, health score and three rolling sensor trends.
- **Visual alerts:** Normal, warning and critical dashboard states with an animated aircraft fault indicator.
- **Anomaly interpretation:** Assessment, model signal, risk index and suggested maintenance action.
- **Live communication:** Socket.IO telemetry broadcasts every three seconds, with HTTP polling fallback.
- **Terminal monitoring:** Standalone command-line inference every two seconds.
- **Model evaluation:** Accuracy, confusion matrix, precision, recall and F1-score against lifecycle-derived labels.

## System Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS FD001] --> B[Sensor Replay]
    B --> C[Five-Feature Vector]
    C --> D[Pretrained Isolation Forest]
    C --> E[Threshold Rules]
    D --> F[Status and Health Assessment]
    E --> F
    F --> G[Flask Backend]
    G --> H[Socket.IO / HTTP JSON]
    H --> I[Aircraft Monitoring Dashboard]
    C --> J[Standalone Terminal Monitor]
```

## Technology Stack

| Layer | Technology |
| --- | --- |
| Programming | Python, JavaScript |
| Machine learning | scikit-learn, Isolation Forest |
| Data processing | pandas, NumPy |
| Model persistence | Joblib |
| Backend | Flask, Flask-SocketIO |
| Frontend | HTML, CSS, Jinja2, Alpine.js |
| Visualization | Chart.js |
| Optional CSS tooling | Tailwind CSS, Node.js, npm |
| Dataset | NASA C-MAPSS FD001 |

## Dataset

The Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset contains simulated turbofan engine trajectories with progressive degradation.

| FD001 property | Description |
| --- | --- |
| Training trajectories | 100 engines |
| Test trajectories | 100 engines |
| Operating conditions | One (sea level) |
| Fault mode | High-pressure compressor (HPC) degradation |
| Input format | 26 whitespace-separated columns |
| Column layout | Engine ID, cycle, 3 operating settings, 21 sensor measurements |
| Runtime data | `datasets/train_FD001.txt` |

Inspection of the supplied text file confirms **20,631 rows, 26 columns and 100 engine units**. Individual trajectories range from 128 to 362 cycles. Unit 1 contains 192 cycles. The dataset documentation also describes FD002 (260 training / 259 test trajectories, six conditions, HPC degradation), FD003 (100 / 100, one condition, HPC and fan degradation), and FD004 (248 / 249, six conditions, both fault modes); none of those subsets is used here.

The runtime uses the training trajectory of engine unit 1. This is simulated run-to-failure telemetry replay, not live measurements from a physical aircraft.

### Model Input Features

The following order is required by the existing inference code. Legacy backend variable names are retained for compatibility.

| Sensor | Current backend key | Standard C-MAPSS measurement |
| --- | --- | --- |
| s4 | `engine_temp` | LPT outlet temperature (°R) |
| s9 | `vibration` | Physical core speed (rpm) |
| s20 | `oil_pressure` | HPT coolant bleed (lbm/s) |
| s3 | `fuel_flow` | HPC outlet temperature (°R) |
| s14 | `hydraulic_pressure` | Corrected core speed (rpm) |

> **Known data-label issue:** The current dashboard and source comments label these channels as HPC outlet temperature, fan speed, fuel-air ratio, LPC outlet pressure and HPC outlet pressure, respectively. Those labels and units do not match the standard C-MAPSS sensor definitions. Correct the display labels and engineering interpretation before using the prototype for technical validation. The feature order above reflects the actual code; changing it may require retraining.

## Machine Learning Approach

Isolation Forest is an unsupervised anomaly detection algorithm that isolates unusual observations using randomized decision trees. Anomalous observations generally require fewer splits to isolate than typical observations.

The supplied `aircraft_fault_model.pkl` is loaded with Joblib and receives one five-feature sample per inference. Its output is interpreted as `1` for an inlier and `-1` for an outlier. The model is combined with threshold rules in the Flask backend. An anomaly is not, by itself, proof of a specific mechanical fault.

### Verified model artifact configuration

The supplied Joblib artifact was loaded successfully in an isolated analysis environment using scikit-learn 1.8.0. Its stored configuration is:

| Parameter | Value |
| --- | --- |
| Estimator | `sklearn.ensemble.IsolationForest` |
| Trees (`n_estimators`) | 100 |
| Contamination | 0.05 |
| Random seed | 42 |
| `max_samples` | `auto` (256 fitted samples per tree) |
| `max_features` | 1.0 (all five features) |
| Bootstrap | False |
| Fitted input width | 5 |
| Recorded fit sample count | 6,144 |
| Decision offset | -0.5394067193 |
| Serialized scikit-learn version | 1.8.0 |

The artifact does not establish which rows were used for fitting, their preprocessing history, or whether evaluation rows overlap with training. No scaler is applied by the supplied inference scripts. In general, Isolation Forest uses shorter average isolation paths to identify unusual observations; scikit-learn subtracts the fitted offset from its sample score to obtain a decision function. The application uses only `predict`, not the continuous score. Contamination is a fitting parameter, not an observed aircraft failure rate.

### Status Logic

| State | Condition in current code | Health score | Suggested action |
| --- | --- | ---: | --- |
| 🟢 Normal | No critical or warning rule triggered | 92% | Continue monitoring |
| 🟡 Warning | s4 > 1415 or s9 > 9075, without a critical condition | 65% | Schedule maintenance check |
| 🔴 Critical | s4 > 1425, s9 > 9110, s20 < 38.50, or model output = -1 | 35% | Immediate inspection required |

Critical rules take precedence over warning rules. The risk index is `100 - health_score`. These scores are fixed demonstration values, not calibrated failure probabilities. Thresholds are prototype rules, not certified aircraft operating limits.

## Implementation and Execution Flow

### 1. Sensor replay (`simulate_sensor.py`)

At import, pandas reads the whitespace-delimited dataset using columns `unit`, `cycle`, `os1`–`os3`, and `s1`–`s21`. The module filters unit 1 and resets its row index. `generate_sensor_data()` reads `_engine_data.iloc[_idx]`, advances `_idx` modulo the trajectory length, converts the five selected measurements to floats, and returns a nested list of shape `(1, 5)` in the exact order `[s4, s9, s20, s3, s14]`. No random noise, physical sensor acquisition, normalization or synthetic fault injection is performed by this function. Each process has its own replay cursor. The uploaded `simulate_sensor.cpython-314.pyc` is a Python bytecode cache, not a required source file.

### 2. Flask backend (`app.py`)

| Function / component | Responsibility |
| --- | --- |
| Module initialization | Creates Flask app, loads model, suppresses `InconsistentVersionWarning`, optionally initializes Socket.IO in threading mode. |
| `_determine_status` | Applies critical rules before warning rules; returns status, CSS class, fixed health score, assessment, action and critical flag. |
| `_build_snapshot` | Reads next sensor row, predicts anomaly, rounds measurements, updates histories, timestamps and merges status fields. |
| `history_lock` | Protects updates and copies of three shared history lists; each list retains at most 20 values. |
| `_start_telemetry_loop` | Uses `telemetry_lock` and `telemetry_task_started` to start one background broadcast task per process. |
| `_telemetry_broadcast_loop` | Sleeps three seconds, builds a fresh snapshot and emits `telemetry` repeatedly. |
| `dashboard` | Generates a snapshot for every GET; returns JSON for `format=json`, otherwise starts telemetry if available and renders Jinja HTML. |
| `handle_connect` | Ensures background task exists and emits a fresh snapshot to the connecting client's session ID. |

The replay cursor itself is not protected by the history lock. HTTP requests, socket connections and broadcasts all consume samples; the apparent playback rate therefore depends on traffic. Histories are process-wide, not per user. They persist across replay wraparound until overwritten and are lost on restart. There is no database, session-specific engine selection or durable alert storage.

```mermaid
sequenceDiagram
    participant B as Browser
    participant F as Flask
    participant R as FD001 replay
    participant M as Isolation Forest
    B->>F: GET /
    F->>R: generate_sensor_data()
    R-->>F: Five measurements
    F->>M: predict(data)
    M-->>F: 1 or -1
    F->>F: Update histories and status
    F-->>B: Render HTML and initial JSON state
    B->>F: Socket.IO connect
    F-->>B: Fresh telemetry snapshot
    loop Every 3 seconds (background task)
        F->>R: Next row
        F->>M: Predict
        F-->>B: telemetry event
    end
```

### 3. Dashboard template (`templates/dashboard.html`)

Jinja renders initial values and serializes the snapshot into `window.GARUDA_STATE`; `window.GARUDA_SOCKET_ENABLED` tells JavaScript whether socket support exists. The template loads Chart.js, Alpine.js and, conditionally, Socket.IO from CDNs. Alpine updates the browser-local system clock every second; the sensor snapshot clock comes from the server. The page includes six metric cards, three-channel chart, aircraft radar visualization, anomaly interpretation, operating-limit table and operations feed. The header changes visual state for normal, warning and critical conditions. The radar chip represents the model prediction, whereas the main status represents combined rules; they may disagree. The `critical-banner` placeholder is hidden and is not populated by the supplied JavaScript.

### 4. Browser controller (`static/js/dashboard.js`)

| Function | Behavior |
| --- | --- |
| `updateHeroState` | Replaces state classes and updates badge/tagline text. |
| `statusToPillClass`, `statusToChipClass` | Maps status to green, amber or red styling. |
| `setMetric`, `setFeedMode` | Updates metric HTML and connection mode chip. |
| `updateChart` | Creates a Chart.js line chart once, then replaces labels and three datasets and updates without animation. |
| `prependFeedItem` | Prepends timestamp, status and assessment; trims feed to 12 entries. |
| `applySnapshot` | Updates all six metrics, sensor clock, status, assessment, model signal, risk index, radar chip, engine marker and chart. |
| `fetchSnapshot` | Requests `/?format=json` without cache; ignores unsuccessful responses and caught errors. |
| `startPolling` | Starts one three-second interval if not already active. |

The initial state is applied without adding another feed entry. Socket.IO requests WebSocket and polling transports. On connection, the HTTP fallback interval is cleared; on initial connection error or failure to connect within five seconds, HTTP polling starts. If sockets are unavailable, polling starts immediately. There is no explicit disconnect handler to restart polling after a previously successful connection. The chart uses sample positions rather than timestamps or engine cycle IDs, with separate vertical axes for the three displayed channels. The rolling-window chip is rendered only at page load, so its displayed sample count can become stale.

### 5. Styles and aircraft visualization

`dashboard.css` is the stylesheet actually loaded by the template. It provides a dark cockpit-inspired interface, cyan highlights, status-dependent header animations, grid layouts, scrolling feed, chart sizing and responsive breakpoints at 1279, 1023, 899, 768 and 480 pixels. The aircraft stage centers the PNG over two CSS rings (9-second and reverse 13-second rotations). The rings are decorative, not radar measurements. The red engine marker pulses every 1.2 seconds and is hidden unless `critical` is true; its position is fixed relative to the stage, not derived from fault localization. The final `.aircraft-image` rule overrides the earlier width and maximum width. The uploaded HTML references `images/aircraftOLD.png`; the other PNG is not used unless the path is changed. The suggested redesign from earlier discussion is not assumed to be implemented.

`tailwind-input.css` contains base styles, component utilities and animation definitions. `tailwind.config.js` scans HTML and JavaScript, safelists status/chip classes, extends fonts (Space Grotesk and IBM Plex Sans), panel shadow and animations. `package.json` declares a private `garuda` package version 1.0.0 with Tailwind CSS ^3.4.17; `package-lock.json` records dependency resolution. The checked-in dashboard stylesheet differs from the Tailwind source, so rebuilding may remove custom cockpit styling.

### 6. Standalone monitor and evaluation

`EDGE_MONITER.py` loads the same model and replay module in a separate process, prints five readings and sleeps two seconds. Only model output `-1` enters its alert branch. Within that branch, the first matching condition is reported: temperature > 1425, speed > 9110, ratio < 38.50, or otherwise compound anomaly. An inlier prints System Normal even if a dashboard threshold would trigger a warning or critical status. The terminal script has no HTTP connection to the dashboard and does not publish its samples. Stop with Ctrl+C.

`evluate_model.py` is an offline evaluation utility, not a training program. Its exact sampling and measured output are documented below.

## Project Structure

Expected runtime layout (restore the uploaded files to these directories):

```text
AeroEdge-AI/
├── app.py                       # Flask dashboard and telemetry service
├── simulate_sensor.py           # Sequential FD001 sensor replay
├── EDGE_MONITER.py              # Standalone terminal monitoring
├── evluate_model.py             # Model evaluation (existing filename)
├── aircraft_fault_model.pkl     # Pretrained model
├── requirements.txt             # Python dependencies
├── package.json                 # Optional CSS build scripts
├── package-lock.json
├── tailwind.config.js
├── datasets/
│   ├── train_FD001.txt
│   └── readme.txt              # Original dataset notes
├── templates/
│   └── dashboard.html
├── static/
│   ├── css/
│   │   ├── dashboard.css
│   │   └── tailwind-input.css
│   ├── js/
│   │   └── dashboard.js
│   └── images/
│       ├── aircraftOLD.png
│       └── aircraft.png         # Optional replacement aircraft image
└── README.md
```

## Installation and Setup

### 1. Prerequisites

Install Python 3 (Python 3.13 was used for the analysis) and Git. Node.js and npm are only needed if rebuilding Tailwind CSS. Use the Python/scikit-learn versions compatible with the supplied model artifact; the artifact records scikit-learn 1.8.0, while the requirements file does not pin versions. The declared dependencies are numpy, pandas, scikit-learn, joblib, flask, flask-socketio and requests (requests is not used by the supplied Python scripts).

### 2. Open the project

Clone or download this repository and open a terminal in its root directory.

```bash
cd AeroEdge-AI
python3 -m venv .venv
```

Activate the virtual environment on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Verify runtime assets

Ensure `aircraft_fault_model.pkl` is in the project root and `train_FD001.txt` is inside `datasets/`. Rename downloaded copies with suffixes such as `(1)` or `(2)` to the expected filenames. Only load trusted Joblib model files.

The current HTML references `static/images/aircraftOLD.png`. If using the new aircraft image, update the image path in `templates/dashboard.html` accordingly.

### 5. Start the dashboard

```bash
python app.py
```

Open **http://127.0.0.1:5000/** in a browser. The dashboard uses CDN-hosted frontend libraries, so an internet connection may be required even though model inference runs locally.

To stop the application, press `Ctrl+C`.

If port 5000 is occupied (including by macOS Control Center), replace both existing startup blocks at the bottom of `app.py` with this single block and use port 5001:

```python
if __name__ == "__main__":
    if socketio is not None:
        socketio.run(app, host="127.0.0.1", port=5001, debug=True)
    else:
        app.run(host="127.0.0.1", port=5001, debug=True)
```

Open `http://127.0.0.1:5001/` instead. This is a recommended correction, not a change already applied to the uploaded source. Debug mode is for local development only.

### Optional: Rebuild CSS

```bash
npm ci
npm run build:css
```

For development:

```bash
npm run watch:css
```

The existing `dashboard.css` can be used without rebuilding. Rebuilding overwrites that file from `tailwind-input.css`; synchronize custom styles first.

## Terminal Monitoring

```bash
python EDGE_MONITER.py
```

The terminal monitor prints sensor values and model predictions approximately every two seconds. Its alert logic is not identical to the dashboard: it reports anomalies based on the model output first.

## Model Evaluation

```bash
python evluate_model.py
```

The evaluation script selects the first 30% of each engine trajectory as a normal proxy and the final 20% as a degraded proxy. It randomly samples up to 500 observations from each group using seed 42, then reports accuracy, confusion matrix and a classification report.

These are lifecycle-derived proxy labels from the training dataset, not independently verified fault labels or a held-out test benchmark. The supplied evaluation script was executed successfully with the uploaded model and dataset in Python 3.13 / scikit-learn 1.8.0. It produced the following **proxy-label evaluation**, not independent flight-safety validation:

| Metric | Result |
| --- | ---: |
| Samples | 1,000 (500 per class) |
| Accuracy | 93.70% |
| Normal precision / recall / F1 | 0.95 / 0.93 / 0.94 |
| Degraded precision / recall / F1 | 0.93 / 0.95 / 0.94 |

| Actual proxy label \ Predicted | Normal | Degraded |
| --- | ---: | ---: |
| Normal | 464 | 36 |
| Degraded | 27 | 473 |

The degraded-class false negative rate is 27/500 = 5.4%; the normal-class false positive rate is 36/500 = 7.2%. These rates apply only to this sampled proxy-label experiment. A separate training script was not supplied (a `train_model.py` filename is visible in a prior screenshot, but its contents are unavailable). Training data selection and independent test performance remain unknown.

### Replay verification

A separate direct execution of the replay module and model over all 192 unit-1 cycles confirmed the first vector `[1400.6, 9046.19, 39.06, 1589.7, 8138.62]`, an initial inlier prediction and wraparound to that vector after cycle 192. Applying the backend rules to those predictions yielded 148 normal, 3 warning and 41 critical samples (41 model outliers). These are offline checks, not a live Flask/browser integration test.

## API and Telemetry

| Interface | Purpose |
| --- | --- |
| `GET /` | Render the monitoring dashboard |
| `GET /?format=json` | Generate and return a telemetry snapshot |
| Socket.IO event `telemetry` | Push telemetry snapshots to connected clients |

```bash
curl 'http://127.0.0.1:5000/?format=json'
```

Snapshots include five sensor values, model prediction, status, health score, assessment, action, timestamp and rolling histories of up to 20 samples for three channels. The operations feed retains up to 12 entries in the browser.

### Snapshot contract

| JSON field | Type / meaning |
| --- | --- |
| `engine_temp`, `vibration`, `oil_pressure`, `fuel_flow`, `hydraulic_pressure` | Numbers rounded to two decimals; legacy names for s4, s9, s20, s3, s14. |
| `temp_history`, `vib_history`, `oil_history` | Arrays of up to 20 rounded measurements. |
| `prediction` | Integer 1 (inlier) or -1 (outlier). |
| `current_time` | Server-local `HH:MM:SS` string. |
| `status`, `status_class` | Uppercase display status and lowercase CSS state. |
| `health_score` | Integer 92, 65 or 35. |
| `analysis`, `action` | Rule-selected explanatory and maintenance-oriented text. |
| `critical` | Boolean controlling the engine marker. |

There are no POST endpoints, authentication, engine IDs or cycle numbers in the payload. A JSON GET advances replay state, so it is not a read-only snapshot of a fixed sample. The browser calculates risk index separately.

## Verification checklist

| Check | Review outcome |
| --- | --- |
| Dataset shape and unit-1 length | Verified by reading supplied dataset |
| Model configuration and deserialization | Verified by loading supplied artifact |
| Evaluation script | Executed successfully; results above |
| Replay and wraparound | Executed successfully |
| Backend, template, CSS, JavaScript and build configuration | Source reviewed |
| Flask server, socket transport and browser rendering | Not executed: Flask is absent in the analysis environment |
| Training pipeline and physical edge deployment | Not verifiable from supplied files |

For local integration testing, launch the server, open `/`, verify the image at `/static/images/aircraftOLD.png`, inspect `/?format=json`, confirm the chart and feed update, and observe status changes over a complete replay. Check browser developer tools for CDN or socket errors. These are recommended tests, not claimed results.

## Troubleshooting

| Issue | Resolution |
| --- | --- |
| Model file not found | Verify the exact model filename and launch from the project root. |
| Dataset file not found | Place `train_FD001.txt` in `datasets/`. |
| Port 5000 already in use | Stop the existing server or configure another port in the startup code. |
| Model version mismatch | Install the scikit-learn version used to serialize the model. |
| Aircraft image missing | Verify the static image path in the HTML template. |
| Charts not appearing | Check browser console and CDN connectivity. |
| Unexpected replay speed | Multiple requests advance the shared replay index; use a single client for the demo. |

## Limitations and Future Scope

- Correct sensor names, units and engineering interpretations against the original dataset documentation.
- Add reproducible model training, version-pinned dependencies and independent engine-level evaluation.
- Implement Remaining Useful Life (RUL) estimation; the current system detects anomalies rather than predicting cycles to failure.
- Validate performance on FD002–FD004 and varying operating conditions.
- Improve replay synchronization, connection recovery and production server configuration. The current `app.py` contains a redundant server startup block after the main guard; remove it before importing the application as a service.
- Benchmark latency, memory consumption and power on embedded edge hardware before claiming deployment performance.
- Explore persistent event logging, fleet monitoring and authenticated access.

## Safety and Intended Use

AeroEdge AI is an educational and research prototype. It is not certified avionics, a flight-control system, or an approved maintenance decision tool. Do not use its alerts, thresholds or health scores to make real aircraft operational or airworthiness decisions.

## Team

**Team GARUDA** — AeroEdge AI

## References

- A. Saxena, K. Goebel, D. Simon and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” International Conference on Prognostics and Health Management (PHM08), Denver, 2008.
- NASA C-MAPSS turbofan engine degradation simulation dataset and accompanying dataset documentation.
- F. T. Liu, K. M. Ting and Z.-H. Zhou, “Isolation Forest,” IEEE International Conference on Data Mining, 2008.

## Repository maintenance

Keep the model, dataset and required static assets at the documented paths. Exclude virtual environments, `__pycache__/`, `*.pyc` and `node_modules/` from version control; retain the package lockfile. Consider pinning tested Python dependencies and documenting dataset and image redistribution rights. Do not publish untrusted serialized models. The current service has no authentication or TLS configuration and should remain local until production security and deployment requirements are addressed.

## License

A repository license has not been specified. Confirm the applicable project, dataset and third-party asset terms before redistribution.

---

**AeroEdge AI · Team GARUDA**  
*Intelligent monitoring for the future of aviation maintenance.*
