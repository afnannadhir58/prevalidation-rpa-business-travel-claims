# RPA Pre-Validation for Business Travel Claims

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PM4Py](https://img.shields.io/badge/Process%20Mining-PM4Py-1F4E78)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20Prefix%201-EC6B2D)
![SHAP](https://img.shields.io/badge/Explainability-SHAP%20TreeExplainer-6B46C1)
![Dataset](https://img.shields.io/badge/Dataset-BPI%20Challenge%202020-2E7D32)

End-to-end **Process Mining**, **Predictive Process Monitoring (Prefix 1 Causal-Only XGBoost)**, and **Explainable RPA Pre-Validation** system built on the **BPI Challenge 2020 — Domestic Declarations** event log (`data/domestic_declarations_clean.csv`).

The system screens business travel expense claims **at submission time (Prefix 1)** by combining rule-based SOP completeness checks, a leakage-free XGBoost classifier trained under a strict temporal cutoff, and non-causal **SHAP** (+ optional LLM) feedback to route potentially non-compliant claims for early administrative review.

---

## Architecture & Workflow

```mermaid
flowchart LR
    A["BPI 2020 Event Log<br/>domestic_declarations_clean.csv<br/>(10,357 cases | 55,628 events)"] --> B["Stage 1: Process Discovery<br/>Inductive vs Heuristic Mining<br/>vs Ideal SOP Conformance"]
    B --> C["Stage 2: Bottleneck Analysis<br/>Performance DFG, Waiting Times<br/>& Rejection Loops"]
    C --> D["Stage 3: Prefix 1 XGBoost<br/>Causal-Only Features (19)<br/>Strict Temporal Cutoff 70/20/10"]
    D --> E["Stage 4: RPA Pre-Validation Gate<br/>Rule-Based SOP Check + XGBoost<br/>Locked Threshold (Val Recall >= 0.60)"]
    E -->|Flagged| F["Non-Causal SHAP Feedback<br/>& Route to Admin Review"]
    E -->|Clear| G["Proceed to Admin Approval"]
    F --> H["Final Decision Remains with<br/>Authorized Approvers"]
    G --> H
```

> **Conceptual Boundary:** Target `sop_deviation` estimates potential deviation from ideal SOP variants based on Prefix 1 attributes and causal historical context—it does **not** directly predict human admin rejection. The RPA gate acts strictly as an **early screening & advisory layer**; final approval authority always remains with authorized reviewers.

---

## Key Features

- **Stage 1 — Process Discovery (`src/process_mining/discovery.py`)**: Compares Inductive Mining and Heuristic Mining (baseline & tuned) against ideal SOP variants using fitness, precision, generalization, simplicity, and composite SOP score.
- **Stage 2 — Bottleneck Analysis (`src/process_mining/bottleneck_analysis.py`)**: Builds duration-weighted Performance DFGs via PM4Py and Pandas to quantify transition waiting times, rework/rejection loops, and bottleneck severity rankings.
- **Stage 3 — Prefix 1 Causal-Only Modeling (`src/modeling/xgboost_pipeline.py`)**:
  - Uses strictly **Prefix 1** features available at submission (`activity_1`, `role_1`, `resource_1`, `amount`, submission timing, payment batch schedule, and 6 strictly past causal temporal history features computed before `ts_start`).
  - Enforces **Strict Temporal Cutoff Chronological Split (70% / 20% / 10%)** with zero temporal overlap and removes ERP post-rejection `Amount <= 0` artifacts to eliminate target leakage.
  - Locks operating thresholds solely on the Validation Set before single-pass Testing Set evaluation.
- **Stage 4 — Explainable RPA Web Portal (`web_server.py` + `frontend/`)**:
  - Interactive submission form with 1-click demo scenarios, live admin monitor queue, and real chronological BPI 2020 test-case evaluator.
  - Local **SHAP TreeExplainer** feature contribution breakdown + advisory reasoning via **Offline SHAP-Grounded Engine**, **Google Gemini API**, or **OpenAI-compatible / local Ollama** endpoints.

---

## Key Results

### 1. Process Discovery vs. Ideal SOP (Stage 1)

| Process Discovery Model | SOP Fitness | SOP Precision | SOP F1 | Full Log Precision | Simplicity | Composite SOP Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inductive Mining (Upgraded `nt=0.10`)** *(Selected)* | **1.0000** | 0.5000 | **0.6667** | 0.6427 | **0.7231** | **0.7795** |
| Heuristic Mining (Upgraded `dt=0.99`) | 0.9065 | **0.5023** | 0.6464 | **0.9772** | 0.6757 | 0.7282 |
| Heuristic Mining (Baseline `dt=0.50`) | 0.9182 | 0.4302 | 0.5859 | 0.9541 | 0.6056 | 0.7005 |
| Inductive Mining (Baseline `nt=0.00`) | 1.0000 | 0.1793 | 0.3041 | 0.4007 | 0.6078 | 0.6539 |

### 2. Top Bottleneck Transitions (Stage 2)

| Rank | Transition | Category | Count | Mean Wait | Severity Score |
| :---: | :--- | :--- | ---: | ---: | :---: |
| 1 | `FINAL_APPROVED by SUPERVISOR` → `REJECTED by MISSING` | Rejection Loop | 86 | 11.03 days | **66.30** |
| 2 | `REJECTED by MISSING` → `SUBMITTED by EMPLOYEE` | Rejection Loop | 61 | 8.56 days | **61.56** |
| 3 | `Request Payment` → `Payment Handled` | Payment Batch | 9,911 | 3.57 days | **51.60** |
| 4 | `REJECTED by EMPLOYEE` → `SUBMITTED by EMPLOYEE` | Rejection Loop | 1,066 | 5.23 days | **47.79** |
| 5 | `FINAL_APPROVED by SUPERVISOR` → `Request Payment` | Post-Approval | 9,912 | 3.07 days | **46.40** |

### 3. Prefix 1 Causal-Only Model — Strict Temporal Cutoff & Locked Thresholds (Stage 3 & 4)

Chronological dataset after removing right-censored cases (`ts_end > cutoff`) and ERP `Amount <= 0` artifacts (**0 temporal overlap**):
- **Training (70% early):** `6,776` cases (`38.39%` SOP deviation)
- **Validation (20% middle):** `1,726` cases (`8.00%` SOP deviation)
- **Testing (10% late, locked):** `986` cases (`9.84%` SOP deviation)

On the clean artifact-free chronological test set (`n = 986`, `97` positive deviations), the Prefix 1 Causal-Only model achieves **ROC-AUC `0.5674`** and **PR-AUC `0.1381`** (**1.40× lift** over the `0.0984` prevalence baseline), reflecting the honest predictive ceiling at Prefix 1 without ERP leakage.

| Threshold Policy *(Locked on Validation)* | Threshold | Val Recall | Test Recall | Test Precision | Test F2 | Flag Rate | Test CM (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (`0.50`) | `0.50` | 0.000 | 0.000 | 0.000 | 0.000 | 0.0% | `889 / 0 / 97 / 0` |
| Validation F1-Optimal | `0.19` | 0.268 | 0.144 | **0.149** | 0.145 | 9.5% | `809 / 80 / 83 / 14` |
| **Val Target Recall ≥ 0.60 *(Recommended)*** | **`0.12`** | **0.601** | **0.485** | 0.105 | **0.281** | 45.5% | `487 / 402 / 50 / 47` |
| Validation F2-Optimal (Recall 2×) | `0.11` | 0.630 | 0.495 | 0.103 | 0.281 | 47.2% | `472 / 417 / 49 / 48` |

<details>
<summary><strong>Preview Key Visual Artifacts (Click to Expand)</strong></summary>

| Process Discovery & Bottleneck | Prefix 1 Causal-Only PR & SHAP |
| :---: | :---: |
| ![Bottleneck Ranking](outputs/figures/tahap2_peringkat_tahap_bottleneck.png) | ![Causal PR Tradeoff](outputs/figures/tahap3_causal_only_pr_and_threshold_tradeoff.png) |
| ![Regime Drift 2017 vs 2018](outputs/figures/tahap3_regime_drift_2017_2018.png) | ![Global SHAP Causal-Only](outputs/figures/tahap4_causal_only_shap_global.png) |

</details>

---

## Project Structure

```text
rpa-prevalidation-business-travel-claims/
├── .gitignore
├── README.md
├── requirements.txt
├── web_server.py                              # REST API + static web server (Prefix 1 RPA Portal)
├── data/
│   └── domestic_declarations_clean.csv        # Cleaned BPI Challenge 2020 event log (CSV)
├── frontend/
│   ├── index.html                             # RPA Pre-Validation web UI
│   ├── style.css
│   └── app.js
├── notebooks/
│   ├── 01_data_exploration.ipynb              # Event log EDA & SOP compliance overview
│   ├── 02_process_discovery.ipynb             # Stage 1: Inductive vs Heuristic Mining
│   ├── 03_bottleneck_analysis.ipynb           # Stage 2: Performance DFG & rejection loops
│   └── 04_xgboost_model.ipynb                 # Stage 3 & 4: Prefix 1 Causal-Only XGBoost & SHAP
├── src/
│   ├── config.py                              # Central paths, ideal SOP variants & Prefix 1 settings
│   ├── main.py                                # End-to-end CLI pipeline (Stages 1–4)
│   ├── data/
│   │   └── load_event_log.py                  # Event log CSV loader, cleaner & log stats
│   ├── process_mining/
│   │   ├── discovery.py                       # Stage 1: Process Discovery & SOP conformance
│   │   └── bottleneck_analysis.py             # Stage 2: Performance DFG & bottleneck ranking
│   ├── modeling/
│   │   └── xgboost_pipeline.py                # Stage 3: Prefix 1 features, chronological split & XGBoost
│   ├── explainability/
│   │   ├── shap_explainer.py                  # Stage 4A: SHAP TreeExplainer (global & local)
│   │   └── llm_reasoner.py                    # Stage 4B: Offline SHAP-grounded / Gemini / Ollama reasoner
│   └── rpa_prevalidation/
│       └── prevalidation_gate.py              # Stage 4: CausalSOPPrevalidationService (Prefix 1)
└── outputs/
    ├── figures/                               # Generated PNG plots (Stages 1–4)
    ├── models/
    │   ├── xgboost_model_prefix_1_historical_chronological.pkl
    │   ├── rpa_model_config.json              # Locked thresholds & feature schema
    │   └── history_cases.csv                  # Historical reference cases for causal features
    └── reports/                               # Evaluation & audit CSV tables (Stages 1–4)
```

---

## Quick Start

### 1. Setup Environment

```bash
git clone <your-repo-url>
cd rpa-prevalidation-business-travel-claims

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the RPA Pre-Validation Web Portal

The pre-trained Prefix 1 Causal-Only model (`outputs/models/xgboost_model_prefix_1_historical_chronological.pkl`) is included so you can run the portal immediately:

```bash
python web_server.py
```

Open **[http://localhost:8000](http://localhost:8000)** in your browser to:
- Test 1-click claim presets or submit custom travel declarations.
- Inspect real-time **XGBoost Prefix 1** deviation probability, **SHAP** feature drivers, and advisory feedback (offline by default, or configure Gemini / Ollama in Settings).
- Evaluate real chronological test cases from the BPI Challenge 2020 dataset.

### 3. Re-run the Full End-to-End Pipeline (Optional)

To regenerate Process Discovery, Bottleneck Analysis, Prefix 1 Causal-Only XGBoost training, and SHAP outputs from `data/domestic_declarations_clean.csv`:

```bash
python src/main.py
```

Or explore each stage interactively in `notebooks/` (`01` → `04`).

---

## REST API Endpoints (`web_server.py`)

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Service status and locked validation thresholds |
| `GET` | `/api/sample-cases` | Representative Prefix 1 cases from the chronological test set |
| `GET` | `/api/admin-queue` | Recent submissions routed through the RPA monitor |
| `POST` | `/api/validate` | Run rule-based SOP check + Prefix 1 XGBoost + SHAP feedback on a new claim |
| `POST` | `/api/validate-real-case` | Evaluate a selected chronological test case by `row_index` |

---

## Dataset Attribution

Dataset sourced from **BPI Challenge 2020: Domestic Declarations** (4TU.ResearchData, Eindhoven University of Technology).
