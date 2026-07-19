# HormoneXAI

<p align="center">
  <img src="Design/stitch_hormonal_state_analytics/images/logo.png" alt="HormoneXAI illustrated mark" height="96">
</p>

<p align="center">
  <strong>A research workspace for interpretable hormone-health biosignal modelling.</strong><br>
  Explore held-out benchmark evidence or run the verified base model against a consented, non-identifying daily research CSV.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Streamlit-Research%20workspace-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit research workspace">
  <img src="https://img.shields.io/badge/Use-Research%20only-5A45CB" alt="Research use only">
</p>

<p align="center">
  <a href="https://hormonexai.streamlit.app/"><strong>Open the live research workspace</strong></a>
</p>

> **Research-use only.** HormoneXAI is not a medical device and must not be used for diagnosis, treatment, fertility decisions, or individual clinical advice.

<p align="center">
  <img src="Design/stitch_hormonal_state_analytics/images/screen.png" alt="HormoneXAI research workspace interface" width="100%">
</p>

## What HormoneXAI does

HormoneXAI keeps two research workflows deliberately separate:

| Research path | Purpose | What it provides |
| --- | --- | --- |
| **Explore benchmark cohort** | Review the published held-out evaluation output. | 42 participants, 3,110 daily predictions, phase distributions, confusion matrix, and participant/day drill-down. |
| **Test live base model** | Evaluate the supplied four-class CatBoost base classifier using a research CSV. | Raw phase probabilities, selected-day metadata, and genuine local CatBoost TreeSHAP values. |

The Streamlit experience preserves the full researcher journey:

Welcome tour -> Dashboard -> Live Base Model Test / Cohort Insights -> Explainability -> Methodology

## Research workspace

| Screen | Researcher task |
| --- | --- |
| **Dashboard** | Choose between the live base-model route and the published benchmark route, with model status and research-use safeguards. |
| **Live Base Model Test** | Upload a consented, non-identifying daily CSV, select a participant and analysis day, and generate a base-model preview. |
| **Explainability** | Inspect a signed feature-by-phase TreeSHAP matrix, ranked local contributions, and interpretation boundaries. |
| **Cohort Insights** | Explore aggregate synthetic/reference patterns without mixing them with live uploaded data. |
| **Methodology** | Review model checksum, data provenance, preprocessing contract, limitations, and reproducibility notes. |

## Quick start

The deployed research workspace is available at **[hormonexai.streamlit.app](https://hormonexai.streamlit.app/)**.

## Live CSV contract

The live workflow is designed for longitudinal, daily research data only. A downloadable synthetic template is available directly from **Live Base Model Test**.

| Requirement | Details |
| --- | --- |
| Identity fields | <code>id</code>, <code>study_interval</code>, and <code>day_in_study</code> |
| Symptom data | 9 daily symptom/flow columns, including <code>flow_volume</code> |
| Biosignals | 10 wearable or CGM columns, including resting heart rate, temperature, HRV, sleep, and glucose measures |
| Time ordering | One unique chronological row per participant, interval, and study day |
| Minimum history | At least 10 daily records per participant interval for rolling and anchor features |
| Data handling | The app keeps uploaded CSV data in the Streamlit session only; it is not incorporated into cohort metrics |

Use only data that is consented, non-identifying, and approved for this research purpose. Do not upload protected health information.

## Model scope and interpretation

The current live route serves the bundled <code>weight/final_catboost.cbm</code> **base** CatBoost classifier.

- Four output classes: **Menstrual**, **Follicular**, **Fertility**, and **Luteal**
- Source-aligned daily symptom, wearable, rolling, and past-only anchor features
- Integrity checked before use with SHA-256: <code>5795BC9E04E785EA4430334E5B5347DA147CBCBA8A7085A73C6691052EEFB415</code>
- Local TreeSHAP values for live predictions only

The benchmark route provides released out-of-fold (OOF) probabilities. It cannot reconstruct local SHAP explanations because the original fold-specific daily inputs and weights are not present in an OOF result row.

The following full-pipeline components are intentionally not represented as available in this interface: the fertility-detector blend, HSMM temporal decoder, conformal no-call calibration, and hormone-regression artifacts. A phase probability or SHAP value is an associative model output, not evidence of causation or an endocrine condition.

## Reproducibility and upstream models

HormoneXAI is the researcher-facing Streamlit integration. The upstream model implementations and materials for reproducing the research are maintained in our teammates's repository:

**[poshygg/oundation-Models-for-Women-s-Hormonal-Health-](https://github.com/poshygg/oundation-Models-for-Women-s-Hormonal-Health-)**

Use that repository as the source of truth for the upstream modelling work, training/evaluation context, and reproducibility of the model research. This application does not train a replacement model at runtime; it packages the approved base-model weight and OOF reference results needed for the two in-app workflows.

For any study, record the exact upstream commit or release used alongside the app version and model checksum before reporting results.

## Repository layout

~~~text
.
|-- app.py                         # Streamlit screens and shared researcher workspace
|-- model_runtime.py               # Validation, feature engineering, CatBoost, and TreeSHAP helpers
|-- weight/
|   \-- final_catboost.cbm         # Verified four-class base-model weight
|-- data/benchmark/
|   |-- oof_reference.parquet      # Held-out OOF benchmark results
|   \-- oof_fertility_detector.parquet
|-- Design/.../images/             # HormoneXAI visual system and character assets
|-- tests/                         # Runtime integration checks
\-- requirements.txt
~~~
