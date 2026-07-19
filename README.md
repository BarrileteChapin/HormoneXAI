# HormoneXAI

A Streamlit research workspace for two clearly separated workflows:

- A published, read-only leave-one-subject-out menstrual-phase benchmark explorer.
- A consent-gated live test of the supplied four-class base CatBoost model, including local TreeSHAP.

## Run locally

```powershell
.\project\Scripts\python.exe -m pip install -r requirements.txt
.\project\Scripts\python.exe -m streamlit run app.py
```

The benchmark data is precomputed evaluation output from the colleague's model. The live workflow uses `weight/final_catboost.cbm` with source-aligned symptom, wearable, rolling, and anchor preprocessing. It is research-only and must not be used for diagnosis, treatment, or fertility decisions.

## Live CSV contract

Live testing requires non-identifying daily rows with `id`, `study_interval`, `day_in_study`, the nine symptom columns, and ten wearable/CGM columns. The app derives `days_since_bleed` from `flow_volume`. Download the synthetic template directly from the Analyze screen. Each participant interval needs at least ten daily records.

## Model boundary

The supplied weight is the base CatBoost classifier only. The fertility-detector blend, HSMM temporal decoder, conformal no-call calibration, and hormone-regression artifacts are not bundled yet and are deliberately not simulated.
