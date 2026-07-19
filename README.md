# HormoneXAI

A Streamlit research-workflow prototype for exploring synthetic hormone-related biosignal predictions and their SHAP feature weights.

## Run locally

```powershell
.\project\Scripts\python.exe -m pip install -r requirements.txt
.\project\Scripts\python.exe -m streamlit run app.py
```

The application uses only bundled synthetic records. Its prediction and SHAP outputs are deterministic preview data until a validated model is integrated.

## Model integration seam

Replace `generate_preview()` in `app.py` with the validated inference adapter. It must return the state label, confidence, narrative, feature-by-time-window SHAP matrix, model version, and provenance described by `PredictionPreview`.
