"""Inference and benchmark helpers for the interim HormoneXAI release.

This module serves the supplied base CatBoost model only. It reproduces the
past-only feature transforms used in the upstream `attempt1_ovulation.py`
pipeline and deliberately does not claim the unavailable fertility-detector,
HSMM, or conformal components.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool


PHASES = ("Menstrual", "Follicular", "Fertility", "Luteal")
MODEL_SHA256 = "5795BC9E04E785EA4430334E5B5347DA147CBCBA8A7085A73C6691052EEFB415"

SYMPTOMS = (
    "flow_volume",
    "cramps",
    "bloating",
    "moodswing",
    "sorebreasts",
    "fatigue",
    "headaches",
    "appetite",
    "stress",
)
WEARABLES = (
    "rhr_value",
    "sleep_resting_heart_rate",
    "hr_bpm_mean",
    "hrv_rmssd_mean",
    "resp_full_sleep_breathing_rate",
    "temp_nightly_temperature",
    "wtemp_temperature_diff_from_baseline",
    "stress_stress_score",
    "sleep_overall_score",
    "cgm_glucose_value_mean",
)
KEY_COLUMNS = ("id", "study_interval", "day_in_study")
REQUIRED_COLUMNS = KEY_COLUMNS + SYMPTOMS + WEARABLES

GENERAL_SEVERITY = {
    "not at all": 0,
    "very low": 1,
    "very low/little": 1,
    "low": 2,
    "moderate": 3,
    "high": 4,
    "very high": 5,
}
FLOW_SEVERITY = {
    "not at all": 0,
    "spotting / very light": 1,
    "light": 2,
    "somewhat light": 3,
    "moderate": 4,
    "somewhat heavy": 5,
    "heavy": 6,
    "very heavy": 7,
}


class ModelIntegrityError(RuntimeError):
    """Raised when the local model file is absent or does not match its checksum."""


class InputValidationError(ValueError):
    """Raised when a researcher CSV cannot be transformed safely."""


@dataclass(frozen=True)
class LiveInference:
    participant_id: str
    study_interval: str
    day_in_study: int | float
    probabilities: tuple[float, float, float, float]
    predicted_phase: str
    shap_values: np.ndarray  # class x feature, without the expected-value column
    feature_names: tuple[str, ...]
    feature_values: tuple[float | None, ...]


def verify_model(path: Path) -> str:
    if not path.exists():
        raise ModelIntegrityError("The supplied base CatBoost model is unavailable.")
    digest = sha256(path.read_bytes()).hexdigest().upper()
    if digest != MODEL_SHA256:
        raise ModelIntegrityError(
            "Model integrity check failed. Restore weight/final_catboost.cbm from the approved bundle."
        )
    return digest


def load_model(path: Path) -> CatBoostClassifier:
    verify_model(path)
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def sample_input() -> pd.DataFrame:
    """Return a clearly synthetic 14-day CSV example matching the live schema."""

    rows: list[dict[str, object]] = []
    symptom_cycle = ["Not at all", "Very Low", "Low", "Moderate"]
    for day in range(1, 15):
        row: dict[str, object] = {
            "id": "SYNTHETIC-001",
            "study_interval": "A",
            "day_in_study": day,
            "flow_volume": "Moderate" if day <= 4 else "Not at all",
            "cramps": "Moderate" if day <= 3 else "Very Low",
            "bloating": symptom_cycle[(day + 1) % len(symptom_cycle)],
            "moodswing": symptom_cycle[day % len(symptom_cycle)],
            "sorebreasts": "Very Low" if day < 10 else "Low",
            "fatigue": symptom_cycle[(day + 2) % len(symptom_cycle)],
            "headaches": "Not at all" if day % 5 else "Low",
            "appetite": "Moderate",
            "stress": "Low" if day < 8 else "Moderate",
            "rhr_value": 61 + (day * 0.18),
            "sleep_resting_heart_rate": 57 + (day * 0.16),
            "hr_bpm_mean": 72 + (day * 0.08),
            "hrv_rmssd_mean": 53 - (day * 0.22),
            "resp_full_sleep_breathing_rate": 14.4 + (day * 0.01),
            "temp_nightly_temperature": 36.42 + (day * 0.012),
            "wtemp_temperature_diff_from_baseline": -0.08 + (day * 0.013),
            "stress_stress_score": 30 + (day * 0.6),
            "sleep_overall_score": 84 - (day * 0.25),
            "cgm_glucose_value_mean": 91 + (day * 0.16),
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def sample_csv_bytes() -> bytes:
    return sample_input().to_csv(index=False).encode("utf-8")


def read_and_validate_csv(content: bytes, max_bytes: int = 5 * 1024 * 1024) -> pd.DataFrame:
    if len(content) > max_bytes:
        raise InputValidationError("CSV files must be 5 MiB or smaller.")
    try:
        frame = pd.read_csv(BytesIO(content))
    except Exception as error:  # noqa: BLE001 - translated to a user-facing validation error
        raise InputValidationError("The uploaded file is not a readable UTF-8 CSV.") from error

    frame.columns = [str(column).strip() for column in frame.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise InputValidationError(
            "Missing required columns: " + ", ".join(missing) + ". Download the template and retain every column."
        )
    if frame.empty:
        raise InputValidationError("The uploaded CSV has no daily observations.")

    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    frame["id"] = frame["id"].astype(str).str.strip()
    frame["study_interval"] = frame["study_interval"].astype(str).str.strip()
    if (frame["id"] == "").any() or (frame["study_interval"] == "").any():
        raise InputValidationError("Every row needs a non-identifying id and study_interval.")

    for column in ("day_in_study",) + WEARABLES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame["day_in_study"].isna().any():
        raise InputValidationError("day_in_study must be numeric for every row.")

    duplicate = frame.duplicated(["id", "study_interval", "day_in_study"], keep=False)
    if duplicate.any():
        raise InputValidationError("Each id, study_interval, and day_in_study combination must be unique.")

    frame = frame.sort_values(["id", "study_interval", "day_in_study"], kind="stable").reset_index(drop=True)
    sizes = frame.groupby(["id", "study_interval"], sort=False).size()
    short = sizes[sizes < 10]
    if not short.empty:
        formatted = ", ".join(f"{idx[0]} / {idx[1]} ({count} days)" for idx, count in short.items())
        raise InputValidationError(
            "Each participant interval needs at least 10 chronological records for the anchor features. " + formatted
        )
    return frame


def segment_label(participant_id: str, interval: str) -> str:
    return f"{participant_id} · interval {interval}"


def available_segments(frame: pd.DataFrame) -> list[tuple[str, str]]:
    return [(str(identifier), str(interval)) for identifier, interval in frame[["id", "study_interval"]].drop_duplicates().itertuples(index=False, name=None)]


def _encode_symptom(series: pd.Series, mapping: dict[str, int]) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    textual = series.astype("string").str.strip().str.lower().map(mapping)
    return numeric.where(numeric.notna(), textual).astype(float)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce base_features + anchor_features from the pinned source pipeline."""

    work = frame.copy()
    work["_segment"] = work["id"].astype(str) + "\x1f" + work["study_interval"].astype(str)
    work = work.sort_values(["_segment", "day_in_study"], kind="stable").reset_index(drop=True)
    for column in SYMPTOMS:
        work[column] = _encode_symptom(work[column], FLOW_SEVERITY if column == "flow_volume" else GENERAL_SEVERITY)

    groups = work.groupby("_segment", sort=False)
    feature_map: dict[str, pd.Series] = {}
    raw_features = list(SYMPTOMS) + list(WEARABLES)
    for column in raw_features:
        feature_map[column] = work[column].astype(float)
        for window in (3, 5, 7):
            feature_map[f"{column}_rm{window}"] = groups[column].transform(
                lambda series, width=window: series.rolling(width, min_periods=1).mean()
            )
            feature_map[f"{column}_rs{window}"] = groups[column].transform(
                lambda series, width=window: series.rolling(width, min_periods=1).std().fillna(0)
            )
    # The supplied reference weight was trained with a past-only position
    # feature derived from self-reported flow, rather than an input phase label.
    bleed_days = np.full(len(work), np.nan)
    for _, positions in work.groupby("_segment", sort=False).indices.items():
        onset, last = None, -10**9
        for local_day, position in enumerate(positions):
            flow = work.iloc[position]["flow_volume"]
            is_bleeding = pd.notna(flow) and flow >= 2.0
            if is_bleeding and local_day - last >= 10:
                onset = local_day
            if is_bleeding:
                last = local_day
            if onset is not None:
                bleed_days[position] = local_day - onset
    feature_map["days_since_bleed"] = bleed_days

    def trail_base(column: str) -> pd.Series:
        return groups[column].transform(lambda series: series.shift(1).rolling(10, min_periods=3).mean())

    for column in (
        "temp_nightly_temperature",
        "rhr_value",
        "sleep_resting_heart_rate",
        "wtemp_temperature_diff_from_baseline",
    ):
        feature_map[f"{column}_anchor_dev"] = work[column] - trail_base(column)
        feature_map[f"{column}_anchor_shift3"] = work[column] - groups[column].transform(
            lambda series: series.shift(1).rolling(3, min_periods=1).mean()
        )
        feature_map[f"{column}_anchor_slope"] = groups[column].transform(lambda series: series.diff())

    engineered = pd.DataFrame(feature_map)
    engineered.index = work.index
    engineered["_segment"] = work["_segment"]
    engineered["_id"] = work["id"].astype(str)
    engineered["_interval"] = work["study_interval"].astype(str)
    engineered["_day"] = work["day_in_study"]
    return engineered


def predict_live(
    model: CatBoostClassifier,
    frame: pd.DataFrame,
    participant_id: str,
    study_interval: str,
    day_in_study: int | float,
) -> LiveInference:
    engineered = engineer_features(frame)
    row = engineered.loc[
        (engineered["_id"] == str(participant_id))
        & (engineered["_interval"] == str(study_interval))
        & (engineered["_day"] == day_in_study)
    ]
    if len(row) != 1:
        raise InputValidationError("The selected participant day is unavailable after preprocessing.")

    names = tuple(model.feature_names_)
    missing = [name for name in names if name not in engineered.columns]
    if missing:
        raise InputValidationError(
            "The supplied model expects engineered features that this CSV/pipeline cannot create: "
            + ", ".join(missing[:8])
            + ("…" if len(missing) > 8 else "")
        )
    features = row.loc[:, names].astype(float)
    probabilities = np.asarray(model.predict_proba(features))[0]
    if probabilities.shape[0] != len(PHASES):
        raise RuntimeError("The supplied model did not return four phase probabilities.")

    shap = np.asarray(model.get_feature_importance(Pool(features), type="ShapValues"))
    if shap.ndim != 3 or shap.shape[0] != 1 or shap.shape[1] != len(PHASES):
        raise RuntimeError("The supplied model returned an unexpected multiclass SHAP shape.")
    values = shap[0, :, :-1]
    predicted_index = int(np.argmax(probabilities))
    raw_values = tuple(None if pd.isna(value) else float(value) for value in features.iloc[0].to_numpy())
    return LiveInference(
        participant_id=str(participant_id),
        study_interval=str(study_interval),
        day_in_study=day_in_study,
        probabilities=tuple(float(value) for value in probabilities),
        predicted_phase=PHASES[predicted_index],
        shap_values=values,
        feature_names=names,
        feature_values=raw_values,
    )


def load_benchmark(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError("The bundled benchmark result file is unavailable.")
    frame = pd.read_parquet(path)
    expected = {
        "id",
        "day_in_study",
        "phase",
        "pred",
        "pred_single_stage",
        "proba_Menstrual",
        "proba_Follicular",
        "proba_Fertility",
        "proba_Luteal",
    }
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError("Benchmark file is missing expected columns: " + ", ".join(sorted(missing)))
    if len(frame) != 3110 or frame["id"].nunique() != 42:
        raise ValueError("Benchmark file does not match the approved 42-subject / 3,110-day release.")
    return frame.sort_values(["id", "day_in_study"], kind="stable").reset_index(drop=True)
