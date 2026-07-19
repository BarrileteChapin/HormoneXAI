from __future__ import annotations

from pathlib import Path
import unittest

from model_runtime import (
    InputValidationError,
    PHASES,
    load_benchmark,
    load_model,
    predict_live,
    read_and_validate_csv,
    sample_input,
)


ROOT = Path(__file__).resolve().parents[1]


class ModelRuntimeTests(unittest.TestCase):
    def test_benchmark_release_shape(self) -> None:
        frame = load_benchmark(ROOT / "data" / "benchmark" / "oof_reference.parquet")
        self.assertEqual(len(frame), 3110)
        self.assertEqual(frame["id"].nunique(), 42)
        self.assertEqual(set(PHASES), set(frame["phase"].unique()))

    def test_sample_runs_with_local_shap(self) -> None:
        frame = sample_input()
        validated = read_and_validate_csv(frame.to_csv(index=False).encode("utf-8"))
        result = predict_live(
            load_model(ROOT / "weight" / "final_catboost.cbm"),
            validated,
            "SYNTHETIC-001",
            "A",
            14,
        )
        self.assertEqual(result.predicted_phase, PHASES[int(max(range(4), key=lambda i: result.probabilities[i]))])
        self.assertAlmostEqual(sum(result.probabilities), 1.0, places=6)
        self.assertEqual(result.shap_values.shape, (4, len(result.feature_names)))

    def test_short_history_is_rejected(self) -> None:
        short = sample_input().head(9)
        with self.assertRaises(InputValidationError):
            read_and_validate_csv(short.to_csv(index=False).encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
