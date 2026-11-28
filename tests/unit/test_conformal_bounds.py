# SPDX-FileCopyrightText: 2026 Benjamin Förster
# SPDX-License-Identifier: MIT
"""Unit tests for Split Conformal Prediction set generation and triage referrals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from taxon_vision.uncertainty.conformal import ConformalPredictionEngine


def test_conformal_prediction_set() -> None:
    """Verify conformal set construction and triage referral trigger on set cardinality."""
    engine = ConformalPredictionEngine(q_hat=0.8, alpha=0.05, k_max=2)
    # High confidence on class 0 (prob = 0.9 -> score = 0.1 <= 0.8)
    probs_confident = np.array([0.9, 0.05, 0.05])
    pred_set, refer = engine.predict_set(probs_confident)
    assert pred_set == [0]
    assert not refer

    # Ambiguous predictions (probabilities diffuse)
    probs_ambiguous = np.array([0.34, 0.33, 0.33])  # scores ~ 0.66 <= 0.8 -> all 3 admitted
    pred_set, refer = engine.predict_set(probs_ambiguous)
    assert len(pred_set) == 3
    assert refer  # len > k_max (2)

    # Low-confidence singleton prediction set (e.g. 48.2% < 60% threshold, other classes < 20%)
    probs_low_conf = np.array([0.482, 0.18, 0.18, 0.158])
    pred_set_low, refer_low = engine.predict_set(probs_low_conf)
    assert pred_set_low == [0]
    assert refer_low  # Flagged for human review due to min_confidence_threshold


def test_determine_routing_tier_contract() -> None:
    """Verify 4-tier conformal routing contract: DECISIVE, MODERATE, SEVERE, ABSTENTION."""
    from taxon_vision.service.inference import determine_routing_tier
    from taxon_vision.service.schemas import ConformalRoutingTier

    # 1. DECISIVE: |C| = 1 and pi_max >= tau_conf
    assert (
        determine_routing_tier(cardinality=1, top_confidence=0.85, min_confidence_threshold=0.60)
        == ConformalRoutingTier.DECISIVE
    )

    # 2. MODERATE_AMBIGUITY: 1 < |C| <= 3
    assert (
        determine_routing_tier(cardinality=2, top_confidence=0.55, min_confidence_threshold=0.60)
        == ConformalRoutingTier.MODERATE_AMBIGUITY
    )
    assert (
        determine_routing_tier(cardinality=3, top_confidence=0.40, min_confidence_threshold=0.60)
        == ConformalRoutingTier.MODERATE_AMBIGUITY
    )

    # 3. SEVERE_AMBIGUITY: |C| > 3 OR (|C| = 1 and pi_max < tau_conf)
    assert (
        determine_routing_tier(cardinality=4, top_confidence=0.30, min_confidence_threshold=0.60)
        == ConformalRoutingTier.SEVERE_AMBIGUITY
    )
    assert (
        determine_routing_tier(cardinality=1, top_confidence=0.48, min_confidence_threshold=0.60)
        == ConformalRoutingTier.SEVERE_AMBIGUITY
    )

    # 4. ABSTENTION: |C| = 0
    assert (
        determine_routing_tier(cardinality=0, top_confidence=0.10, min_confidence_threshold=0.60)
        == ConformalRoutingTier.ABSTENTION
    )


def test_temperature_scaling_reduces_nll_and_validates_bounds() -> None:
    """Verify fit_temperature_scaling lowers validation NLL/ECE on overconfident logits and guards bounds."""
    from taxon_vision.uncertainty.temperature import apply_temperature_softmax, fit_temperature_scaling

    rng = np.random.default_rng(42)
    base_logits = rng.normal(loc=0.0, scale=1.0, size=(120, 5)).astype(np.float32)
    # Construct labels correlated with base logits, then multiply logits by 4.0 to simulate overconfidence
    probs_true = apply_temperature_softmax(base_logits, 1.0)
    labels = np.array([rng.choice(5, p=row) for row in probs_true], dtype=np.int64)
    overconfident = (base_logits * 4.0).astype(np.float32)

    fitted_temp = fit_temperature_scaling(overconfident, labels)
    assert fitted_temp > 1.2

    probs_before = apply_temperature_softmax(overconfident, 1.0)
    probs_after = apply_temperature_softmax(overconfident, fitted_temp)
    nll_before = float(-np.mean(np.log(np.clip(probs_before[np.arange(len(labels)), labels], 1e-12, 1.0))))
    nll_after = float(-np.mean(np.log(np.clip(probs_after[np.arange(len(labels)), labels], 1e-12, 1.0))))
    assert nll_after < nll_before

    with pytest.raises(ValueError, match="positive scalar"):
        apply_temperature_softmax(overconfident, 0.0)
    with pytest.raises(ValueError, match="positive scalar"):
        apply_temperature_softmax(overconfident, float("nan"))


def test_temperature_and_ood_energy_parity_across_serving_and_pipelines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Verify FastAPI inference, TaxonVisionPyFuncModel, and eval_metrics share identical T* scaling without OOD double-scaling."""
    from pathlib import Path
    from unittest.mock import MagicMock

    import yaml

    from taxon_vision.config.loader import get_settings
    from taxon_vision.inference.mlflow_model import TaxonVisionPyFuncModel
    from taxon_vision.inference.onnx_engine import InferenceOutputs
    from taxon_vision.pipelines.eval_metrics import load_conformal_params
    from taxon_vision.service.inference import _load_calibrated_temperature, get_ood_detector, reset_model_caches
    from taxon_vision.uncertainty.temperature import apply_temperature_softmax

    conf_file = Path(tmp_path) / "conformal_config.yaml"
    conf_file.write_text(
        yaml.safe_dump(
            {
                "calibration": {
                    "q_hat": 0.7,
                    "alpha": 0.05,
                    "ood_energy_threshold": -2.0,
                    "tau_ood": -2.0,
                    "temperature": 2.5,
                    "ood_temperature": 1.0,
                }
            }
        ),
        encoding="utf-8",
    )
    onnx_stub = Path(tmp_path) / "model.onnx"
    onnx_stub.write_bytes(b"stub")

    monkeypatch.setenv("TAXON_CONFORMAL_CONFIG_PATH", str(conf_file))
    reset_model_caches()
    try:
        assert _load_calibrated_temperature() == pytest.approx(2.5)
        eval_conf = load_conformal_params(conf_file)
        assert eval_conf.temperature == pytest.approx(2.5)

        logits = np.array([[4.0, 1.0, -0.5]], dtype=np.float32)
        expected_probs = apply_temperature_softmax(logits, 2.5)

        from mlflow.pyfunc.model import PythonModelContext

        mock_engine = MagicMock()
        mock_engine.predict_outputs.return_value = InferenceOutputs(logits=logits, embeddings=None)
        monkeypatch.setattr("taxon_vision.inference.mlflow_model.ONNXInferenceEngine", lambda _p: mock_engine)

        pyfunc = TaxonVisionPyFuncModel()
        pyfunc.load_context(
            PythonModelContext(  # type: ignore[no-untyped-call]
                artifacts={"onnx_model": str(onnx_stub), "conformal_config": str(conf_file)},
                model_config={},
            )
        )
        df = pyfunc.predict(None, np.zeros((1, 3, 224, 224), dtype=np.float32))

        ood_service = get_ood_detector()
        assert ood_service.temperature == pytest.approx(get_settings().model.ood_temperature)
        assert pyfunc.ood_detector is not None
        assert pyfunc.ood_detector.temperature == pytest.approx(ood_service.temperature)
        assert float(df.iloc[0]["ood_energy"]) == pytest.approx(float(ood_service.compute_energy(logits[0])), abs=1e-4)
        assert float(df.iloc[0]["top1_confidence"]) == pytest.approx(float(np.max(expected_probs)), abs=1e-4)
    finally:
        reset_model_caches()
