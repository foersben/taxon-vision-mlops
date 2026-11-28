# SPDX-FileCopyrightText: 2026 Benjamin Förster
# SPDX-License-Identifier: MIT
"""Stage 6: Conformal Prediction Calibration & OOD Energy Thresholds.

Consumes the exported quantized ONNX graph (models/checkpoints/model_int8.onnx) and discrete
calibration embeddings (data/embeddings/cal_embeddings.pt) to guarantee distribution-free coverage
(1 - alpha) and calibrate Helmholtz free energy OOD rejection bounds without PyTorch head.pt fallback.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mlflow
import mlflow.data
import numpy as np
import torch
import yaml

from taxon_vision.config.loader import get_settings
from taxon_vision.inference.onnx_engine import ONNXInferenceEngine
from taxon_vision.pipelines._logging import configure_pipeline_logging
from taxon_vision.registry.run_context import resume_parent_mlflow_run
from taxon_vision.uncertainty.conformal import SplitConformalPredictor
from taxon_vision.uncertainty.ood_detector import EnergyOODDetector
from taxon_vision.uncertainty.temperature import apply_temperature_softmax, fit_temperature_scaling

logger = logging.getLogger(__name__)


class EmbeddingsAndLabels(NamedTuple):
    """Deserialized NumPy embedding matrix and ground-truth label vector."""

    embeddings: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class _CalibrationSummary:
    """Calibrated conformal, temperature, and OOD thresholds with empirical sample statistics."""

    alpha: float
    q_hat: float
    tau_ood: float | None
    sample_size: int
    empirical_coverage: float
    temperature: float = 1.0
    ood_temperature: float = 1.0


def load_embeddings_and_labels(path: Path) -> EmbeddingsAndLabels:
    """Load embeddings and corresponding labels from a serialized .pt split file.

    Args:
        path: Path to serialized PyTorch embedding partition dictionary.

    Returns:
        EmbeddingsAndLabels of (embeddings, labels) as numpy arrays.
    """
    if not path.exists():
        raise FileNotFoundError(f"Embedding partition file not found: {path}")

    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        embs = data.get("embeddings", data.get("cal_embeddings", data.get("test_embeddings")))
        lbls = data.get("labels", data.get("cal_labels", data.get("test_labels")))
    else:
        raise ValueError(f"Expected dict with embeddings and labels in {path}, got {type(data)}")

    if embs is None or lbls is None:
        raise ValueError(f"Could not extract embeddings or labels from {path}")

    embs_np = embs.numpy() if isinstance(embs, torch.Tensor) else np.asarray(embs, dtype=np.float32)
    lbls_np = lbls.numpy() if isinstance(lbls, torch.Tensor) else np.asarray(lbls, dtype=np.int64)
    return EmbeddingsAndLabels(embeddings=embs_np, labels=lbls_np)


def _save_calibration_artifacts(
    out_path: Path,
    metrics_path: Path | None,
    summary: _CalibrationSummary,
) -> None:
    """Save calibration configuration and optional DVC summary metrics to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_payload = {
        "calibration": {
            "method": "split-conformal",
            "nominal_coverage": round(1.0 - summary.alpha, 4),
            "alpha": round(summary.alpha, 4),
            "q_hat": round(summary.q_hat, 4),
            "tau_ood": round(summary.tau_ood, 4) if summary.tau_ood is not None else None,
            "ood_energy_threshold": round(summary.tau_ood, 4) if summary.tau_ood is not None else None,
            "temperature": round(summary.temperature, 4),
            "ood_temperature": round(summary.ood_temperature, 4),
            "max_set_size_for_auto_accept": 3,
            "empty_set_action": "route_to_human_triage",
            "min_confidence_threshold": 0.60,
            "num_calibration_samples": summary.sample_size,
        }
    }
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_payload, f, sort_keys=False)
    logger.info("Saved calibration configuration to %s", out_path)

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_meta = {
            "alpha": round(summary.alpha, 4),
            "nominal_coverage": round(1.0 - summary.alpha, 4),
            "empirical_calibration_coverage": round(summary.empirical_coverage, 4),
            "q_hat": round(summary.q_hat, 4),
            "tau_ood": round(summary.tau_ood, 4) if summary.tau_ood is not None else None,
            "ood_energy_threshold": round(summary.tau_ood, 4) if summary.tau_ood is not None else None,
            "temperature": round(summary.temperature, 4),
            "ood_temperature": round(summary.ood_temperature, 4),
            "num_calibration_samples": summary.sample_size,
        }
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics_meta, f, indent=2)
        logger.info("Saved calibration summary metrics to %s", metrics_path)


def _build_arg_parser(default_alpha: float) -> argparse.ArgumentParser:
    """Construct CLI argument parser for conformal calibration."""
    parser = argparse.ArgumentParser(description="Calibrate Split Conformal Prediction and OOD energy thresholds.")
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=Path("models/checkpoints/model_int8.onnx"),
        help="Path to exported ONNX model (FP32 or INT8).",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("data/embeddings/cal_embeddings.pt"),
        help="Path to calibration embeddings partition (.pt).",
    )
    parser.add_argument(
        "--val-embeddings",
        type=Path,
        default=None,
        help="Optional validation embeddings partition (.pt) for post-hoc softmax temperature fitting (defaults to sibling val_embeddings.pt).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("config/conformal_config.yaml"),
        help="Destination path for calibrated conformal configuration YAML.",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=None,
        help="Optional destination path for DVC summary metrics JSON.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=default_alpha,
        help=f"Significance level error budget (default: {default_alpha}).",
    )
    parser.add_argument(
        "--ood-tpr",
        type=float,
        default=0.95,
        help="Target true positive rate for in-distribution calibration (default: 0.95).",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        default=False,
        help="Allow synthetic score generation when calibration files are absent.",
    )
    return parser


def _log_calibration_to_mlflow(
    summary: _CalibrationSummary,
    emb_path: Path,
    *,
    out_path: str | None = None,
    embeddings: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> None:
    """Log calibration metrics, dataset lineage, and artifacts to parent MLflow run.

    Args:
        summary: Calibrated summary thresholds and coverage metrics.
        emb_path: Path to calibration embeddings tensor file.
        out_path: Optional destination path for calibration parameters JSON.
        embeddings: Optional in-memory calibration embeddings array.
        labels: Optional in-memory calibration labels array.
    """
    with resume_parent_mlflow_run() as ctx:
        if ctx is None:
            return

        if emb_path.exists() and embeddings is not None and labels is not None:
            with contextlib.suppress(Exception):
                cal_ds = mlflow.data.from_numpy(embeddings, targets=labels, name="cal_embeddings")  # type: ignore[attr-defined]
                mlflow.log_input(cal_ds, context="calibration")

        cal_metrics = {
            "conformal.q_hat": summary.q_hat,
            "conformal.empirical_calibration_coverage": summary.empirical_coverage,
            "conformal.tau_ood": summary.tau_ood if summary.tau_ood is not None else 0.0,
            "conformal.temperature": summary.temperature,
            "conformal.num_calibration_samples": summary.sample_size,
        }
        with contextlib.suppress(Exception):
            if ctx.model_id:
                mlflow.log_metrics(cal_metrics, model_id=ctx.model_id)
            else:
                mlflow.log_metrics(cal_metrics)

        if out_path and Path(out_path).exists():
            mlflow.log_artifact(str(out_path), artifact_path="calibration")


def _resolve_validation_temperature(
    engine: ONNXInferenceEngine,
    val_path: Path,
    default_temp: float,
) -> float:
    """Fit post-hoc softmax temperature $T^*$ strictly on validation ONNX logits when available.

    Summary:
        Loads `val_embeddings.pt` when present, projects embeddings through the target ONNX classification head, and optimises scalar softmax temperature $T^*$ via NLL minimisation.

    Why:
        Fitting $T^*$ strictly on the disjoint validation partition eliminates calibration leakage (Rule 01) whilst ensuring Stage 6 conformal quantiles and Stage 7 ECE are computed on properly calibrated probabilities.

    How:
        Guards on `val_path.exists()`, extracts logits via `engine.project_embeddings`, delegates bounded optimisation to `fit_temperature_scaling`, and falls back to `default_temp` when absent.

    Args:
        engine: Initialised `ONNXInferenceEngine` bound to the deployed ONNX artefact.
        val_path: Filesystem path to `val_embeddings.pt`.
        default_temp: Fallback temperature scalar when validation embeddings are omitted.

    Returns:
        Fitted or fallback positive scalar temperature.
    """
    if not val_path.exists():
        logger.info("Validation embeddings absent at %s; using configured temperature=%.4f.", val_path, default_temp)
        return float(default_temp)
    val_embeddings, val_labels = load_embeddings_and_labels(val_path)
    val_logits = engine.project_embeddings(val_embeddings)
    fitted_temp = fit_temperature_scaling(val_logits, val_labels)
    logger.info("Fitted post-hoc softmax temperature T*=%.4f on %d validation samples.", fitted_temp, len(val_labels))
    return fitted_temp


def calibrate_cli(argv: list[str] | None = None) -> int:
    r"""Execute Split Conformal Prediction and OOD energy calibration pipeline.

    Summary:
        Fits validation temperature $T^*$ (when validation embeddings exist), calibrates decoupled raw-logit Helmholtz OOD thresholds, and computes finite-sample split conformal quantiles $\\hat{q}$ on `cal_embeddings.pt`.

    Why:
        Isolates temperature fitting (`val`), conformal/OOD calibration (`cal`), and unbiased holdout evaluation (`test`) across the Epistemic Diamond DAG without cross-split leakage or OOD energy double-scaling.

    How:
        Resolves $T^*$ via `_resolve_validation_temperature`, computes calibrated probabilities via `apply_temperature_softmax`, calibrates OOD energy strictly on unscaled logits with `settings.model.ood_temperature`, filters in-distribution samples, computes $\\hat{q}$, and persists YAML/JSON/MLflow artefacts.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Integer exit code (0 on success).
    """
    configure_pipeline_logging()
    settings = get_settings()
    parser = _build_arg_parser(settings.conformal.alpha)
    args = parser.parse_args(argv)

    emb_path = args.embeddings
    temperature = float(settings.model.temperature)
    ood_temp = float(settings.model.ood_temperature)

    if not emb_path.exists():
        if not args.allow_synthetic and not settings.model.allow_untrained_fallback:
            logger.error("Calibration embeddings not found at %s. Aborting.", emb_path)
            return 1
        logger.warning("Generating synthetic non-conformity scores and logits for testing.")
        np.random.seed(settings.training.random_seed)
        sample_size = 1000
        mock_probs = np.random.beta(a=8.0, b=1.0, size=sample_size)
        scores = 1.0 - mock_probs
        logits = np.random.randn(sample_size, 10).astype(np.float32)
    else:
        embeddings, labels = load_embeddings_and_labels(emb_path)
        sample_size = len(labels)
        engine = ONNXInferenceEngine(args.onnx_model)
        val_path = args.val_embeddings if args.val_embeddings is not None else emb_path.with_name("val_embeddings.pt")
        temperature = _resolve_validation_temperature(engine, val_path, temperature)
        logits = engine.project_embeddings(embeddings)
        probs = apply_temperature_softmax(logits, temperature)
        scores = 1.0 - probs[np.arange(sample_size), labels]

    percentile = args.ood_tpr * 100.0 if args.ood_tpr <= 1.0 else args.ood_tpr
    tau_ood = EnergyOODDetector.calibrate_threshold_from_logits(logits, percentile=percentile, temperature=ood_temp)
    ood_detector = EnergyOODDetector(energy_threshold=tau_ood, temperature=ood_temp)

    # Filter out-of-distribution calibration samples to guarantee statistical exchangeability
    in_dist_mask = np.array([not ood_detector.is_ood(logit) for logit in logits])
    n_in_dist = int(np.sum(in_dist_mask))
    if n_in_dist > 0:
        filtered_scores = scores[in_dist_mask]
        cal_sample_size = n_in_dist
    else:
        logger.warning("All calibration samples flagged as OOD; falling back to unfiltered calibration.")
        filtered_scores = scores
        cal_sample_size = len(scores)

    q_hat = SplitConformalPredictor.compute_quantile(filtered_scores, args.alpha)
    empirical_coverage = float(np.mean(filtered_scores <= q_hat))

    logger.info(
        "Calibrated Split Conformal Quantile for alpha=%.4f (nominal coverage %.0f%%): q_hat=%.4f, "
        "temperature=%.4f, empirical_coverage=%.2f%%, tau_ood (%.1fth pctl, T_ood=%.2f)=%.4f, in_dist_samples=%d/%d",
        args.alpha,
        (1 - args.alpha) * 100.0,
        q_hat,
        temperature,
        empirical_coverage * 100.0,
        percentile,
        ood_temp,
        tau_ood,
        cal_sample_size,
        sample_size,
    )

    summary = _CalibrationSummary(
        alpha=args.alpha,
        q_hat=q_hat,
        tau_ood=tau_ood,
        sample_size=cal_sample_size,
        empirical_coverage=empirical_coverage,
        temperature=temperature,
        ood_temperature=ood_temp,
    )

    _save_calibration_artifacts(
        out_path=args.out,
        metrics_path=args.metrics_out,
        summary=summary,
    )

    _log_calibration_to_mlflow(
        summary=summary,
        emb_path=emb_path,
        out_path=args.out,
        embeddings=embeddings if emb_path.exists() else None,
        labels=labels if emb_path.exists() else None,
    )

    return 0


main = calibrate_cli

if __name__ == "__main__":
    sys.exit(calibrate_cli())
