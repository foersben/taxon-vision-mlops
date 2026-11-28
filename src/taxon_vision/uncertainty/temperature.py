# SPDX-FileCopyrightText: 2026 Benjamin Förster
# SPDX-License-Identifier: MIT
r"""Post-hoc scalar temperature scaling calibration and numerically stable softmax normalisation.

Summary:
    Fits a single scalar logit temperature $T^*$ via validation-split negative log-likelihood (NLL) minimisation and applies identical temperature-scaled softmax probability calibration across Stage 6 calibration, Stage 7 evaluation, MLflow PyFunc bundles, and FastAPI inference.

Why (Architectural Rationale & Trade-offs):
    Unconstrained linear/cosine classification heads over-sharpen softmax probabilities on holdout distributions, inflating 10-bin Expected Calibration Error (ECE) even when top-1 accuracy exceeds 92%. Fitting a single scalar temperature $T^*$ strictly on the disjoint validation partition reduces ECE without altering argmax rank ordering or introducing additional overfitting parameters, whilst keeping Helmholtz free energy OOD scoring decoupled on unscaled logits.

How (Algorithmic Mechanism & Invariants):
    Uses bounded Brent scalar optimisation (`scipy.optimize.minimize_scalar`) over `[min_temp, max_temp]` with numerically stable log-sum-exp cross-entropy evaluation in float64 precision in $\mathcal{O}(I \cdot N \cdot K)$ time. Preserves Rule 01 split isolation by requiring validation logits exclusively during fitting.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar


def apply_temperature_softmax(
    logits: npt.NDArray[np.float32],
    temperature: float = 1.0,
) -> npt.NDArray[np.float32]:
    """Compute numerically stable temperature-scaled softmax probabilities over logits.

    Summary:
        Divides classification logits along the final axis by positive scalar `temperature` and normalises via max-shifted exponentiation to prevent float overflow or underflow.

    Why:
        Using one shared softmax helper across `calibrate.py`, `eval_metrics.py`, `mlflow_model.py`, and `service/inference.py` guarantees bit-consistent probability calibration across offline DVC pipelines and live HTTP serving.

    How:
        Promotes logits to `float64` before division by `temperature` and max subtraction along `axis=-1`, then normalises and returns a contiguous `float32` array matching the input rank (`1D` or `2D`).

    Args:
        logits: Classification logits array of shape `(K,)` or `(N, K)`.
        temperature: Strictly positive logit temperature divisor (`> 0.0`).

    Returns:
        Calibrated probability array of dtype `np.float32` matching `logits.shape`.

    Raises:
        ValueError: If `temperature <= 0.0` or is non-finite.
    """
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperature must be a finite positive scalar (> 0), got {temperature}.")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return np.asarray(probs, dtype=np.float32)


def _compute_mean_nll(logits: npt.NDArray[np.float64], labels: npt.NDArray[np.int64], temperature: float) -> float:
    """Evaluate numerically stable mean negative log-likelihood (cross-entropy) at a candidate temperature."""
    scaled = logits / temperature
    max_logits = np.max(scaled, axis=1, keepdims=True)
    log_z = max_logits[:, 0] + np.log(np.sum(np.exp(scaled - max_logits), axis=1))
    target_logits = scaled[np.arange(len(labels)), labels]
    return float(np.mean(log_z - target_logits))


def fit_temperature_scaling(
    logits: npt.NDArray[np.float32],
    labels: npt.NDArray[np.int64],
    *,
    min_temp: float = 0.1,
    max_temp: float = 10.0,
) -> float:
    r"""Fit post-hoc scalar softmax temperature $T^*$ by minimising validation negative log-likelihood.

    Summary:
        Finds the unique convex optimum $T^* \in [\text{min\_temp}, \text{max\_temp}]$ minimising cross-entropy loss on validation logits without modifying classification head weights or touching calibration/test partitions.

    Why:
        Temperature scaling corrects probability overconfidence (high ECE) in a single scalar degree of freedom whilst preserving rank order (`argmax`), leaving top-1 accuracy unchanged and preventing overfitting on small validation sets.

    How:
        Validates logit/label dimensions and temperature bounds, converts arrays to `float64`/`int64`, and runs deterministic bounded Brent scalar minimisation (`scipy.optimize.minimize_scalar`).

    Args:
        logits: Raw unscaled validation classification logits of shape `(N, K)`.
        labels: Integer ground-truth class indices of shape `(N,)`.
        min_temp: Lower optimisation bound for temperature (`> 0.0`).
        max_temp: Upper optimisation bound for temperature (`> min_temp`).

    Returns:
        Fitted optimal scalar temperature $T^*$.

    Raises:
        ValueError: If arrays are empty, dimensionalities disagree, or temperature bounds are invalid.
    """
    logits_f64 = np.asarray(logits, dtype=np.float64)
    labels_i64 = np.asarray(labels, dtype=np.int64)
    if logits_f64.ndim != 2 or logits_f64.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D logits matrix, got shape {logits_f64.shape}.")
    if labels_i64.ndim != 1 or labels_i64.shape[0] != logits_f64.shape[0]:
        raise ValueError(
            f"Labels shape {labels_i64.shape} incompatible with logits sample count {logits_f64.shape[0]}."
        )
    if min_temp <= 0.0 or min_temp >= max_temp:
        raise ValueError(f"Invalid temperature search bounds: ({min_temp}, {max_temp}).")

    result = minimize_scalar(
        lambda t: _compute_mean_nll(logits_f64, labels_i64, float(t)),
        bounds=(min_temp, max_temp),
        method="bounded",
    )
    return float(result.x)
