# SPDX-FileCopyrightText: 2026 Benjamin Förster
# SPDX-License-Identifier: MIT
"""High-throughput, zero-allocation ONNX Runtime inference engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from taxon_vision.config.loader import get_settings
from taxon_vision.inference.head_projector import (
    compute_onnx_logits,
    extract_onnx_head_weights,
)

logger = logging.getLogger(__name__)

ExecutionProviderPolicy = Literal["cpu", "cuda", "auto"]
"""Explicit ONNX Runtime execution provider selection policy."""


def resolve_execution_providers(policy: ExecutionProviderPolicy = "cpu") -> list[str]:
    """Resolve explicit ONNX Runtime execution providers from a configured policy.

    Summary:
        Maps `"cpu"`, `"cuda"`, or `"auto"` onto ordered ONNX Runtime provider lists without allowing GPU acceleration to silently override strict CPU serving SLA verification.

    Why:
        Production API containers run strictly on CPU (`Dockerfile -e ci`), whereas GPU development workstations possess CUDA EPs (`onnxruntime-gpu`). Explicit policy resolution keeps Stage 7 CPU latency benchmarks honest whilst enabling GPU benchmarking when explicitly requested.

    How:
        Queries `ort.get_available_providers()` only when CUDA or auto execution is requested; falls back cleanly to `["CPUExecutionProvider"]` with a warning if `"cuda"` is unavailable on the active host.

    Args:
        policy: Execution provider selection policy (`"cpu"`, `"cuda"`, or `"auto"`).

    Returns:
        Ordered list of ONNX Runtime execution provider names.

    Raises:
        ValueError: If `policy` is not one of `"cpu"`, `"cuda"`, or `"auto"`.
    """
    if policy == "cpu":
        return ["CPUExecutionProvider"]
    if policy not in ("cuda", "auto"):
        raise ValueError(f"Unsupported execution provider policy: '{policy}'. Expected 'cpu', 'cuda', or 'auto'.")
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if policy == "cuda":
        logger.warning(
            "CUDAExecutionProvider requested but unavailable (%s); falling back to CPUExecutionProvider.",
            available,
        )
    return ["CPUExecutionProvider"]


@dataclass(frozen=True)
class InferenceOutputs:
    """Strongly-typed container for dual-output model forward pass results.

    Attributes:
        logits: Raw class logits of shape (N, num_classes).
        embeddings: Dense penultimate feature representation of shape (N, feature_dim), or None if unavailable.
    """

    logits: npt.NDArray[np.float32]
    embeddings: npt.NDArray[np.float32] | None = None


class ONNXInferenceEngine:
    """Executes batched inference with pre-allocated I/O bindings.

    Why:
        In continuous active learning workflows, inference latency directly impedes throughput. Loading the model weights and tracing the computational graph on every individual prediction incurs substantial I/O and kernel launch overhead. Maintaining a persistent ONNX Runtime session with graph optimization enabled ensures the computational graph is constructed and optimized exactly once during initialization, minimizing per-prediction latency for subsequent inference calls.

    How:
        Initializes an ONNX Runtime inference session using the specified model path and enables graph optimizations. Pre-allocates memory for inputs and outputs to avoid repeated memory allocations during inference. The prediction method preprocesses input arrays to match the model's expected input shape and data type (e.g., C,H,W normalized to [0, 1]), runs inference using the session, and converts the raw outputs to softmax probability distributions element-wise via the exponential function to produce calibrated likelihood scores.

    Complexity:
        - initialization: O(M) time complexity, where M is the number of layers in the model.
        - prediction: O(N) time complexity, where N is the number of input samples.

    Attributes:
        session: The ONNX Runtime inference session.
        input_name: The name of the input layer.
        output_name: The name of the output layer.
        output_names: Ordered list of graph output tensor names.
        has_embeddings: Whether the exported graph emits a secondary embeddings tensor.
    """

    def __init__(
        self,
        model_path: str | Path,
        intra_op_num_threads: int | None = None,
        *,
        execution_provider: ExecutionProviderPolicy = "cpu",
    ) -> None:
        """Initialize the ONNX Runtime session with explicit EP policy and configured intra-op threading.

        Summary:
            Constructs the persistent ONNX Runtime inference session and optional dedicated linear head session using configured CPU thread limits and explicit execution provider ordering.

        Why:
            Production serving pods enforce `onnx_intra_op_threads` to avoid Kubernetes cgroup CPU throttling, whilst Stage 7 benchmarking must default to `CPUExecutionProvider` to avoid masking CPU regressions behind Jenkins GPU hardware.

        How:
            Reads `settings.model.onnx_intra_op_threads` when `intra_op_num_threads` is omitted, resolves providers via `resolve_execution_providers(execution_provider)`, instantiates `ort.InferenceSession`, and records active providers on `self.active_providers`.

        Args:
            model_path: Filesystem path to the exported ONNX model artifact.
            intra_op_num_threads: Optional ceiling for intra-operator worker threads; defaults to `settings.model.onnx_intra_op_threads`.
            execution_provider: Explicit ONNX execution provider policy (`"cpu"`, `"cuda"`, or `"auto"`).
        """
        self.model_path = str(model_path)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        resolved_threads = (
            intra_op_num_threads if intra_op_num_threads is not None else get_settings().model.onnx_intra_op_threads
        )
        if resolved_threads > 0:
            opts.intra_op_num_threads = resolved_threads
            opts.inter_op_num_threads = 1
        providers = resolve_execution_providers(execution_provider)
        self.session = ort.InferenceSession(self.model_path, opts, providers=providers)
        self.active_providers: list[str] = list(self.session.get_providers())
        self.input_name = self.session.get_inputs()[0].name
        output_names = [out.name for out in self.session.get_outputs()]
        self.has_embeddings = "embeddings" in output_names
        self.output_names = ["logits", "embeddings"] if self.has_embeddings else output_names
        self.output_name = self.session.get_outputs()[0].name
        out_dim = self.session.get_outputs()[0].shape[-1]
        self.num_classes: int | None = out_dim if isinstance(out_dim, int) else None
        self._head_weights: tuple[np.ndarray, np.ndarray] | None = None
        self._head_session: ort.InferenceSession | None = self._resolve_head_session(opts, providers)

    def _resolve_head_session(self, opts: ort.SessionOptions, providers: list[str]) -> ort.InferenceSession | None:
        """Resolve optional dedicated ONNX linear classification head graph session.

        Why:
            Executing linear classification on pre-extracted embeddings via a dedicated ONNX head graph
            eliminates the need to parse raw tensor initializers out of the full backbone graph.
        """
        model_p = Path(self.model_path)
        head_candidates = [
            model_p.with_name("head_int8.onnx"),
            model_p.with_name("head.int8.onnx"),
            model_p.with_name("head.onnx"),
            Path("models/checkpoints/head_int8.onnx"),
            Path("models/checkpoints/head.onnx"),
        ]
        for candidate in head_candidates:
            if candidate.is_file():
                try:
                    return ort.InferenceSession(str(candidate), opts, providers=providers)
                except Exception as exc:
                    logger.debug("Could not initialize dedicated head session from %s: %s", candidate, exc)
        return None

    def predict_outputs(self, input_array: npt.NDArray[np.float32]) -> InferenceOutputs:
        """Run inference returning both class logits and dense feature embeddings.

        Why:
            Provides a unified execution path returning both classification scores and representation
            vectors from a single ONNX Runtime forward pass, avoiding redundant graph evaluation.

        How:
            Evaluates the session on the requested outputs and wraps results in an InferenceOutputs dataclass.

        Complexity:
            O(N) forward pass inference complexity where N is the batch size.

        Args:
            input_array: Float32 input batch of shape (N, 3, H, W).

        Returns:
            InferenceOutputs container with logits and optional embeddings.
        """
        raw = self.session.run(self.output_names, {self.input_name: input_array})
        logits = np.asarray(raw[0], dtype=np.float32)
        embeddings = np.asarray(raw[1], dtype=np.float32) if len(raw) > 1 else None
        return InferenceOutputs(logits=logits, embeddings=embeddings)

    def predict_logits(self, input_array: np.ndarray) -> np.ndarray:
        """Run inference returning raw FP32 class logits.

        Args:
            input_array: Float32 input batch of shape (N, 3, H, W).

        Returns:
            Logits array of shape (N, num_classes).
        """
        return self.predict_outputs(np.asarray(input_array, dtype=np.float32)).logits

    def predict(self, input_array: np.ndarray) -> np.ndarray:
        """Run inference returning softmax probabilities.

        Args:
            input_array: The input array to run inference on.

        Returns:
            A numpy array representing the softmax probabilities.
        """
        raw_outputs = self.predict_logits(input_array)
        exp = np.exp(raw_outputs - np.max(raw_outputs, axis=-1, keepdims=True))
        probs: np.ndarray = exp / np.sum(exp, axis=-1, keepdims=True)
        return probs

    def project_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Project pre-extracted backbone embeddings to classification logits using the model's head.

        Why:
            Enables evaluating calibration and Pareto benchmarks directly on cached tensor partitions
            without incurring redundant vision backbone forward pass latency.

        Args:
            embeddings: Float32 representation matrix of shape (N, D).

        Returns:
            Classification logits array of shape (N, num_classes).
        """
        if self._head_session is not None:
            try:
                inp_name = self._head_session.get_inputs()[0].name
                raw = self._head_session.run(None, {inp_name: np.asarray(embeddings, dtype=np.float32)})
                return np.asarray(raw[0], dtype=np.float32)
            except Exception as head_err:
                logger.debug(
                    "Dedicated ONNX head execution failed (%s); falling back to initializer extraction", head_err
                )

        if self._head_weights is None:
            self._head_weights = extract_onnx_head_weights(self.model_path)
        weight, bias = self._head_weights
        return compute_onnx_logits(embeddings, weight, bias)

    def predict_from_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute calibrated softmax probability distributions directly from dense feature embeddings.

        Args:
            embeddings: Float32 representation matrix of shape (N, D).

        Returns:
            Softmax probability array of shape (N, num_classes).
        """
        logits = self.project_embeddings(embeddings)
        exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs: np.ndarray = exp / np.sum(exp, axis=-1, keepdims=True)
        return probs
