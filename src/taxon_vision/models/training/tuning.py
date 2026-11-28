# SPDX-FileCopyrightText: 2026 Benjamin Förster
# SPDX-License-Identifier: MIT
"""Automated hyperparameter optimization with Optuna and MLflow."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import mlflow
import optuna
import yaml
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient
from optuna.exceptions import ExperimentalWarning
from torch import nn, optim

from taxon_vision.config.loader import get_settings
from taxon_vision.models.loss import ClassBalancedLoss
from taxon_vision.models.training.dataset import get_dvc_dataset_hash
from taxon_vision.models.training.embeddings import train_head_on_cached_embeddings
from taxon_vision.models.training.types import EmbeddingSplit, HeadTrainingConfig, TuningConfig
from taxon_vision.models.training.visualizations import log_optuna_diagnostic_plots
from taxon_vision.registry.run_context import (
    ensure_dagshub_auth,
    inject_lineage_tags,
    resolve_reachable_tracking_uri,
)

warnings.filterwarnings("ignore", category=ExperimentalWarning)

logger = logging.getLogger(__name__)

SEARCH_SPACE_VERSION: str = "v2"
"""Semantic version tag invalidated whenever the Optuna hyperparameter search space or loss objective changes."""


def compute_optuna_study_fingerprint(data: EmbeddingSplit, num_classes: int, cfg: TuningConfig) -> str:
    """Compute a deterministic multi-factor Optuna study fingerprint isolating incompatible search histories.

    Summary:
        Hashes the training embedding tensor contents, backbone extractor identifier, linear head topology, loss penalty configuration, and hyperparameter search-space bounds into a 10-character SHA-256 prefix.

    Why:
        Persisting one unversioned SQLite/PostgreSQL Optuna study per extractor causes Tree-structured Parzen Estimator (TPE) sampling across builds to mix validation scores from superseded feature datasets, altered class counts, or modified regularisation bounds.

    How:
        Feeds contiguous raw bytes of `train_embeddings` and `train_labels` alongside architectural, loss, and search-space descriptors into `hashlib.sha256()` and truncates the hexadecimal digest to 10 characters in O(N * D) over training samples.

    Args:
        data: Pre-computed `EmbeddingSplit` containing training features and labels.
        num_classes: Output class count configured for the classification head.
        cfg: `TuningConfig` defining extractor identity, loss penalty, and search bounds.

    Returns:
        Deterministic 10-character hexadecimal fingerprint string.
    """
    digest = hashlib.sha256()
    train_emb = data.train_embeddings.detach().cpu().contiguous().numpy()
    train_lbl = data.train_labels.detach().cpu().contiguous().numpy()
    digest.update(str(tuple(train_emb.shape)).encode("utf-8"))
    digest.update(train_emb.tobytes())
    digest.update(train_lbl.tobytes())
    descriptor = (
        f"|extractor={cfg.extractor_name}"
        f"|head=dropout+linear:{data.feature_dim}->{num_classes}"
        f"|loss=ClassBalancedLoss:val_loss_penalty={cfg.val_loss_penalty:.6g}"
        f"|space={SEARCH_SPACE_VERSION}"
        f":lr=({cfg.lr_min:.6g},{cfg.lr_max:.6g})"
        f":wd=({cfg.weight_decay_min:.6g},{cfg.weight_decay_max:.6g})"
        f":do=({cfg.dropout_min:.6g},{cfg.dropout_max:.6g})"
        f":epochs={cfg.epochs_per_trial}"
    )
    digest.update(descriptor.encode("utf-8"))
    return digest.hexdigest()[:10]


class TrialComponents(NamedTuple):
    """Instantiated classification head, loss criterion, and optimizer for an Optuna trial."""

    head: nn.Module
    criterion: ClassBalancedLoss
    optimizer: optim.Optimizer


class TuningResult(NamedTuple):
    """Best hyperparameter mapping paired with the completed Optuna Study object."""

    best_params: dict[str, Any]
    study: optuna.Study


@dataclass(frozen=True)
class _TrialScoreSummary:
    """Calibration-penalised trial objective breakdown for Optuna scoring and MLflow telemetry."""

    objective_score: float
    peak_val_pr_auc: float
    min_val_loss: float


def _compute_calibrated_objective_score(
    history: dict[str, list[float]],
    val_loss_penalty: float,
) -> _TrialScoreSummary:
    """Compute a calibration-aware HPO score penalising high validation loss alongside Macro PR-AUC.

    Why:
        Pure rank-based Macro PR-AUC is scale-invariant to logit magnitude, allowing Bayesian search to eliminate L2 weight decay and inflate linear head norms until softmax saturates on out-of-distribution inputs. Dividing peak PR-AUC by ``1 + penalty * min_val_loss`` penalises overconfident validation misclassifications whilst remaining strictly bounded within ``[0.0, 1.0]``.

    How:
        Extracts the maximum ``val_pr_auc`` and minimum ``val_loss`` across epochs in ``history`` and returns ``_TrialScoreSummary`` carrying the penalised scalar score and raw component metrics.

    Args:
        history: Epoch metric history produced by ``train_head_on_cached_embeddings``.
        val_loss_penalty: Non-negative damping coefficient applied to minimum validation loss.

    Returns:
        Frozen ``_TrialScoreSummary`` containing ``objective_score``, ``peak_val_pr_auc``, and ``min_val_loss``.
    """
    val_prs = history.get("val_pr_auc")
    val_losses = history.get("val_loss")
    peak_pr = float(max(val_prs)) if val_prs else 0.0
    min_loss = float(min(val_losses)) if val_losses else 0.0
    penalty_factor = 1.0 + max(0.0, val_loss_penalty) * max(0.0, min_loss)
    return _TrialScoreSummary(
        objective_score=peak_pr / penalty_factor,
        peak_val_pr_auc=peak_pr,
        min_val_loss=min_loss,
    )


class HyperparameterObjective:
    """Optuna objective function evaluating candidate hyperparameters on cached embeddings.

    Why:
        Grid and random searches scale exponentially with the number of hyperparameters and waste compute exploring unpromising regions of hyperparameter space. Bayesian optimization with Tree-structured Parzen Estimators (TPE) constructs probabilistic models of the objective function p(x|y), focusing search effort on high-performing configurations. Coupling TPE with Asynchronous Successive Halving (ASHA) pruning allows aborting underperforming trials within 2 epochs, reducing total tuning duration by 3-5x.

    How:
        1. Samples learning rate, weight decay, dropout rate, and Class-Balanced beta from prior distributions.
        2. Instantiates classification head, Class-Balanced Loss, and AdamW optimizer.
        3. Mounts an optional nested MLflow run under the active tuning experiment.
        4. Trains the head on cached embeddings, invoking Optuna's pruning callback at each epoch.
        5. Logs per-epoch trajectories and returns final validation Macro PR-AUC as the optimization target.

    Attributes:
        data: Pre-computed feature representations and ground-truth labels.
        num_classes: Total number of target classification categories.
        config: Tuning hyperparameters specifying epoch budget and batch size.
        mlflow_available: Flag indicating whether an active MLflow server is available.
        samples_per_class: Number of samples per class.
        feature_dim: Dimension of the feature vectors.
    """

    def __init__(
        self,
        data: EmbeddingSplit,
        num_classes: int,
        config: TuningConfig,
        mlflow_available: bool = False,
    ) -> None:
        """Initialize the hyperparameter optimization objective.

        Args:
            data: Pre-computed feature representations and ground-truth labels.
            num_classes: Total number of target classification categories.
            config: Tuning hyperparameters specifying epoch budget and batch size.
            mlflow_available: Flag indicating whether an active MLflow server is available.
        """
        self.data = data
        self.num_classes = num_classes
        self.config = config
        self.mlflow_available = mlflow_available
        self.samples_per_class = data.get_samples_per_class(num_classes)
        self.feature_dim = data.feature_dim

    def _sample_hyperparameters(self, trial: optuna.Trial) -> dict[str, Any]:
        """Sample regularised hyperparameters within configured bounds for the current Optuna trial.

        Why:
            Unbounded learning rates and weak L2 weight decay floors (`1e-6`) cause linear classification head weights to grow excessively (`||W|| >> 10`), producing saturated softmax probabilities on out-of-distribution specimens. Constraining sampling to `self.config`'s regularised domain preserves moderate logit scales.

        How:
            Queries Optuna TPE continuous/categorical samplers using bounds configured on `self.config`.

        Args:
            trial: Optuna trial instance.

        Returns:
            Dictionary containing sampled hyperparameters.
        """
        return {
            "learning_rate": trial.suggest_float("learning_rate", self.config.lr_min, self.config.lr_max, log=True),
            "weight_decay": trial.suggest_float(
                "weight_decay", self.config.weight_decay_min, self.config.weight_decay_max, log=True
            ),
            "dropout": trial.suggest_float("dropout", self.config.dropout_min, self.config.dropout_max),
            "cb_beta": trial.suggest_float("cb_beta", 0.99, 0.9999),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
            "noise_std": trial.suggest_float("noise_std", 0.0, 0.05),
        }

    def _construct_components(self, params: dict[str, Any]) -> TrialComponents:
        """Construct the classification head, loss criterion, and optimizer.

        Args:
            params: Hyperparameter configuration.

        Returns:
            TrialComponents containing the classification head, loss criterion, and optimizer.
        """
        lr = float(params.get("learning_rate", params.get("lr", 1e-3)))
        beta = float(params.get("cb_beta", params.get("beta", 0.9999)))
        dropout_p = float(params.get("dropout", 0.2))
        weight_decay = float(params.get("weight_decay", 1e-4))
        head = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(self.feature_dim, self.num_classes),
        )
        criterion = ClassBalancedLoss(samples_per_class=self.samples_per_class, beta=beta)
        optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        return TrialComponents(head=head, criterion=criterion, optimizer=optimizer)

    def _start_mlflow_trial(self, trial: optuna.Trial, params: dict[str, Any]) -> Any:
        """Initialize an optional nested MLflow run when `config.log_individual_trials` is enabled.

        Summary:
            Starts a nested MLflow run for an individual Optuna trial only when `mlflow_available` and `config.log_individual_trials` are both true.

        Why:
            Emitting synchronous per-trial HTTP RPCs across 30 trials against remote DagsHub tracking adds several minutes of network latency whilst cluttering experiments with intermediate runs. Defaulting `log_individual_trials=False` keeps trial persistence local to Optuna and uploads one consolidated `tuning_summary.json` artefact instead.

        How:
            Guards on `mlflow_available` and `config.log_individual_trials`, opens a nested run named `trial_NNN`, and logs trial parameters and pipeline tags.

        Args:
            trial: Optuna trial instance.
            params: Sampled hyperparameter mapping for the trial.

        Returns:
            Active MLflow run handle when created, otherwise `None`.
        """
        if not self.mlflow_available or not self.config.log_individual_trials:
            return None
        try:
            run = mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True)
            mlflow.log_params(params)
            mlflow.set_tag("optuna.trial_number", trial.number)
            mlflow.set_tag("pipeline.stage", "HyperparameterSearch")
            return run
        except Exception as err:
            logger.debug("Failed to start MLflow run: %s", err)
            return None

    def _log_trial_metrics(self, run: Any, history: dict[str, list[float]]) -> None:
        """Log training metrics for the completed trial to MLflow using batched API.

        Args:
            run: MLflow run object.
            history: Dictionary containing training history.
        """
        if run is None:
            return
        try:
            run_info = run.info if run is not None else None
            run_id = str(run_info.run_id) if run_info is not None and run_info.run_id is not None else None
            now_ms = int(time.time() * 1000)
            metrics: list[Metric] = []
            for ep, (t_loss, v_loss, v_acc, v_f1, v_pr) in enumerate(
                zip(
                    history.get("train_loss", []),
                    history.get("val_loss", []),
                    history.get("val_accuracy", []),
                    history.get("val_f1", []),
                    history.get("val_pr_auc", []),
                    strict=False,
                )
            ):
                metrics.extend(
                    [
                        Metric("train_loss", float(t_loss), now_ms, ep),
                        Metric("val_loss", float(v_loss), now_ms, ep),
                        Metric("val_accuracy", float(v_acc), now_ms, ep),
                        Metric("val_f1", float(v_f1), now_ms, ep),
                        Metric("val_pr_auc", float(v_pr), now_ms, ep),
                    ]
                )
            if metrics:
                if run_id:
                    client = MlflowClient()
                    client.log_batch(run_id=run_id, metrics=metrics)
                else:
                    for m in metrics:
                        mlflow.log_metric(m.key, m.value, step=m.step)
        except Exception as err:
            logger.debug("Failed to log trial metrics batch: %s", err)

    def __call__(self, trial: optuna.Trial) -> float:
        """Execute a single hyperparameter evaluation trial.

        Args:
            trial: Optuna trial instance.

        Returns:
            Best validation Macro PR-AUC achieved.

        Raises:
            optuna.TrialPruned: If trial performance is pruned.
        """
        params = self._sample_hyperparameters(trial)
        head, criterion, optimizer = self._construct_components(params)

        def pruner_callback(epoch: int, val_pr_auc: float) -> bool:
            """Pruner callback function.

            Args:
                epoch: Epoch number.
                val_pr_auc: Validation PR-AUC.

            Returns:
                True if training should be pruned, False otherwise.
            """
            trial.report(val_pr_auc, step=epoch)
            return trial.should_prune()

        active_run = self._start_mlflow_trial(trial, params)
        head_config = HeadTrainingConfig(
            epochs=self.config.epochs_per_trial,
            batch_size=int(params["batch_size"]),
            noise_std=float(params["noise_std"]),
            pruner_callback=pruner_callback,
        )

        try:
            history = train_head_on_cached_embeddings(
                head=head,
                data=self.data,
                optimizer=optimizer,
                criterion=criterion,
                config=head_config,
            )

            self._log_trial_metrics(active_run, history)

            if trial.should_prune():
                if active_run:
                    epochs_completed = len(history.get("val_pr_auc", []))
                    mlflow.set_tag("optuna.trial_state", "PRUNED")
                    mlflow.set_tag("optuna.pruned_at_epoch", str(epochs_completed))
                    mlflow.end_run(status="KILLED")
                    active_run = None
                raise optuna.TrialPruned()

            score_summary = _compute_calibrated_objective_score(history, self.config.val_loss_penalty)
            if active_run:
                try:
                    mlflow.set_tag("optuna.trial_state", "COMPLETE")
                    mlflow.log_metric("peak_val_pr_auc", score_summary.peak_val_pr_auc)
                    mlflow.log_metric("min_val_loss", score_summary.min_val_loss)
                except Exception as metric_err:
                    logger.debug("Failed to log peak_val_pr_auc metric: %s", metric_err)
            return score_summary.objective_score

        finally:
            if active_run is not None:
                try:
                    mlflow.end_run(status="FINISHED")
                except Exception as end_err:
                    logger.debug("Failed to close trial MLflow run cleanly: %s", end_err)


def _setup_mlflow(cfg: TuningConfig) -> bool:
    """Configure MLflow for hyperparameter tuning via DagsHub or an explicit environment override.

    Args:
        cfg: Tuning configuration.

    Returns:
        True if MLflow tracking is reachable and authenticated, False otherwise.
    """
    if mlflow.active_run() is not None:
        return True

    settings = get_settings()
    mlflow_cfg = settings.mlflow
    resolved_experiment = cfg.experiment_name or mlflow_cfg.experiment_name

    if cfg.tracking_uri is not None:
        resolved_uri = cfg.tracking_uri.strip()
        if not resolved_uri:
            return False
        if "dagshub.com" in resolved_uri and not ensure_dagshub_auth(resolved_uri):
            return False
    else:
        resolved_uri = resolve_reachable_tracking_uri(settings)

    if not resolved_uri:
        return False

    try:
        mlflow.set_tracking_uri(resolved_uri)
        mlflow.set_experiment(resolved_experiment)
        return True
    except Exception as exc:
        logger.warning("MLflow tracking setup failed or remote server unreachable: %s. Skipping HPO MLflow logs.", exc)
        return False


def _apply_git_lineage_tags() -> None:
    """Resolve and attach Git commit and branch tags to active MLflow run."""
    inject_lineage_tags()


def _export_tuning_summary_json(
    study: optuna.Study,
    reports_dir: Path,
    study_fingerprint: str | None = None,
) -> Path | None:
    """Export a compact JSON summary of completed and pruned Optuna trials for MLflow artifact upload.

    Summary:
        Writes study metadata, trial state counts, best parameters, and the top 5 completed trials into `reports/tuning_summary.json`.

    Why:
        Replaces dozens of synchronous per-trial remote DagsHub MLflow RPC calls with one consolidated artefact, preserving audit visibility without multiplying network latency.

    How:
        Filters `study.trials` by `TrialState`, extracts top 5 completed trials sorted by descending objective value, serialises deterministic indented JSON to disk, and logs warnings cleanly on failure.

    Args:
        study: Completed Optuna study object.
        reports_dir: Target directory for persisting `tuning_summary.json`.
        study_fingerprint: Optional multi-factor study fingerprint attached for lineage.

    Returns:
        Path to `tuning_summary.json` on success, or `None` if export fails.
    """
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
        pruned_count = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
        top_trials = [
            {
                "number": t.number,
                "value": round(float(t.value or 0.0), 6),
                "params": _normalize_trial_params(t.params),
            }
            for t in sorted(completed, key=lambda item: float(item.value or 0.0), reverse=True)[:5]
        ]
        has_best = bool(study.best_trials)
        payload = {
            "study_name": study.study_name,
            "study_fingerprint": study_fingerprint,
            "best_trial_number": study.best_trial.number if has_best else None,
            "best_value": round(float(study.best_value), 6) if has_best else None,
            "best_params": _normalize_trial_params(study.best_params) if has_best else {},
            "n_trials_total": len(study.trials),
            "n_trials_complete": len(completed),
            "n_trials_pruned": pruned_count,
            "top_trials": top_trials,
        }
        summary_path = reports_dir / "tuning_summary.json"
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Exported consolidated Optuna tuning summary to %s", summary_path)
        return summary_path
    except Exception as err:
        logger.warning("Could not export tuning summary JSON: %s", err)
        return None


def _attach_summary_artifact(summary_path: Path | None) -> None:
    """Upload the consolidated tuning summary JSON file to the active MLflow run when present."""
    if summary_path is not None and summary_path.is_file():
        mlflow.log_artifact(str(summary_path))


def _record_best_run_body(best_value: float, study: optuna.Study | None, summary_path: Path | None) -> None:
    """Record best Optuna metric, algorithm tag, summary artefact, and diagnostic plots into the active MLflow run."""
    mlflow.log_metric("best_val_pr_auc", best_value)
    mlflow.set_tag("optuna.optimization_algorithm", "TPE+ASHA")
    if study is not None:
        has_best = bool(study.best_trials)
        mlflow.set_tag("optuna.best_trial_number", str(study.best_trial.number) if has_best else "0")
    else:
        mlflow.set_tag("optuna.best_trial_number", "0")
    _attach_summary_artifact(summary_path)
    log_optuna_diagnostic_plots(study)


def _log_best_run(
    best_params: dict[str, Any],
    best_value: float,
    active: bool,
    study: optuna.Study | None = None,
    *,
    summary_path: Path | None = None,
) -> None:
    """Log the best overall Optuna configuration, summary artefact, and diagnostic plots to MLflow.

    Summary:
        Records consolidated Optuna study results, best hyperparameters, `tuning_summary.json`, and diagnostic visualisations once per study.

    Why:
        Consolidating study logging into a single parent or summary run preserves full lineage whilst eliminating 150+ synchronous per-trial HTTP requests during remote DagsHub tuning.

    How:
        Delegates metric, artefact, and plot logging via `_record_best_run_body` directly into any active MLflow run, or opens a dedicated `optuna_best_model` run when no parent run is active.

    Args:
        best_params: Best hyperparameter configuration.
        best_value: Best objective score achieved.
        active: Whether MLflow tracking is reachable and configured.
        study: Optional Optuna study instance for logging optimization plots.
        summary_path: Optional path to consolidated `tuning_summary.json` artefact.
    """
    if not active:
        return
    try:
        if mlflow.active_run():
            _record_best_run_body(best_value, study, summary_path)
            return
        with mlflow.start_run(run_name="optuna_best_model"):
            mlflow.log_params(best_params)
            mlflow.set_tag("pipeline.stage", "Phase1_Step3_Tuning")
            dvc_hash = get_dvc_dataset_hash()
            if dvc_hash:
                mlflow.log_param("dvc_dataset_hash", dvc_hash)
            _apply_git_lineage_tags()
            _record_best_run_body(best_value, study, summary_path)
    except Exception as err:
        logger.debug("Failed to log best run to MLflow: %s", err)


def _resolve_optuna_storage(storage_uri: str | None) -> str | None:
    """Resolve and configure Optuna storage backend with SQLite WAL mode.

    Why:
        Concurrent access between ephemeral Jenkins training pods and the Optuna
        dashboard on SQLite requires Write-Ahead Logging (WAL) to prevent database
        locks and corruption. Pre-initializing the SQLite database with WAL mode and
        normal synchronization enables high-throughput concurrent reads and writes.

    How:
        1. Returns None if storage_uri is None, empty, or "memory".
        2. If starting with "sqlite:///", extracts the filesystem path and creates
           parent directories.
        3. Opens an SQLite connection with 30s timeout and executes WAL PRAGMAs.
        4. Returns the storage URI string ready for Optuna study creation.

    Complexity:
        - time complexity: O(1) file metadata check and database PRAGMA execution.
        - space complexity: O(1) in-memory connection handle.

    Args:
        storage_uri: Target database URI or None.

    Returns:
        Configured database URI or None for in-memory studies.
    """
    if not storage_uri or storage_uri == "memory":
        return None
    if storage_uri.startswith("sqlite:///"):
        db_path = storage_uri[len("sqlite:///") :]
        target_path = Path(db_path).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target_path), timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        finally:
            conn.close()
        return storage_uri
    return storage_uri


def _normalize_trial_params(params: dict[str, Any]) -> dict[str, Any]:
    """Normalize hyperparameter keys to canonical learning_rate and cb_beta.

    Args:
        params: Raw parameter mapping from Optuna trial.

    Returns:
        Dictionary with standardized parameter names and float/int types.
    """
    lr_val = float(params.get("learning_rate", params.get("lr", 1e-3)))
    beta_val = float(params.get("cb_beta", params.get("beta", 0.9999)))
    return {
        "learning_rate": lr_val,
        "weight_decay": float(params.get("weight_decay", 1e-4)),
        "dropout": float(params.get("dropout", 0.2)),
        "cb_beta": beta_val,
        "noise_std": float(params.get("noise_std", 0.01)),
        "batch_size": int(params.get("batch_size", 32)),
    }


def _export_trials_history(study: optuna.Study, reports_dir: Path) -> None:
    """Export Optuna trials dataframe to Parquet report.

    Args:
        study: Completed Optuna study instance.
        reports_dir: Target directory for persisted reports.
    """
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
        trials_df = study.trials_dataframe()
        parquet_path = reports_dir / "tuning_trials.parquet"
        trials_df.to_parquet(parquet_path, index=False)
        logger.info("Exported Optuna trials history to %s", parquet_path)
    except Exception as err:
        logger.warning("Could not export trials dataframe to parquet: %s", err)


def _persist_best_params(
    study: optuna.Study,
    extractor: str,
    checkpoint_dir: Path,
) -> Path | None:
    """Persist best trial hyperparameters to YAML keyed by extractor.

    Args:
        study: Completed Optuna study instance.
        extractor: Vision backbone extractor identifier.
        checkpoint_dir: Target directory for checkpoint persistence.

    Returns:
        Path to best_params.yaml on success, or None on failure.
    """
    if len(study.trials) == 0:
        return None
    try:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_params_yaml = checkpoint_dir / "best_params.yaml"

        existing_data: dict[str, Any] = {}
        if best_params_yaml.is_file():
            try:
                with best_params_yaml.open("r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f)
                    if isinstance(loaded, dict):
                        existing_data = loaded
            except Exception as read_err:
                logger.warning("Could not parse existing best_params.yaml: %s", read_err)

        normalized_best = _normalize_trial_params(study.best_params)
        best_val = float(study.best_value) if study.best_trials else 0.0

        existing_data[extractor] = {
            "best_params": normalized_best,
            "best_val_pr_auc": round(best_val, 6),
            "n_trials": len(study.trials),
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "dvc_dataset_hash": get_dvc_dataset_hash(),
        }

        with best_params_yaml.open("w", encoding="utf-8") as f:
            yaml.safe_dump(existing_data, f, sort_keys=False)
        logger.info("Saved best hyperparameters for '%s' to %s", extractor, best_params_yaml)
        return best_params_yaml
    except Exception as err:
        logger.warning("Failed to persist best params for '%s': %s", extractor, err)
        return None


def _run_optuna_study_in_mlflow(
    study: optuna.Study,
    objective: HyperparameterObjective,
    study_name: str,
    *,
    reports_dir: Path | None = None,
    study_fingerprint: str | None = None,
) -> bool:
    """Execute Optuna optimisation under a parent MLflow run when MLflow is active outside an existing run.

    Summary:
        Runs `study.optimize(...)`, opening a wrapping `optuna_study_<name>` MLflow run when no parent run is active, and exports `tuning_summary.json` for consolidated artefact upload.

    Why:
        Ensures CLI invocations outside Stage 4 `train` still capture study summary artefacts and best hyperparameters inside a single parent MLflow run without per-trial RPC bursts.

    How:
        Checks `objective.mlflow_available` and `mlflow.active_run()`, runs `study.optimize`, exports `tuning_summary.json` via `_export_tuning_summary_json`, and invokes `_log_best_run` inside any opened run context.

    Args:
        study: Configured Optuna study instance.
        objective: Callable `HyperparameterObjective` evaluating candidate configurations.
        study_name: Resolved study identifier.
        reports_dir: Destination directory for consolidated `tuning_summary.json`.
        study_fingerprint: Multi-factor fingerprint attached to the summary JSON.

    Returns:
        `True` when `_run_optuna_study_in_mlflow` opened a parent run and logged `_log_best_run`, `False` otherwise.
    """
    started_study_parent = objective.mlflow_available and mlflow.active_run() is None
    if not started_study_parent:
        study.optimize(objective, n_trials=objective.config.n_trials)
        return False
    summary_path: Path | None = None
    with mlflow.start_run(run_name=f"optuna_study_{study_name}"):
        study.optimize(objective, n_trials=objective.config.n_trials)
        if reports_dir is not None:
            summary_path = _export_tuning_summary_json(study, reports_dir, study_fingerprint=study_fingerprint)
        try:
            mlflow.log_params(study.best_params)
            _apply_git_lineage_tags()
            if study_fingerprint:
                mlflow.set_tag("optuna.study_fingerprint", study_fingerprint)
            dvc_hash = get_dvc_dataset_hash()
            if dvc_hash:
                mlflow.log_param("dvc_dataset_hash", dvc_hash)
        except Exception as log_err:
            logger.warning("Failed to record parent study metadata in MLflow: %s", log_err)
        _log_best_run(
            study.best_params,
            study.best_value,
            objective.mlflow_available,
            study=study,
            summary_path=summary_path,
        )
    return True


def _with_legacy_param_aliases(raw_params: dict[str, Any]) -> dict[str, Any]:
    """Copy Optuna best_params with legacy `lr` and `beta` aliases populated alongside canonical keys."""
    best_params = dict(raw_params)
    if "learning_rate" in best_params and "lr" not in best_params:
        best_params["lr"] = best_params["learning_rate"]
    if "cb_beta" in best_params and "beta" not in best_params:
        best_params["beta"] = best_params["cb_beta"]
    return best_params


def tune_hyperparameters(
    data: EmbeddingSplit,
    num_classes: int,
    config: TuningConfig | None = None,
    *,
    checkpoint_dir: Path | str = "models/checkpoints",
    reports_dir: Path | str = "reports",
) -> TuningResult:
    r"""Automate Bayesian hyperparameter tuning using Optuna with ASHA pruning and MLflow tracking.

    Summary:
        Executes fingerprint-isolated Optuna Bayesian optimisation on cached embeddings, exports consolidated summary artefacts, and persists optimal hyperparameters for Stage 4 head training.

    Why:
        Fine-tuning hyperparameters (learning rate, weight decay, dropout, and Class-Balanced Loss $\beta$) interactively or via ad-hoc heuristics leads to suboptimal convergence and poor generalisation on long-tailed biological distributions. Isolating study names by a multi-factor hash of dataset, backbone, head topology, loss config, and search space prevents TPE contamination across evolving datasets.

    How:
        1. Configures MLflow tracking reachability and multi-factor study fingerprint via `compute_optuna_study_fingerprint`.
        2. Configures `TPESampler` with deterministic PRNG seed and `SuccessiveHalvingPruner` with `min_resource` and `reduction_factor`.
        3. Runs `study.optimize` via `_run_optuna_study_in_mlflow` without per-trial DagsHub HTTP bursts unless opted in.
        4. Persists `best_params.yaml`, `tuning_trials.parquet`, and `tuning_summary.json`, and logs consolidated results to MLflow.

    Args:
        data: Pre-computed feature representations and labels.
        num_classes: Total number of target species or taxa categories.
        config: Tuning configuration controlling trials, epochs, batch size, seed, and MLflow.
        checkpoint_dir: Destination directory for best_params.yaml persistence.
        reports_dir: Destination directory for tuning_trials.parquet and tuning_summary.json export.

    Returns:
        TuningResult `(best_params, study)` of the best configuration and the Optuna study.
    """
    cfg = config or TuningConfig()
    settings = get_settings()
    mlflow_available = _setup_mlflow(cfg)

    storage_uri = _resolve_optuna_storage(cfg.storage_url or settings.optuna.optuna_storage_uri)
    study_prefix = settings.optuna.optuna_study_prefix
    fingerprint = compute_optuna_study_fingerprint(data, num_classes, cfg)
    study_name = cfg.study_name or f"{study_prefix}_{cfg.extractor_name}_{fingerprint}"

    if cfg.reset_study and storage_uri:
        try:
            optuna.delete_study(study_name=study_name, storage=storage_uri)
            logger.info("Deleted prior Optuna study '%s' to reset Bayesian history.", study_name)
        except KeyError:
            logger.debug("No existing Optuna study '%s' to reset in storage.", study_name)
        except Exception as del_err:
            logger.warning("Failed to delete prior Optuna study '%s': %s", study_name, del_err)

    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = optuna.pruners.SuccessiveHalvingPruner(
        min_resource=cfg.min_resource,
        reduction_factor=cfg.reduction_factor,
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_uri,
        load_if_exists=not cfg.reset_study,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )
    study.set_user_attr("study_fingerprint", fingerprint)
    study.set_user_attr("extractor", cfg.extractor_name)

    objective = HyperparameterObjective(
        data=data,
        num_classes=num_classes,
        config=cfg,
        mlflow_available=mlflow_available,
    )

    reports_path = Path(reports_dir)
    logged_in_parent = _run_optuna_study_in_mlflow(
        study,
        objective,
        study_name,
        reports_dir=reports_path,
        study_fingerprint=fingerprint,
    )

    best_params = _with_legacy_param_aliases(study.best_params)

    logger.info("Hyperparameter search complete. Best parameters: %s, Best value: %.4f", best_params, study.best_value)

    _persist_best_params(study, cfg.extractor_name, Path(checkpoint_dir))
    _export_trials_history(study, reports_path)

    if not logged_in_parent:
        summary_path = _export_tuning_summary_json(study, reports_path, study_fingerprint=fingerprint)
        _log_best_run(best_params, study.best_value, mlflow_available, study=study, summary_path=summary_path)
    return TuningResult(best_params=best_params, study=study)
