"""Phase 3 deterministic evaluation engine and leak-free dataset utilities."""

from genesis.evaluation.datasets import (
    DataLeakageError,
    DatasetSplit,
    DatasetStats,
    assert_no_data_leakage,
    build_compositional_stories_split,
    compute_dataset_statistics,
    deduplicate_documents,
    encode_split_documents,
    sha256_ids,
    sha256_text,
    split_documents,
)
from genesis.evaluation.evaluator import (
    EvaluationReport,
    SplitEvalResult,
    analyze_sequence_lengths,
    evaluate_documents,
    evaluate_model_on_split,
    evaluate_token_stream,
)
from genesis.evaluation.experiments import (
    GeneralizationConfig,
    GeneralizationResult,
    run_controlled_generalization_suite,
    run_generalization_experiment,
)
from genesis.evaluation.metrics import (
    cross_entropy_from_logits,
    cross_entropy_stats,
    perplexity_from_loss,
    token_accuracy,
    top_k_accuracy,
)
from genesis.evaluation.registry import ExperimentRecord, ExperimentRegistry

__all__ = [
    "DataLeakageError",
    "DatasetSplit",
    "DatasetStats",
    "EvaluationReport",
    "ExperimentRecord",
    "ExperimentRegistry",
    "GeneralizationConfig",
    "GeneralizationResult",
    "SplitEvalResult",
    "analyze_sequence_lengths",
    "assert_no_data_leakage",
    "build_compositional_stories_split",
    "compute_dataset_statistics",
    "cross_entropy_from_logits",
    "cross_entropy_stats",
    "deduplicate_documents",
    "encode_split_documents",
    "evaluate_documents",
    "evaluate_model_on_split",
    "evaluate_token_stream",
    "perplexity_from_loss",
    "run_controlled_generalization_suite",
    "run_generalization_experiment",
    "sha256_ids",
    "sha256_text",
    "split_documents",
    "token_accuracy",
    "top_k_accuracy",
]
