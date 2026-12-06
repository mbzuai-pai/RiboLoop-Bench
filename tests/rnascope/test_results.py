from __future__ import annotations

from riboloop_bench.rnascope.results.parser import (
    final_metrics,
    has_test_metrics,
    metrics_for_epoch,
    parse_upstream_log,
)


def test_parser_selects_last_upstream_test_metric() -> None:
    log = """
2026-01-01 - INFO - epoch: 0, training_step: 1, loss: 0.9
2026-01-01 - INFO - eval_shortL5: 0.1, eval_longL5: 0.2
2026-01-01 - INFO - test_shortL5: 0.3, test_longL5: 0.4
2026-01-01 - INFO - epoch: 1, training_step: 1, loss: 0.8
2026-01-01 - INFO - eval_shortL5: 0.2, eval_longL5: 0.3
2026-01-01 - INFO - test_shortL5: 0.5, test_longL5: 0.6
"""
    metrics = final_metrics(parse_upstream_log(log))
    values = {(item["split"], item["metric"]): item["value"] for item in metrics}
    assert values[("test", "short_l5")] == 0.5
    assert values[("test", "long_l5")] == 0.6
    assert values[("validation", "short_l5")] == 0.2


def test_parser_selects_test_metrics_from_best_checkpoint_epoch() -> None:
    log = """
epoch: 0
eval_shortL5: 0.4, eval_longL5: 0.2
test_shortL5: 0.6, test_longL5: 0.5
epoch: 1
eval_shortL5: 0.3, eval_longL5: 0.4
test_shortL5: 0.2, test_longL5: 0.1
"""
    metrics = metrics_for_epoch(parse_upstream_log(log), 0)
    values = {(item["split"], item["metric"]): item["value"] for item in metrics}
    assert values[("validation", "short_l5")] == 0.4
    assert values[("test", "short_l5")] == 0.6
    assert values[("test", "long_l5")] == 0.5


def test_parser_inherits_split_and_subset_for_bare_metrics_on_same_line() -> None:
    log = """
2026-01-01 - INFO - Eval Accuracy: 0.71, Precision: 0.72, Recall: 0.73, F1: 0.74
2026-01-01 - INFO - human_Test Accuracy: 0.81, Precision: 0.82, Recall: 0.83, F1: 0.84
2026-01-01 - INFO - Test_hamming_lossPrecision: 0.12, TestEval_subset_accuracy: 0.34
"""
    metrics = final_metrics(parse_upstream_log(log))
    values = {(item["split"], item["subset"], item["metric"]): item["value"] for item in metrics}
    assert values[("validation", None, "precision")] == 0.72
    assert values[("validation", None, "f1")] == 0.74
    assert values[("test", "human", "accuracy")] == 0.81
    assert values[("test", "human", "precision")] == 0.82
    assert values[("test", "human", "f1")] == 0.84
    assert values[("test", None, "hamming_loss")] == 0.12
    assert values[("test", None, "subset_accuracy")] == 0.34


def test_secondary_structure_family_splits_are_official_test_metrics() -> None:
    log = """
epoch: 14
eval_recall: 0.80, eval_precision: 0.81, eval_f1: 0.82
Intra-Family_recall: 0.83, Intra-Family_precision: 0.84, Intra-Family_f1: 0.85
Inter-Family_recall: 0.63, Inter-Family_precision: 0.64, Inter-Family_f1: 0.65
"""
    metrics = metrics_for_epoch(parse_upstream_log(log), 14)
    splits = {str(item["split"]) for item in metrics}
    assert splits == {"validation", "intra-family-test", "inter-family-test"}
    assert has_test_metrics(metrics)
