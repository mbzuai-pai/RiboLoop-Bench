"""Cache dispatch and released metric conventions must survive the optimized path."""

import numpy as np
import pytest
import torch

from riboloop_bench.rnascope.cached_training import check_logged_value
from riboloop_bench.rnascope.metrics import prediction_metrics
from riboloop_bench.rnascope.models.pooled import PooledAdapter
from riboloop_bench.rnascope.results.parser import parse_upstream_log
from riboloop_bench.rnascope.tasks import LOG_SPECIES, evaluation_groups


def test_cached_adapter_preserves_duplicates_and_normalizes_thymine() -> None:
    vectors = torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
    adapter = PooledAdapter(["AU", "CG", "AU"], vectors, 2)
    ids, mask = adapter.tokenize_batch(["at", "CG", "AU"], 2)
    assert ids.tolist() == [[0], [1], [0]]
    assert mask.tolist() == [[1], [1], [1]]
    torch.testing.assert_close(adapter(ids).squeeze(1), vectors)
    assert list(adapter.parameters()) == []
    with pytest.raises(KeyError):
        adapter.tokenize_batch(["GG"], 2)
    with pytest.raises(ValueError, match="inconsistent"):
        PooledAdapter(["AU", "AU"], vectors[:2], 2)


def test_mirna_preserves_released_logit_threshold() -> None:
    logits = np.array([[0.2, 0.6, 0.5, -0.2], [0.8, -0.2, 0.9, 0.1]])
    truth = np.array([[0, 1, 0, 0], [1, 0, 1, 0]])
    result = prediction_metrics("mirna", truth, logits)
    assert result == {"subset_accuracy": 1.0, "hamming_loss": 0.0}


def test_metrics_retain_direction_and_task_semantics() -> None:
    assert prediction_metrics("affinity", np.array([1, 2, 3]), np.array([3, 2, 1]))["spearman"] == -1
    assert prediction_metrics("category", np.array([0, 1]), np.array([[1.0, 0.0], [0.0, 1.0]]))["accuracy"] == 1
    truth = np.array([[0, 1], [1, 0]])
    assert prediction_metrics("multilabel", truth, truth)["f1"] == 1


def test_grna_extra_test_is_separate_and_has_no_train_leakage() -> None:
    names = ["Koike-Yusa", "Labuhn", "Shalem", "Xi Xiang", "Gagnon", "Shkumatava"]
    rows = [{"split": "validation", "dataset": "train-cohort"}]
    rows += [{"split": "test", "dataset": name} for name in names]
    groups = evaluation_groups(rows, "grna")
    assert groups[-1] == ("test", "Shkumatava", [6])
    rows[-1]["split"] = "train"
    with pytest.raises(ValueError, match="held-out"):
        evaluation_groups(rows, "grna")


def test_grna_space_in_cohort_name_matches_existing_log_normalization() -> None:
    rows = parse_upstream_log("epoch: 1\ntest_spearman_corr (Xi Xiang): 0.4428")
    check_logged_value(rows, "test", "Xi Xiang", "spearman", 0.4428062)
    with pytest.raises(ValueError, match="log mismatch"):
        check_logged_value(rows, "test", "Xi Xiang", "spearman", 0.7)
    with pytest.raises(ValueError, match="log mismatch"):
        check_logged_value(rows, "test", "Gagnon", "spearman", 0.4428)


@pytest.mark.parametrize(
    "kind,names",
    [
        ("pas", ["human", "bl_mouse", "sp_mouse"]),
        ("splicing", ["human", "ara", "rice"]),
        ("coding", ["human", "Mouse", "Zebrafish", "Fruit_fly", "S.cerevisiae"]),
    ],
)
def test_species_partitions_preserve_validation_alias_and_exclude_test_small(kind, names):
    validation = "vali" if kind == "coding" else "validation"
    rows = [{"split": validation, "species": "human"}, {"split": "train", "species": "human"}]
    rows += [{"split": "test", "species": name} for name in names]
    rows += [{"split": "test_small", "species": "human"}, {"split": validation, "species": names[1]}]
    groups = evaluation_groups(rows, kind)
    assert groups[0] == ("validation", None, [0])
    assert groups[1:] == [("test", name, [i + 2]) for i, name in enumerate(names)]
    assert prediction_metrics(kind, np.array([0, 1]), np.array([[1.0, 0.0], [0.0, 1.0]]))["accuracy"] == 1


def test_splicing_log_aliases_follow_the_loader_not_the_mislabeled_log():
    rows = parse_upstream_log("epoch: 1\narabidopsis_Test Precision: 0.0625\noryza_Test Precision: 0.0312")
    check_logged_value(rows, "test", LOG_SPECIES["splicing"]["rice"], "precision", 0.0625)
    check_logged_value(rows, "test", LOG_SPECIES["splicing"]["ara"], "precision", 0.03125)


def test_binary_binding_uses_argmax_and_macro_f1():
    truth = np.array([0, 0, 0, 1])
    logits = np.array([[1.0, 0.0]] * 4)
    result = prediction_metrics("binary", truth, logits)
    assert result["accuracy"] == 0.75
    assert result["f1"] == pytest.approx(3 / 7)


def test_binary_binding_catalog_keeps_all_22_tasks_and_released_objective():
    from riboloop_bench.rnascope.protocol import validation_objective
    from riboloop_bench.rnascope.tasks import TASKS, TRAINERS, target

    tasks = TASKS[9:]
    assert len(tasks) == len(set(path for path, _, _ in tasks)) == 22
    assert all(kind == "binary" and width == 2 for _, kind, width in tasks)
    assert target({"label": "1"}, "binary") == 1
    assert target({"label": "0"}, "binary") == 0
    for config, trainer in TRAINERS[9:]:
        assert config == "interaction_binary_binding"
        objective = validation_objective(trainer)
        assert (objective.metric, objective.mode) == ("f1", "max")
