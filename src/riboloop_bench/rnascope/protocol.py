"""Corrected RNA-Scope validation objectives used for checkpoint selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ValidationObjective:
    """One trainer's early-stopping and best-checkpoint objective."""

    metric: str
    mode: Literal["max", "min"]


_OBJECTIVES = {
    "training_mrna_coding_potential": ValidationObjective("accuracy", "max"),
    "training_mrna_ribosome_loading": ValidationObjective("r2", "max"),
    "training_mrna_subcellular_localization": ValidationObjective("f1", "max"),
    "training_ncrna_category": ValidationObjective("accuracy", "max"),
    "training_ncrna_grna": ValidationObjective("spearman", "max"),
    "training_ncrna_macrorna_subcellular_localization": ValidationObjective("subset_accuracy", "max"),
    "training_premrna_pas": ValidationObjective("accuracy", "max"),
    "training_premrna_splicing_event": ValidationObjective("f1", "max"),
    "training_premrna_splicing_site": ValidationObjective("accuracy", "max"),
    "training_binary_binding": ValidationObjective("f1", "max"),
    "training_binding_affinity": ValidationObjective("spearman", "max"),
    "training_systematic_binding": ValidationObjective("f1", "max"),
    "training_chemical_reactivity": ValidationObjective("mae", "min"),
    "training_contact_map": ValidationObjective("short_l5", "max"),
    "training_structure_second_structe": ValidationObjective("f1", "max"),
}


def validation_objective(training_function: str) -> ValidationObjective:
    """Return the released trainer's declared validation objective."""
    try:
        return _OBJECTIVES[training_function]
    except KeyError as error:
        raise ValueError(f"No validation objective is registered for {training_function}") from error
