"""The 31 task files of the cached path: sources, targets, trainers and the released partitions.

A task index (``TASKS[i]``) names one official data file, how its label is encoded and the head's output
width; ``TRAINERS[i]`` is the corrected RNA-Scope trainer that runs it. Row order, labels and split
membership are the released ones; nothing here reads a model.
"""

from __future__ import annotations

from typing import Any

CONTEXT = 1022
"""RNA-Scope crops every input to its first 1,022 nucleotides (or to a shorter model context)."""

EPOCHS = 400
"""The released epoch limit of every trainer; early stopping usually ends training sooner."""

BINARY_BINDING = (
    "AKAP1_HepG2",
    "BCLAF1_HepG2",
    "DDX24_K562",
    "DDX3X_HepG2",
    "DDX3X_K562",
    "FAM120A_K562",
    "G3BP1_HepG2",
    "GRWD1_HepG2",
    "IGF2BP1_K562",
    "LARP4_HepG2",
    "LIN28B_K562",
    "PABPC4_K562",
    "PPIG_HepG2",
    "PUM2_K562",
    "RBM15_K562",
    "RPS3_HepG2",
    "SND1_HepG2",
    "UCHL5_K562",
    "UPF1_HepG2",
    "UPF1_K562",
    "YBX3_K562",
    "ZNF622_K562",
)

TASKS: tuple[tuple[str, str, int], ...] = (
    ("mrna_subcellular_localization/mRNA-Subcellular.json", "multilabel", 6),
    ("ncrna_category_classification/ncRNA-Category-Classification.json", "category", 13),
    ("binding_affinity/Binding-Affinity-GFP.json", "affinity", 1),
    ("binding_affinity/Binding-Affinity-NELF.json", "affinity", 1),
    ("ncrna_miRNA_subcelluar_localization/microRNA-Subcellular.json", "mirna", 4),
    ("ncrna_grna_efficiency/gRNA-Efficiency.json", "grna", 1),
    ("premrna_polyadenylation_signal/Polyadenylation-Signal.json", "pas", 2),
    ("premrna_splicing_event/Splicing-Event.json", "splicing", 4),
    ("mrna_coding_potential/Coding-Potential.json", "coding", 2),
)
TASKS += tuple((f"binary_binding/Binary-Binding-RBP-{name}.json", "binary", 2) for name in BINARY_BINDING)
"""Relative source file, target encoding and output width of each task index."""

TRAINERS: tuple[tuple[str, str], ...] = (
    ("function_mrna_subcellular_localization", "training_mrna_subcellular_localization"),
    ("function_ncrna_category_calssification", "training_ncrna_category"),
    ("interaction_binding_affinity", "training_binding_affinity"),
    ("interaction_binding_affinity", "training_binding_affinity"),
    ("function_ncrna_microRNA_subcellular_localization", "training_ncrna_macrorna_subcellular_localization"),
    ("function_ncrna_grna_efficiency", "training_ncrna_grna"),
    ("function_premrna_pas", "training_premrna_pas"),
    ("function_premrna_splicing_event", "training_premrna_splicing_event"),
    ("function_mrna_coding_potential", "training_mrna_coding_potential"),
)
TRAINERS += (("interaction_binary_binding", "training_binary_binding"),) * len(BINARY_BINDING)
"""Upstream config name and trainer function of each task index."""

CLASSIFICATION_KINDS = {"category", "pas", "splicing", "coding", "binary"}
SPECIES = {
    "pas": ("human", "bl_mouse", "sp_mouse"),
    "splicing": ("human", "ara", "rice"),
    "coding": ("human", "Mouse", "Zebrafish", "Fruit_fly", "S.cerevisiae"),
}
LOG_SPECIES = {
    "pas": {"human": "Homo", "bl_mouse": "mousebl", "sp_mouse": "mousesp"},
    # Released log labels are swapped; exported subsets retain the actual source species.
    "splicing": {"human": "Homo", "ara": "oryza", "rice": "arabidopsis"},
    "coding": {
        "human": "human",
        "Mouse": "mouse",
        "Zebrafish": "zebrafish",
        "Fruit_fly": "fruitfly",
        "S.cerevisiae": "s.cerevisiae",
    },
}
GRNA_TESTS = ("Koike-Yusa", "Labuhn", "Shalem", "Xi Xiang", "Gagnon")


def sequence_text(row: dict[str, Any], maximum: int) -> str:
    """Apply the task prefix limit without changing records or labels."""
    return str(row["sequence"]).upper().replace("T", "U")[:maximum]


def target(row: dict[str, Any], kind: str) -> int | float | list[float]:
    """Match the released loaders, including regression target rounding."""
    if kind in CLASSIFICATION_KINDS:
        key = {
            "category": "label_id",
            "pas": "label_int",
            "splicing": "type_label",
            "coding": "type_id",
            "binary": "label",
        }[kind]
        return int(row[key])
    if kind == "multilabel":
        return [float(bit) for bit in row["label"]]
    if kind == "mirna":
        names = set(row["category"].split("-"))
        return [float(name in names) for name in ("Nucleus", "Cytoplasm", "Exosome", "Microvesicle")]
    return round(float(row["log2_effect" if kind == "affinity" else "score"]), 2)


def evaluation_groups(rows: list[dict[str, Any]], kind: str) -> list[tuple[str, str | None, list[int]]]:
    """Keep released partitions, with the otherwise omitted Shkumatava cohort separate."""
    if kind in SPECIES:
        validation_split = "vali" if kind == "coding" else "validation"
        species_groups: list[tuple[str, str | None, list[int]]] = [
            (
                "validation",
                None,
                [i for i, r in enumerate(rows) if r["split"] == validation_split and r["species"] == "human"],
            )
        ]
        species_groups.extend(
            ("test", name, [i for i, r in enumerate(rows) if r["split"] == "test" and r["species"] == name])
            for name in SPECIES[kind]
        )
        if any(not indices for _, _, indices in species_groups):
            raise ValueError("Missing species partition")
        return species_groups
    groups: list[tuple[str, str | None, list[int]]] = [
        ("validation", None, [i for i, r in enumerate(rows) if r["split"] == "validation"])
    ]
    if kind == "grna":
        for name in (*GRNA_TESTS, "Shkumatava"):
            indices = [i for i, r in enumerate(rows) if r["dataset"] == name]
            if any(rows[i]["split"] != "test" for i in indices):
                raise ValueError("gRNA held-out cohort includes training/validation records")
            groups.append(("test", name, indices))
    else:
        groups.append(("test", None, [i for i, r in enumerate(rows) if r["split"] == "test"]))
    if any(not indices for _, _, indices in groups):
        raise ValueError("Missing evaluation partition")
    return groups


def training_indices(rows: list[dict[str, Any]], kind: str) -> list[int]:
    """Released training rows (human only for the species tasks)."""
    return [i for i, r in enumerate(rows) if r["split"] == "train" and (kind not in SPECIES or r["species"] == "human")]


def validation_indices(rows: list[dict[str, Any]], kind: str) -> list[int]:
    """Released validation rows (human only for the species tasks; coding potential calls them ``vali``)."""
    split = "vali" if kind == "coding" else "validation"
    return [i for i, r in enumerate(rows) if r["split"] == split and (kind not in SPECIES or r["species"] == "human")]
