"""Names shared by the stacked-split modules; importing this module does not import pandas."""

from __future__ import annotations

#: The two splits: ``clan`` applies the sequence, family and clan rules; ``motif`` adds the motif holdout.
LEVELS = ("clan", "motif")
#: Embedding "dataset" name of the pooled sequences (``<model>_Pooled.h5``).
POOLED_DATASET = "Pooled"
#: Released Folding tables of the pool; a sequence is keyed ``<table>__<id>``.
FOLDING_TABLES = ("ArchiveII", "bpRNA", "PDB-RNA")
#: Partition names in the split table.
PARTITIONS = {"train_set": "train", "valid_set": "valid", "test_set": "test", "dropped": "dropped"}
#: Levels with their own components (``motif`` reuses ``clan``).
COMPONENT_LEVELS = ("clan",)
#: Leakage yardstick of the recorded summary and its column.
LEAKAGE_COLUMNS = {
    "mmseqs": "mmseqs_hit",
    "blast": "blast_hit",
    "family": "family_in_train",
    "clan": "clan_in_train",
    "motif": "unseen_motif",
    "motif_all": "all_motifs_unseen",
}
