"""VertMito track: 12S rRNA and 18 tRNAs from RefSeq vertebrate mitogenomes, one ortholog per gene per species.

Orthology is unambiguous (single-copy organelle genes, one annotation pipeline), which removes the two confounds
of lncRNA panels: non-orthologous sequences and species-specific annotation sources.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from riboloop_bench.phylobench.taxonomy import RANKS, Taxonomy, internal_nodes, lineage_table, timetree_pairwise

# tRNA-Leu and tRNA-Ser have two copies whose anticodon RefSeq rarely annotates; they are left out.
TRNAS = tuple(
    f"tRNA-{a}"
    for a in [
        "Ala",
        "Arg",
        "Asn",
        "Asp",
        "Cys",
        "Gln",
        "Glu",
        "Gly",
        "His",
        "Ile",
        "Lys",
        "Met",
        "Phe",
        "Pro",
        "Thr",
        "Trp",
        "Tyr",
        "Val",
    ]
)
FAMILIES = ("12S-rRNA", *TRNAS)
LENGTHS = {"12S-rRNA": (600, 1000), **{family: (55, 100) for family in TRNAS}}
# Display groups (figure colours), tested in this order against lineage names.
GROUPS = (
    ("Mammals", "Mammalia"),
    ("Birds", "Aves"),
    ("Crocodilians", "Crocodylia"),
    ("Turtles", "Testudines"),
    ("Lizards & snakes", "Lepidosauria"),
    ("Amphibians", "Amphibia"),
    ("Lobe-finned fishes", "Dipnomorpha"),
    ("Lobe-finned fishes", "Coelacanthimorpha"),
    ("Ray-finned fishes", "Actinopterygii"),
    ("Cartilaginous fishes", "Chondrichthyes"),
    ("Jawless fishes", "Cyclostomata"),
)


def display_group(names: list[str]) -> str:
    present = set(names)
    return next((group for group, clade in GROUPS if clade in present), "Other")


def qc_genes(genes: pd.DataFrame) -> pd.DataFrame:
    genes = genes[genes.family.isin(FAMILIES)].copy()
    genes["exclusion"] = ""
    low = genes.family.map(lambda f: LENGTHS[f][0])
    high = genes.family.map(lambda f: LENGTHS[f][1])
    genes.loc[genes.copies > 1, "exclusion"] = "multiple_annotations"
    genes.loc[(genes.exclusion == "") & ~genes.length.between(low, high), "exclusion"] = "length_outside_window"
    genes.loc[(genes.exclusion == "") & ~genes.sequence.str.fullmatch("[ACGU]+"), "exclusion"] = "non_ACGU_base"
    return genes


def build(
    genes_path: Path,
    taxdump: Path,
    output: Path,
    *,
    per_genus: int = 3,
    dev_fraction: float = 0.3,
    clock_size: int = 240,
    seed: int = 42,
) -> None:
    """Species with all 19 genes, at most `per_genus` per genus, split into dev/test by NCBI family."""
    rng = np.random.default_rng(seed)
    genes = pd.read_csv(genes_path, sep="\t", keep_default_na=False)
    genes = qc_genes(genes[genes.lineage.str.split(";").map(lambda names: "Vertebrata" in names)])
    passed = genes[genes.exclusion == ""]
    complete = passed.groupby("accession").family.nunique() == len(FAMILIES)
    species = genes.drop_duplicates("accession")[["accession", "taxid", "organism", "lineage"]].set_index("accession")
    species["exclusion"] = np.where(species.index.isin(complete[complete].index), "", "incomplete_gene_set")

    taxonomy = Taxonomy.from_taxdump(taxdump)
    lineages = lineage_table(taxonomy, species.taxid.astype(int)).set_index("input_taxid")
    species = species.join(lineages.drop(columns=["lineage"]).rename(columns={"taxid": "resolved_taxid"}), on="taxid")
    species["ncbi_lineage"] = species.taxid.map(lineages.lineage)
    missing = species[["genus", "family", "order"]].isna().any(axis=1) | species.resolved_taxid.isna()
    species.loc[(species.exclusion == "") & missing, "exclusion"] = "unresolved_genus_family_or_order"
    eligible = species[species.exclusion == ""].copy()
    eligible = eligible.iloc[rng.permutation(len(eligible))]
    over = eligible.groupby("genus").cumcount() >= per_genus
    species.loc[eligible.index[over], "exclusion"] = f"over_{per_genus}_per_genus"
    kept = species[species.exclusion == ""].copy()

    node_ids = {int(t) for path in kept.ncbi_lineage for t in path.split(";")}
    taxonomy.load_names(taxdump, node_ids)
    kept["group"] = kept.ncbi_lineage.map(
        lambda p: display_group([taxonomy.name.get(int(t), "") for t in p.split(";")])
    )
    for rank in ("class", "order", "family", "genus"):
        kept[f"{rank}_name"] = kept[rank].map(lambda t: taxonomy.name.get(int(t), "") if pd.notna(t) else "")
    families = np.array(sorted(kept.family.unique()))
    dev = set(families[rng.random(len(families)) < dev_fraction])
    kept["split"] = np.where(kept.family.isin(dev), "dev", "test")

    kept["clock"] = kept.index.isin(choose_panel(kept[kept.split == "test"], clock_size, rng))

    output.mkdir(parents=True, exist_ok=True)
    columns = [
        "taxid",
        "resolved_taxid",
        "organism",
        "group",
        "split",
        "clock",
        *[r for r in RANKS if r in kept],
        "class_name",
        "order_name",
        "family_name",
        "genus_name",
        "ncbi_lineage",
    ]
    kept[columns].rename_axis("species_id").to_csv(output / "species.tsv", sep="\t")
    sequences = passed[passed.accession.isin(kept.index)][["accession", "family", "length", "sequence"]]
    sequences.rename(columns={"accession": "species_id"}).to_csv(output / "sequences.tsv.gz", sep="\t", index=False)
    pd.DataFrame(
        [dict(taxid=t, rank=taxonomy.rank[t], name=taxonomy.name.get(t, "")) for t in sorted(node_ids)]
    ).to_csv(output / "nodes.tsv", sep="\t", index=False)
    genes.groupby(["family", "exclusion"]).size().unstack(fill_value=0).to_csv(output / "gene_qc.tsv", sep="\t")
    species.groupby("exclusion").size().rename("species").to_csv(output / "species_qc.tsv", sep="\t")


def choose_panel(species: pd.DataFrame, size: int, rng: np.random.Generator) -> pd.Index:
    """One species per NCBI family, then a group-stratified draw of about `size` (at least 2 per group)."""
    one = species.iloc[rng.permutation(len(species))].drop_duplicates("family")
    share = one.group.value_counts(normalize=True)
    quota = np.maximum(2, np.round(share * size)).astype(int)
    return pd.concat([g.iloc[: quota[name]] for name, g in one.groupby("group")]).index


def add_dev_clock_panel(folder: Path, *, size: int = 240, seed: int = 7) -> None:
    """A clock panel of dev species (`clock_dev`), so clock readouts can be chosen without test species."""
    species = pd.read_csv(folder / "species.tsv", sep="\t", index_col="species_id")
    picked = choose_panel(species[species.split == "dev"], size, np.random.default_rng(seed))
    species["clock_dev"] = species.index.isin(picked)
    species.to_csv(folder / "species.tsv", sep="\t")


def date_clock_panel(folder: Path, *, column: str = "clock") -> pd.DataFrame:
    """TimeTree age of every internal node of a clock panel's NCBI tree, from one spanning species pair."""
    species = pd.read_csv(folder / "species.tsv", sep="\t", index_col="species_id")
    panel = species[species[column]]
    lineages = {sid: [int(t) for t in path.split(";")] for sid, path in panel.ncbi_lineage.items()}
    rows = []
    for node, (a, b) in internal_nodes(lineages).items():
        # Species-rank taxids: TimeTree resolves species, not subspecies.
        ta, tb = (
            int(panel.loc[x, "species"] if pd.notna(panel.loc[x, "species"]) else panel.loc[x, "resolved_taxid"])
            for x in (a, b)
        )
        rows.append(dict(node=node, species_a=a, species_b=b, taxid_a=ta, taxid_b=tb, age=timetree_pairwise(ta, tb)))
    ages = pd.DataFrame(rows)
    print(f"{column}: {ages.age.notna().sum()} of {len(ages)} NCBI nodes dated by TimeTree", flush=True)
    suffix = "" if column == "clock" else column.removeprefix("clock")
    ages.to_csv(folder / f"clock_node_ages{suffix}.tsv", sep="\t", index=False)
    return ages
