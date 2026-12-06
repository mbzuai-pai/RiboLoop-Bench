"""Every registry entry resolves, through its card, to the model it named before entries referenced cards."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from riboloop_bench.rnagym.config import load_models

SNAPSHOT = Path(__file__).with_name("registry_snapshot.json")
"""Each entry's fields (all but ``notes``) when the registry still spelled every field out; ``#`` lines are comments."""

EXACT_PARAMETERS = {
    "RiNALMo": 650901793,
    "RiNALMo-wt": 650901793,
    "Riboloop-10M-Base": 9423961,
    "Riboloop-10M-Base-wt": 9423961,
    "Riboloop-100M-Base": 99502233,
    "Riboloop-100M-Base-wt": 99502233,
}
"""The one intended change: these entries carried rounded parameter counts; their cards hold exact ones."""


def test_every_entry_resolves_to_the_model_it_named(configs: Path) -> None:
    text = SNAPSHOT.read_text(encoding="utf-8")
    expected = json.loads("\n".join(line for line in text.splitlines() if not line.startswith("#")))
    resolved = [asdict(model) for model in load_models(configs / "models.yaml").models]
    assert [model["alias"] for model in resolved] == [model["alias"] for model in expected], (
        "aliases name score columns and must not change"
    )
    for model, before in zip(resolved, expected, strict=True):
        before["parameters"] = EXACT_PARAMETERS.get(before["alias"], before["parameters"])
        before.setdefault("add_boundary_tokens", False)  # a later card field; no registry model sets it
        assert model.pop("notes"), model["alias"]
        assert model == before
