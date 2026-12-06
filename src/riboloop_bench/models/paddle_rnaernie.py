"""RNAErnie's original Paddle checkpoint, vocabulary and MLM head."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from riboloop_bench.models.base import ModelAdapter, resolve_snapshot
from riboloop_bench.models.spec import ModelSpec


class PaddleRNAErnieAdapter(ModelAdapter):
    """Keep the original 39-token vocabulary and full pretraining weights."""

    def __init__(self, spec: ModelSpec, model: Any, vocab: dict[str, int]) -> None:
        super().__init__(spec)
        self.model = model
        self.vocab = vocab

    @classmethod
    def from_spec(cls, spec: ModelSpec, *, device: str | None = None) -> PaddleRNAErnieAdapter:
        import paddle
        from paddlenlp.transformers import ErnieConfig, ErnieForMaskedLM

        paddle.set_device("cpu" if device == "cpu" else "gpu:0")
        path = Path(resolve_snapshot(spec))
        vocab = {base: index for index, base in enumerate((path / "vocab_1MER.txt").read_text().splitlines())}
        model = ErnieForMaskedLM(ErnieConfig.from_pretrained(str(path), use_task_id=False))
        state = paddle.load(str(path / "model_state.pdparams"))
        state.pop("StructuredToParameterName@@", None)
        # PaddleNLP renamed the original MLM output matrix and added a bias alias.
        state["cls.predictions.decoder.weight"] = state.pop("cls.predictions.decoder_weight")
        state["cls.predictions.decoder.bias"] = state["cls.predictions.decoder_bias"]
        missing, unexpected = model.set_state_dict(state)
        if missing or unexpected:
            raise ValueError(f"Incomplete original RNAErnie checkpoint: {missing=}, {unexpected=}")
        model.eval()
        return cls(spec, model, vocab)

    def _ids(self, sequences: Sequence[str]) -> NDArray[np.int64]:
        vocab = self.vocab
        rows = [
            [vocab["[CLS]"], *[vocab.get(base, vocab["[UNK]"]) for base in seq.replace("U", "T")], vocab["[SEP]"]]
            for seq in sequences
        ]
        width = max(map(len, rows))
        return np.array([row + [vocab["[PAD]"]] * (width - len(row)) for row in rows], dtype=np.int64)

    def masked_site_log_probs_batch(
        self, contexts: Sequence[str], offsets: Sequence[int], bases: Sequence[str]
    ) -> list[dict[str, float]]:
        import paddle

        ids = self._ids(contexts)
        positions = np.asarray(offsets) + 1
        ids[np.arange(len(ids)), positions] = self.vocab["[MASK]"]
        with paddle.no_grad():
            logits = self.model(paddle.to_tensor(ids))
            log_probs = paddle.nn.functional.log_softmax(logits.astype("float32"), axis=-1).numpy()
        columns = [self.vocab.get(base.replace("U", "T"), self.vocab["[UNK]"]) for base in bases]
        return [dict(zip(bases, log_probs[i, pos, columns].tolist(), strict=True)) for i, pos in enumerate(positions)]

    def nucleotide_states(self, sequences: list[str], *, precision: str = "bfloat16") -> list[Tensor]:
        del precision  # the Paddle model always runs in float32
        import paddle

        with paddle.no_grad():
            hidden = self.model.ernie(paddle.to_tensor(self._ids(sequences)))[0].numpy()
        return [torch.from_numpy(hidden[i, 1 : len(seq) + 1]).float() for i, seq in enumerate(sequences)]

    def safe_metadata(self) -> dict[str, Any]:
        metadata = self._base_metadata()
        metadata["dtype"] = "float32"
        return metadata

    def close(self) -> None:
        import paddle

        del self.model
        paddle.device.cuda.empty_cache()
