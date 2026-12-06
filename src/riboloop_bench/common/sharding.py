"""Balanced contiguous shards of a work list (assays, sequences, pair groups), and the slugs in unit IDs."""

from __future__ import annotations

import re
from dataclasses import dataclass

from riboloop_bench.common.config import ConfigError


@dataclass(frozen=True)
class ShardBounds:
    """A contiguous half-open interval ``[start, stop)`` of the work list."""

    index: int
    count: int
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


def shard_bounds(total: int, count: int, index: int) -> ShardBounds:
    """Balanced shard bounds; the remainder goes to the first shards."""
    if total < 1:
        raise ConfigError(f"total must be positive, got {total}")
    if not 1 <= count <= total:
        raise ConfigError(f"shard count {count} must be between 1 and {total}")
    if not 0 <= index < count:
        raise ConfigError(f"shard index {index} is outside 0..{count - 1}")
    quotient, remainder = divmod(total, count)
    start = index * quotient + min(index, remainder)
    size = quotient + (1 if index < remainder else 0)
    return ShardBounds(index=index, count=count, start=start, stop=start + size)


def slug(value: str) -> str:
    """``value`` in lower case with each run of other characters as one ``-``, as unit IDs name a model or task."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
