"""Step 4: add it up, leave room, compare. All results are estimates before overhead."""
from dataclasses import dataclass

from .context import total_context
from .kvcache import CACHE_TYPES, Shape, kv_cache_bytes


@dataclass(frozen=True)
class Fit:
    weights: int
    cache: int
    budget: int

    @property
    def total(self) -> int:
        return self.weights + self.cache

    @property
    def fits(self) -> bool:
        return self.total <= self.budget


def check_fit(weights: int, shape: Shape, context: int, memory: int, *, cache_type: str = "f16",
              parallel: int = 1, spare: float = 0.10) -> Fit:
    """`memory` is your card's VRAM, or on a Mac the memory the GPU can use, not all your RAM."""
    if not 0 <= spare < 1:
        raise ValueError("spare must be between 0 and 1")
    tokens = total_context(context, parallel, shape.max_context)
    return Fit(weights, kv_cache_bytes(shape, tokens, cache_type), round(memory * (1 - spare)))


def longest_context(weights: int, shape: Shape, memory: int, *, cache_type: str = "f16", spare: float = 0.10) -> int:
    """The longest context that fits on paper, rounded down to a multiple of 1,024."""
    room = memory * (1 - spare) - weights
    tokens = max(0, int(room / (shape.numbers_per_token * CACHE_TYPES[cache_type])))
    return min(tokens, shape.max_context or tokens) // 1024 * 1024


def fixes(weights: int, shape: Shape, context: int, memory: int, *, spare: float = 0.10) -> list[str]:
    """What to try when it does not fit, in order."""
    plain, small = (longest_context(weights, shape, memory, cache_type=t, spare=spare) for t in ("f16", "q8_0"))
    out = []
    if plain:
        out.append(f"lower the context: up to {min(plain, context):,} tokens fits on paper")
    if small > plain:
        out.append(f"use a smaller cache type: q8_0 allows up to {min(small, context):,} tokens on paper")
    out.append("pick a smaller model" if out else "pick a smaller model: these weights leave no room for context")
    return out
