"""Step 2: pick the context length, the text the model can work with at once."""
from .filesize import GIB


def ollama_default(vram_bytes: int) -> int:
    """Ollama's documented starting context by VRAM (docs read on 2026-12-23)."""
    if vram_bytes < 24 * GIB:
        return 4_096
    return 32_768 if vram_bytes < 48 * GIB else 262_144


def total_context(context: int, parallel: int = 1, maximum: int | None = None) -> int:
    """Parallel requests multiply the context: 2K with 4 requests needs room for 8K."""
    if context < 1 or parallel < 1:
        raise ValueError("context and parallel must be at least 1")
    if maximum and context > maximum:
        raise ValueError(f"this model's config allows at most {maximum:,} tokens")
    return context * parallel
