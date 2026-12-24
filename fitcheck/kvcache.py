"""Step 3: work out the KV cache, the model's notes for the context."""
import json
from dataclasses import dataclass
from pathlib import Path

# Bytes per number. The q8_0 and q4_0 types store blocks of 32 numbers plus a 2-byte scale.
CACHE_TYPES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


@dataclass(frozen=True)
class Shape:
    layers: int
    kv_heads: int
    head_dim: int
    max_context: int | None = None

    @property
    def numbers_per_token(self) -> int:
        return self.layers * 2 * self.kv_heads * self.head_dim   # 2 = one key and one value


def load_shape(path: str | Path) -> Shape:
    """Read a Hugging Face config.json. Refuses designs this simple formula does not cover."""
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    c = c.get("text_config", c)
    kinds = set(c.get("layer_types") or ["full_attention"])
    sliding = c.get("sliding_window") and c.get("use_sliding_window", True)
    if "kv_lora_rank" in c or kinds != {"full_attention"} or sliding:
        raise ValueError("this model stores its cache differently, so the simple formula would be wrong")
    try:
        heads = c.get("num_attention_heads")
        kv = c.get("num_key_value_heads") or heads
        dim = c.get("head_dim") or c["hidden_size"] // heads
        return Shape(c["num_hidden_layers"], kv, dim, c.get("max_position_embeddings"))
    except (KeyError, TypeError) as e:
        raise ValueError("this config is missing the layer, head or size values") from e


def kv_cache_bytes(shape: Shape, tokens: int, cache_type: str = "f16") -> int:
    return round(shape.numbers_per_token * CACHE_TYPES[cache_type] * tokens)
