"""Step 1: read the real file size. Trust the size on the model page, not the quick guess."""
import re

GB = 1_000_000_000      # what download pages show
GIB = 1024 ** 3         # what graphics card memory is counted in
UNITS = {"MB": 10**6, "GB": GB, "TB": 10**12, "MIB": 1024**2, "GIB": GIB, "TIB": 1024**4}


def parse_size(text: str) -> int:
    """'5.2 GB' or '8GiB' to bytes. A unit is required, because GB and GiB differ by about 7%."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]i?B)\s*", text, re.I)
    if not m or m[2].upper() not in UNITS:
        raise ValueError(f"write the size with a unit, such as '5.2 GB' (got {text!r})")
    size = round(float(m[1]) * UNITS[m[2].upper()])
    if size <= 0:
        raise ValueError("the size must be more than zero")
    return size


def quick_guess(parameters: float, bits: float) -> int:
    """Weight bytes = parameters x bits / 8. Real files are often larger."""
    return round(parameters * bits / 8)


def gb(size: float) -> str:
    return f"{size / GB:.2f} GB"
