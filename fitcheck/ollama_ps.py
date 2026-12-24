"""Step 5, after the download: read what `ollama ps` says. Usage: ollama ps | python -m fitcheck.ollama_ps"""
import re
import sys
from dataclasses import dataclass

SPLIT = re.compile(r"(\d+)%/(\d+)% CPU/GPU|(\d+)% (GPU|CPU)")


@dataclass(frozen=True)
class Running:
    name: str
    gpu_percent: int
    context: int | None

    def __str__(self) -> str:
        where = "all on the GPU" if self.gpu_percent == 100 else \
            f"{100 - self.gpu_percent}% in system RAM, so replies may be slower"
        return f"{self.name}: {where}" + (f", context {self.context:,}" if self.context else "")


def parse_ps(text: str) -> list[Running]:
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines or not lines[0].startswith("NAME"):
        raise ValueError("that does not look like the output of: ollama ps")
    at = lines[0].find("CONTEXT")   # older versions have no CONTEXT column
    out = []
    for line in lines[1:]:
        m = SPLIT.search(line)
        if not m:
            continue
        gpu = int(m[2]) if m[2] else (int(m[3]) if m[4] == "GPU" else 100 - int(m[3]))
        c = re.match(r"\d+", line[at:]) if at >= 0 else None
        out.append(Running(line.split()[0], gpu, int(c.group()) if c else None))
    return out


if __name__ == "__main__":
    try:
        models = parse_ps(sys.stdin.read())
    except ValueError as e:
        sys.exit(f"error: {e}")
    print("\n".join(map(str, models)) or "no model is loaded: run one first, then check again")
