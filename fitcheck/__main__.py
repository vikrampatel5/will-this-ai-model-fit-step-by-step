"""python -m fitcheck --file "5.2 GB" --config config.json --memory "8 GB" --context 32768"""
import argparse
import sys

from . import CACHE_TYPES, check_fit, fixes, gb, load_shape, parse_size


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fitcheck", description="Will this model fit? An estimate, before overhead.")
    p.add_argument("--file", required=True, help="size on the model page, such as '5.2 GB'")
    p.add_argument("--config", required=True, help="the model's config.json from Hugging Face")
    p.add_argument("--memory", required=True, help="your card's VRAM; on a Mac, the memory the GPU can use")
    p.add_argument("--context", type=int, default=4096, help="context length in tokens (default 4096)")
    p.add_argument("--cache", choices=CACHE_TYPES, default="f16", help="KV cache type (default f16)")
    p.add_argument("--parallel", type=int, default=1, help="requests served at the same time")
    p.add_argument("--spare", type=float, default=0.10, help="share of memory to keep free (default 0.10)")
    a = p.parse_args(argv)
    try:
        weights, memory, shape = parse_size(a.file), parse_size(a.memory), load_shape(a.config)
        fit = check_fit(weights, shape, a.context, memory, cache_type=a.cache, parallel=a.parallel, spare=a.spare)
        advice = [] if fit.fits else fixes(weights, shape, a.context * a.parallel, memory, spare=a.spare)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    print(f"model file  {gb(fit.weights)}")
    print(f"KV cache    {gb(fit.cache)}  ({a.context:,} tokens x {a.parallel}, {a.cache})")
    print(f"total       {gb(fit.total)}  before overhead")
    print(f"budget      {gb(fit.budget)}  after keeping {a.spare:.0%} spare")
    print("\nFITS ON PAPER: load it, then check with ollama ps" if fit.fits else "\nDOES NOT FIT. Try, in this order:")
    for n, line in enumerate(advice, 1):
        print(f"  {n}. {line}")
    return 0 if fit.fits else 1


if __name__ == "__main__":
    sys.exit(main())
