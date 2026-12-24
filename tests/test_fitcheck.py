import json
import subprocess
import sys
from pathlib import Path

import pytest

from fitcheck import (GB, GIB, Shape, check_fit, fixes, gb, kv_cache_bytes, load_shape, longest_context,
                      ollama_default, parse_size, quick_guess, total_context)
from fitcheck.__main__ import main
from fitcheck.ollama_ps import parse_ps

ROOT = Path(__file__).parent.parent
CONFIG = ROOT / "examples/qwen3-8b.json"
FILE = 5_225_374_496
QWEN = load_shape(CONFIG)


def config(tmp_path, **values):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    return path


def test_sizes_keep_gb_and_gib_apart():
    assert parse_size("5.2 GB") == 5_200_000_000
    assert parse_size("8GiB") == 8 * GIB
    for bad in ("8", "eight GB", "0 GB", "-1 GB"):
        with pytest.raises(ValueError):
            parse_size(bad)


def test_quick_guess_is_too_low():
    assert quick_guess(8e9, 4) == 4 * GB < FILE


def test_documented_default_context():
    assert [ollama_default(n * GIB) for n in (8, 24, 48)] == [4_096, 32_768, 262_144]


def test_parallel_and_maximum():
    assert total_context(2_048, 4) == 8_192
    with pytest.raises(ValueError):
        total_context(65_536, maximum=40_960)


def test_cache_matches_the_published_example():
    assert QWEN.numbers_per_token == 73_728
    assert kv_cache_bytes(QWEN, 32_768) == 4_831_838_208 == 4.5 * GIB
    assert gb(kv_cache_bytes(QWEN, 4_096)) == "0.60 GB"


def test_smaller_cache_types():
    assert gb(kv_cache_bytes(QWEN, 32_768, "q8_0")) == "2.57 GB"
    assert gb(kv_cache_bytes(QWEN, 32_768, "q4_0")) == "1.36 GB"


def test_head_dim_falls_back_to_hidden_size(tmp_path):
    path = config(tmp_path, num_hidden_layers=2, num_attention_heads=8, hidden_size=512)
    assert load_shape(path) == Shape(2, 8, 64)


@pytest.mark.parametrize("extra", [{"kv_lora_rank": 512}, {"sliding_window": 4096},
                                   {"layer_types": ["full_attention", "sliding_attention"]}])
def test_other_cache_designs_are_refused(tmp_path, extra):
    with pytest.raises(ValueError):
        load_shape(config(tmp_path, num_hidden_layers=2, num_attention_heads=8, hidden_size=512, **extra))


def test_unused_sliding_window_is_fine(tmp_path):
    path = config(tmp_path, num_hidden_layers=2, num_attention_heads=8, hidden_size=512,
                  sliding_window=4096, use_sliding_window=False)
    assert load_shape(path).layers == 2


def test_incomplete_config_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        load_shape(config(tmp_path, num_hidden_layers=2))


def test_the_reels_story():
    small, large = (check_fit(FILE, QWEN, c, 8 * GB) for c in (4_096, 32_768))
    assert (gb(small.total), small.fits) == ("5.83 GB", True)
    assert (gb(large.total), large.fits) == ("10.06 GB", False)
    assert gb(small.budget) == "7.20 GB"


def test_longest_context_is_the_edge():
    edge = longest_context(FILE, QWEN, 8 * GB)
    assert check_fit(FILE, QWEN, edge, 8 * GB).fits
    assert not check_fit(FILE, QWEN, edge + 1024, 8 * GB).fits


def test_fixes_come_in_order():
    assert [f.split(":")[0] for f in fixes(FILE, QWEN, 32_768, 8 * GB)] == [
        "lower the context", "use a smaller cache type", "pick a smaller model"]
    assert "no room" in fixes(20 * GB, QWEN, 4_096, 8 * GB)[0]


def test_ollama_ps_formats():
    split = parse_ps((ROOT / "examples/ollama_ps_split.txt").read_text())[0]
    assert (split.gpu_percent, split.context) == (52, 32_768)
    old = "NAME      ID    SIZE    PROCESSOR    UNTIL\nllama3    abc   5 GB    100% GPU     Forever\n"
    assert (parse_ps(old)[0].gpu_percent, parse_ps(old)[0].context) == (100, None)
    assert parse_ps(old.replace("100% GPU", "100% CPU"))[0].gpu_percent == 0
    with pytest.raises(ValueError):
        parse_ps("command not found")


def test_command_line(capsys):
    base = ["--file", "5.2 GB", "--config", str(CONFIG), "--memory", "8 GB"]
    assert main(base) == 0
    assert "before overhead" in capsys.readouterr().out
    assert main(base + ["--context", "32768"]) == 1
    assert main(base + ["--context", "999999"]) == 3


def test_demo_runs():
    r = subprocess.run([sys.executable, "demo.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "= 10.06 GB" in r.stdout
