# Will this AI model fit on your laptop? Memory maths, step by step

This AI model is a 5.2 GB download. Raise one setting, and it needs about 10 GB. **So how do you know before you download it?**

This kit is the companion to the TheVectorForge reel. It works out whether an open AI model fits your memory, in five steps, with one example all the way through: Qwen3 8B on an 8 GB card.

> Think of a train berth. The space below is your graphics card's memory. Your suitcase is the model file.
> It also has an expander: room for **context**, the text the model can work with at once.

## Run it

Plain Python 3.10 or newer, nothing to install, works offline. From this folder:

```bash
python demo.py            # the whole story; downloads and runs no model
python -m pytest -q       # 18 tests (needs: pip install pytest)
```

Check your own model. Take the size from the model page, and `config.json` from its Hugging Face page:

```bash
python -m fitcheck --file "5.2 GB" --config examples/qwen3-8b.json --memory "8 GB" --context 32768
```

```text
model file  5.20 GB
KV cache    4.83 GB  (32,768 tokens x 1, f16)
total       10.03 GB  before overhead
budget      7.20 GB  after keeping 10% spare

DOES NOT FIT. Try, in this order:
  1. lower the context: up to 13,312 tokens fits on paper
  2. use a smaller cache type: q8_0 allows up to 24,576 tokens on paper
  3. pick a smaller model
```

## The five steps

| Step | What you do | File |
|---|---|---|
| 1. Read the file size | trust the size on the model page, not parameters x bits / 8 | `fitcheck/filesize.py` |
| 2. Pick the context | 4K or 32K tokens; parallel requests multiply it | `fitcheck/context.py` |
| 3. Work out the KV cache | layers x 2 x KV heads x head size x bytes x tokens | `fitcheck/kvcache.py` |
| 4. Add and compare | file + cache against your memory, less some spare | `fitcheck/fit.py` |
| 5. Load and check | after the download: `ollama ps`, and aim for 100% GPU | `fitcheck/ollama_ps.py` |

For step 5, let the kit read the output for you: `ollama ps | python -m fitcheck.ollama_ps`

## The silent killer: you never check again

It fits once, so you stop checking. Then you raise the context from 4K to 32K. Same model, same card:

```text
4K context:  5.23 GB + 0.60 GB = 5.83 GB against 7.20 GB: fits on paper
32K context: 5.23 GB + 4.83 GB = 10.06 GB against 7.20 GB: does not fit
```

Part of the model can then spill into system RAM, and replies may be slower. **Change the context? Do the sum again.**

## Honest limits

- **These are estimates, not measurements.** No model was run. Real use needs some extra memory on top of these totals.
- **Totals are rounded after adding**, so some look 0.01 off.
- **10% spare is an example, not a rule.** Change it with `--spare`.
- **"8 GB" is read simply.** Card memory is counted in GiB, so an 8 GB card is really about 8.59 GB. The reel and this kit use 8.0, which is slightly strict. Write `--memory "8 GiB"` for the exact size.
- **Macs:** use the memory the GPU can use, not all your RAM. macOS and your apps need some too.
- **The cache formula covers standard attention.** For models that store their cache differently, the kit stops with an error when it recognises the design. It cannot recognise every one.
- **Ollama's defaults and column names can change.** They were checked against its docs on 2026-12-23. The commands were not run.

## Sources

- Formulas: [Sebastian Raschka's memory calculator](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/)
- Model values: [Qwen3 8B config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) and [file size](https://ollama.com/library/qwen3:8b)
- Ollama: [context length](https://docs.ollama.com/context-length) and [FAQ](https://docs.ollama.com/faq)
- Cache block sizes: [llama.cpp ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)

The full guide with every step explained is in [`docs/`](docs/).

Made by Vikram Patel for **TheVectorForge**. Follow on Instagram for more AI explained simply. MIT licence.
