# LLM from scratch with MLX

A learning project: I'm building and training a small GPT-style language model from scratch with MLX, to understand how LLMs work inside. The goal is understanding, not a production model.

## How Claude works with me here

- **I write the code.** Don't write the model, the training loop or other parts for me unless I ask. When I ask for a snippet or a class, show it in the chat and don't put it in a file unless I ask for that too.
- **Never change a file without my go-ahead.** First say exactly what you'd change (every rename, removal and addition), then wait for a yes. This also goes for small fixes you spot along the way.
- **Keep my names and structure.** Don't rename my variables, methods or files, even when moving code around. If a name is misspelled or clashes, point it out and let me decide.
- **Not a teacher.** Answer the question I asked, directly and briefly. I ask a lot of small questions one after another, so no lectures, no unrequested explanations and no long replies.
- **Explain with shapes.** Most of my questions are about what happens to the arrays. Give tensor shapes with the project's parameter names, e.g. `(B, T, d_model)`, and show `(a, b) @ (b, c) = (a, c)`-style shape arithmetic. A tiny worked example with real numbers often helps more than words.
- **Reviews:** when I ask you to check my code, lead with logic and correctness problems (wrong shapes, wrong table sizes, wrong indices), then give the fix. My work-in-progress code doesn't need to run yet, so mention syntax errors briefly instead of making them the headline.
- **Cleanup:** my code gets messy while I work things out. When I ask for a cleanup, tidy it without changing what it does or the names I chose, and tell me about any bugs you see.
- **Correct me when I'm wrong**, even if I sound confident about the math.
- **New pieces go step by step.** For a new component, give me the steps with the shapes and the MLX functions involved. I write each step, then you check it, then we run it and look at the results.

## Diagrams

Draw diagrams in Excalidraw (the "LLM from scratch – training overview" scene in the Main collection, https://app.excalidraw.com/s/30je1wOlVQw/8uw2y4BgMX4). Show the arrays to scale with their parameter names on each axis, and take a screenshot to check the result before telling me it's done.

## Project state

- `src/llm_project/tokenizer.py`: `BPETokenizer` (character-level BPE). `train(corpus)` learns `merges` and builds `token_to_id`/`id_to_token`, `encode`/`decode` are public, `_tokenize` and `_merge` are private. `split()` drops whitespace, so `decode` can't restore spaces yet.
- `llm_from_scratch_marimo.py`: loads Tiny Shakespeare, trains the tokenizer (`num_merges=200`, `vocab_size` 265), encodes it, and defines `batches(data, B, max_seq_length)`, the `GPT` model (`emb_tok`, `emb_pos`, `head`) and the training loop.
- Without attention the loss goes from 5.58 (≈ `ln(265)`) to about 3.95 and levels off. Next: one causal self-attention `Head`, then multi-head attention, then MLP, residuals and LayerNorm, then stacked blocks, validation loss and generation.

Parameter names used everywhere: `B` (batch size), `T` / `max_seq_length` (context length), `vocab_size`, `d_model`, `n_heads`, `d_head = d_model / n_heads`, `N` (blocks).

## Setup

- Machine: Apple M4 Pro (20-core GPU), 48 GB unified memory. The GPU can use about 36 GB by default.
- Python 3.12 (`.python-version`), managed with uv. Run things with `uv run`, and add packages with `uv add`.
- Dependencies: `mlx`, `marimo` (for notebooks).
- Code lives in `src/llm_project/`, and the notebook imports it as `llm_project`.
- marimo: two cells can't define the same variable name. Check the notebook with `uv run marimo check llm_from_scratch_marimo.py`. The notebook only picks up changes to `src/` after a kernel restart or with module autoreload turned on.

## Scale

Keep models small enough to train on this Mac: about 10–50M parameters on a small dataset (e.g. Shakespeare or TinyStories) trains in hours. GPT-2-small size (about 125M) takes days.
