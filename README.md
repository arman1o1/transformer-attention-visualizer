# Transformer Self-Attention Visualizer

[![CI](https://github.com/arman1o1/transformer-attention-visualizer/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/transformer-attention-visualizer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

An interactive, glassmorphic web dashboard and typed FastAPI backend for inspecting Transformer self-attention matrices and next-token probability trees. Supports live Hugging Face causal language models (defaulting to `Qwen/Qwen2.5-0.5B-Instruct`), a custom PyTorch Multihead Attention layer, and an instant zero-download `--demo` CPU mode.

## Key Features

- **Query-Key Attention Heatmap:** Interactive averaged attention matrix with live hover inspection and a slide-out breakdown drawer showing the scaled dot-product formula ($\text{softmax}(QK^T / \sqrt{d_k})V$), query-row Shannon entropy, top attended keys, and exact per-head weights.
- **Bézier Connection Map:** Token-to-token attention flow curves across selected heads with hover focus dimming.
- **Multihead Grid View:** Side-by-side overview of all attention heads with click-to-toggle head filtering.
- **Next-Token Probability Tree (D3.js):** Interactive next-token probability tree with live Temperature, Top-K, and Top-P sampling sliders. Clicking a leaf token appends it to the prompt and re-runs analysis.
- **Zero-Download Demo Mode (`--demo`):** Deterministic CPU engine for instant local previews, demos, and CI verification without downloading model weights.

## Architecture

```text
src/attention_visualizer/
├── __init__.py     # Package exports and version metadata
├── app.py          # FastAPI app factory, Pydantic validation, CORS, isolated static mount
├── attention.py    # Pure-Python SDPA + validated PyTorch CustomMultiheadAttention
├── cli.py          # `attention-visualizer` CLI entrypoint
├── engine.py       # AttentionEngine protocol, DemoEngine, and lazy TransformersEngine
├── sampling.py     # Pure Temperature / Top-K / Top-P filtering and candidate selection
└── static/         # Frontend dashboard (index.html, app.js, styles.css)
```

## Quickstart

### 1. Install

Core dashboard + instant `--demo` mode (no PyTorch download required):

```bash
pip install -e .
```

With live Hugging Face + PyTorch model support (`Qwen/Qwen2.5-0.5B-Instruct` or any causal LM):

```bash
pip install -e ".[ml]"
```

For development (linting, type-checking, and tests):

```bash
pip install -e ".[dev]"
```

### 2. Run the Dashboard

Instant offline CPU demo mode:

```bash
attention-visualizer --demo
```

Live Hugging Face model mode (uses CUDA automatically when available, otherwise CPU):

```bash
attention-visualizer --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

Legacy entrypoint (also supported):

```bash
python server.py --demo
```

Open `http://127.0.0.1:8000` in your browser.

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Returns backend status, device, mode (`transformers` or `demo`), model ID, `num_layers`, `num_heads`, `head_dim`, and `loaded`. |
| `/analyze` | `POST` | Extracts attention matrices for `{"text": "...", "model_type": "qwen" \| "custom", "layer_idx": 0}`. |
| `/branch` | `POST` | Computes top next-token probability candidates under `{"text": "...", "temperature": 1.0, "top_k": 50, "top_p": 0.9, "top_n": 5}`. |

## Development & Verification

```bash
ruff check src tests server.py
ruff format --check src tests server.py
mypy src
pytest -v
```

## License

MIT License – see [LICENSE](LICENSE).
