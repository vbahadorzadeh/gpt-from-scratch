# gpt-from-scratch

Train GPT-style transformers from scratch on Apple Silicon — dataset tokenization, multi-size models (5M–96M params), RoPE or absolute position embeddings, live hardware monitoring, and a Gradio chat UI. Heavily commented for learning.

## Features

- **Four model sizes** — nano (~5M), tiny (~16M), small (~45M), medium (~96M params)
- **Two position encodings** — learned absolute embeddings or Rotary Position Embeddings (RoPE)
- **RoPE context extension** — RoPE models can be inferred at up to 4× their training context length without retraining
- **Best-practice training** — AdamW with decoupled weight decay, cosine LR schedule with warmup, gradient clipping, bfloat16 mixed precision, gradient accumulation
- **Flash Attention** — via `torch.nn.functional.scaled_dot_product_attention`
- **`torch.compile`** — kernel fusion and Metal shader optimisation on MPS
- **Live hardware monitor** — CPU%, GPU memory, RAM, tok/s and ETA update every second in-place on one line
- **Dataset** — WikiText-103 (103M tokens of English Wikipedia), streamed and memory-mapped to avoid OOM
- **Checkpoint resume** — any interrupted run resumes automatically from where it left off
- **Gradio web UI** — prompt the trained model in a browser, switch between sizes and position encodings live

## Requirements

- Python 3.10+
- macOS with Apple Silicon (MPS) — also runs on CUDA or CPU
- ~4 GB free disk for the dataset; ~1–2 GB per checkpoint

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# 1. Train a nano model (~5M params, ~15 minutes)
python train.py --size nano

# 2. Chat with it
python app.py
```

Open [http://localhost:7860](http://localhost:7860) in your browser.

## Training

### Model sizes

| Flag | Params | Context | Steps | Est. time (M3 Pro) |
|------|--------|---------|-------|---------------------|
| `--size nano` | ~5M | 128 | 5,000 | ~15 min |
| `--size tiny` | ~16M | 256 | 10,000 | ~1–2 hrs |
| `--size small` | ~45M | 512 | 20,000 | ~1.5 days |
| `--size medium` | ~96M | 512 | 50,000 | ~5 days |

### Position encoding

```bash
# Default — learned absolute embeddings (block_size is a hard architectural limit)
python train.py --size nano

# RoPE — no hard context limit baked into weights; context-extensible after training
python train.py --size nano --rope
```

RoPE and non-RoPE checkpoints for the same size are stored separately (`checkpoints/nano/` vs `checkpoints/nano-rope/`) and are not interchangeable.

### Other flags

```bash
# 500-step smoke test — verify the setup works in ~5 minutes
python train.py --size nano --quick

# Resume — just re-run the same command; picks up the latest checkpoint automatically
python train.py --size nano --rope
```

### What gets saved

```
checkpoints/
  nano/           ← absolute-position nano model
    best.pt       ← lowest validation loss so far
    latest.pt     ← most recent periodic save
    meta.json     ← lightweight metadata (params, step, val_loss) read by the UI
  nano-rope/      ← RoPE nano model
  tiny/
  ...
```

## Web UI

```bash
python app.py
```

- Scans `checkpoints/` on startup and lists every trained model in a dropdown
- Switch between models live without restarting — click **Load model**
- Shows params, training step, validation loss, and context window for the active model
- Generation controls: temperature, top-k, top-p, and quick presets

## Project Structure

```
gpt-from-scratch/
├── model.py       # GPT architecture — transformer blocks, Flash Attention, RoPE
├── dataset.py     # WikiText-103 download, streaming BPE tokenization, DataLoader
├── train.py       # Training loop — optimiser, LR schedule, monitoring, checkpointing
├── app.py         # Gradio web UI — model discovery, generation, live model switching
└── requirements.txt
```

## Architecture

The model follows the GPT-2 design with modern improvements:

- **Token embeddings** — `vocab_size × n_embd` lookup table (weight-tied with output head)
- **Position encoding** — either learned absolute (`wpe`) or Rotary (RoPE, injected per attention layer)
- **Transformer blocks** — pre-norm (LayerNorm before each sub-layer), causal self-attention + MLP
- **Attention** — multi-head, causal mask, Flash Attention when available
- **MLP** — `Linear(C→4C) → GELU → Linear(4C→C)`
- **Output head** — weight-tied with token embeddings (saves ~38M params on medium)

### Why the vocabulary embedding sets the minimum model size

With GPT-2's 50,257-token vocabulary, the embedding table alone is `vocab_size × n_embd` parameters. At `n_embd=96` (nano) that is already ~4.8M parameters — so a true "1M parameter" model is not achievable with this tokenizer.

### RoPE vs absolute position embeddings

| | Absolute | RoPE |
|---|---|---|
| Implementation | `wpe` lookup table | Q/K rotation in each attention layer |
| Context limit | Hard (block_size baked into weights) | Soft (can infer beyond training length) |
| Extra parameters | `block_size × n_embd` | None |
| Checkpoint compatibility | block_size must match | block_size is just a training hyperparameter |

## License

MIT — see [LICENSE](LICENSE).
