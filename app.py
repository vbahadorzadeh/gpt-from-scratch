"""
app.py — Gradio Web UI for the Trained Language Model

Run after training:
    python app.py  →  open http://localhost:7860

Supports multiple trained model sizes (nano / tiny / small / medium).
Switch between them live from the UI without restarting.
"""

import os
import json
import math
import time
import html as html_lib
import torch
import tiktoken
import gradio as gr
from model import GPT, GPTConfig


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────

ENC = tiktoken.get_encoding("gpt2")

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

DEVICE = get_device()

# Active model globals — updated by switch_model()
MODEL        = None
MODEL_CONFIG = None
META         = None


# ─────────────────────────────────────────────────────────────────────────────
# MODEL DISCOVERY
# ─────────────────────────────────────────────────────────────────────────────

# Each size can exist in two variants: with and without RoPE.
# They live in separate checkpoint directories: checkpoints/nano/ vs checkpoints/nano-rope/
SIZE_ORDER    = ['nano', 'tiny', 'small', 'medium']
SIZE_VARIANTS = [s + suffix for s in SIZE_ORDER for suffix in ('', '-rope')]


def discover_models() -> list[dict]:
    """
    Scan ./checkpoints/{size}/ and ./checkpoints/{size}-rope/ for trained models.
    Reads only meta.json — never loads weight tensors, so discovery is instant.
    Returns a list sorted from smallest to largest (abs before rope within each size).
    """
    found = []
    for dir_name in SIZE_VARIANTS:
        ckpt_dir    = os.path.join("./checkpoints", dir_name)
        best_path   = os.path.join(ckpt_dir, "best.pt")
        latest_path = os.path.join(ckpt_dir, "latest.pt")
        meta_path   = os.path.join(ckpt_dir, "meta.json")

        ckpt_path = (best_path   if os.path.exists(best_path)   else
                     latest_path if os.path.exists(latest_path) else None)
        if ckpt_path is None:
            continue

        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)

        cfg           = meta.get('config', {})
        n_embd        = cfg.get('n_embd', 0)
        n_layer       = cfg.get('n_layer', 0)
        use_rope      = cfg.get('use_rope', dir_name.endswith('-rope'))
        approx_params = 50257 * n_embd + n_layer * 12 * n_embd ** 2
        size_name     = meta.get('size', dir_name.replace('-rope', ''))

        found.append({
            'dir_name':   dir_name,
            'size':       size_name,
            'use_rope':   use_rope,
            'ckpt_path':  ckpt_path,
            'ckpt_label': 'best' if os.path.exists(best_path) else 'latest',
            'step':       meta.get('step', 0),
            'val_loss':   meta.get('val_loss') or meta.get('best_val_loss'),
            'params':     approx_params,
            'block_size': cfg.get('block_size', 0),
            'n_layer':    n_layer,
            'n_embd':     n_embd,
        })

    return found


def _model_label(m: dict) -> str:
    """Human-readable dropdown label for a discovered model."""
    params_str = f"{m['params']/1e6:.0f}M" if m['params'] else "?M"
    pos_str    = "RoPE" if m.get('use_rope') else "AbsPos"
    loss_str   = f"  val_loss {m['val_loss']:.3f}" if m['val_loss'] else ""
    step_str   = f"  step {m['step']:,}" if m['step'] else ""
    return f"{m['size']} [{pos_str}]  ({params_str} params{step_str}{loss_str})"


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_model_from_path(ckpt_path: str) -> tuple:
    """Load a checkpoint by path. Returns (model, config, meta dict)."""
    print(f"Loading: {ckpt_path}")
    ckpt   = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model  = GPT(config).to(DEVICE).eval()
    model.load_state_dict(ckpt["model"])

    val_loss = ckpt.get("val_loss") or ckpt.get("best_val_loss")
    meta = {
        "params":     model.count_parameters(),
        "step":       ckpt.get("step", 0),
        "val_loss":   val_loss,
        "block_size": config.block_size,
        "use_rope":   config.use_rope,
        "device":     str(DEVICE),
        "ckpt_path":  ckpt_path,
        "size":       ckpt["config"].get("size", "?"),
    }
    print(f"  Loaded: {meta['params']/1e6:.1f}M params, step {meta['step']:,}")
    return model, config, meta


def load_model_by_dir(dir_name: str) -> tuple:
    """Load best.pt (or latest.pt) from checkpoints/{dir_name}/."""
    ckpt_dir    = os.path.join("./checkpoints", dir_name)
    best_path   = os.path.join(ckpt_dir, "best.pt")
    latest_path = os.path.join(ckpt_dir, "latest.pt")

    if os.path.exists(best_path):
        path = best_path
    elif os.path.exists(latest_path):
        path = latest_path
    else:
        size = dir_name.replace('-rope', '')
        rope = ' --rope' if dir_name.endswith('-rope') else ''
        raise FileNotFoundError(
            f"No checkpoint found in checkpoints/{dir_name}/\n"
            f"Train one first:  python train.py --size {size}{rope}"
        )
    return load_model_from_path(path)


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def _render_html(prompt_text: str, generated_text: str, stats: str) -> str:
    prompt_escaped = html_lib.escape(prompt_text).replace("\n", "<br>")
    gen_escaped    = html_lib.escape(generated_text).replace("\n", "<br>")
    return f"""
<div style="
    font-family: Georgia, 'Times New Roman', serif;
    font-size: 15px;
    line-height: 1.8;
    padding: 16px 20px;
    border: 1px solid var(--border-color-primary, #e0e0e0);
    border-radius: 8px;
    background: var(--background-fill-primary, #fff);
    min-height: 200px;
    white-space: pre-wrap;
    word-wrap: break-word;
">
<span style="color: var(--body-text-color-subdued, #888); font-style: italic;"
      title="Your prompt">{prompt_escaped}</span><span
      style="color: var(--body-text-color, #111);"
      title="Generated continuation">{gen_escaped}</span>
</div>
<div style="
    font-size: 12px;
    color: var(--body-text-color-subdued, #888);
    margin-top: 6px;
    padding-left: 4px;
    font-family: monospace;
">{stats}</div>
"""


def generate_text(
    prompt:         str,
    max_new_tokens: int   = 200,
    temperature:    float = 0.8,
    top_k:          int   = 40,
    top_p:          float = 0.9,
) -> tuple[str, str]:
    if MODEL is None:
        return _render_html("", "No model loaded. Select a model above and click Load.", ""), "—"

    if not prompt.strip():
        return _render_html("", "(enter a prompt on the left)", ""), "0 tokens"

    prompt_tokens = ENC.encode_ordinary(prompt.strip())
    block_size    = MODEL_CONFIG.block_size
    max_new       = int(max_new_tokens)

    if len(prompt_tokens) >= block_size:
        prompt_tokens = prompt_tokens[-(block_size - 1):]

    available_slots = block_size - len(prompt_tokens)
    max_new = max(1, min(max_new, available_slots))

    idx = torch.tensor([prompt_tokens], dtype=torch.long, device=DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = MODEL.generate(
            idx,
            max_new_tokens = max_new,
            temperature    = float(temperature),
            top_k          = int(top_k),
            top_p          = float(top_p),
        )
    elapsed = time.perf_counter() - t0

    new_token_ids  = out_ids[0][len(prompt_tokens):].tolist()
    generated_text = ENC.decode(new_token_ids)
    n_generated    = len(new_token_ids)

    stats = (
        f"Generated {n_generated} tokens in {elapsed:.1f}s  "
        f"({n_generated/elapsed:.0f} tok/s)  ·  "
        f"Context used: {len(prompt_tokens) + n_generated}/{block_size} tokens"
        + (f"  ·  ⚠ capped at {max_new} (context limit)" if max_new < int(max_new_tokens) else "")
    )

    status = f"Prompt: {len(prompt_tokens)} tokens"
    return _render_html(prompt.strip(), generated_text, stats), status


def count_prompt_tokens(prompt: str) -> str:
    if not prompt:
        return "0 tokens"
    n     = len(ENC.encode_ordinary(prompt))
    limit = MODEL_CONFIG.block_size if MODEL_CONFIG else 512
    colour = "red" if n > limit * 0.9 else ("orange" if n > limit * 0.7 else "inherit")
    return f'<span style="color:{colour}">{n} / {limit} tokens used</span>'


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLE_PROMPTS = [
    "The history of artificial intelligence began",
    "Scientists recently discovered that",
    "In the late 19th century, the industrial revolution",
    "The Roman Empire fell due to",
    "Quantum mechanics describes the behaviour of",
    "The first moon landing in 1969",
    "According to recent research in neuroscience,",
    "The development of the internet",
]

CUSTOM_CSS = """
.param-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
    background: var(--background-fill-secondary);
}
.preset-row button { font-size: 13px !important; }
.generate-btn { font-size: 16px !important; font-weight: 600 !important; }
.model-selector-row {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
    align-items: center;
}
"""


def _model_info_md(meta: dict | None) -> str:
    """Single-line markdown summary of the active model."""
    if meta is None:
        return "_No model loaded_"
    val_loss  = meta.get("val_loss")
    ppl_str   = f"  |  perplexity {math.exp(val_loss):.0f}" if val_loss else ""
    loss_str  = f"  |  val loss {val_loss:.3f}" if val_loss else ""
    dev_icon  = "🍎" if "mps" in meta["device"] else ("⚡" if "cuda" in meta["device"] else "🖥")
    size_name = meta.get("size", "?")
    pos_str   = "RoPE" if meta.get("use_rope") else f"AbsPos"
    ctx_str   = (f"context {meta['block_size']} tokens (trained), "
                 f"up to {meta['block_size']*4} with RoPE"
                 if meta.get("use_rope")
                 else f"context {meta['block_size']} tokens")
    return (
        f"**Active:** `{size_name}` [{pos_str}]  |  "
        f"**{meta['params']/1e6:.0f}M params**  |  "
        f"step {meta['step']:,}{loss_str}{ppl_str}  |  "
        f"{dev_icon} {meta['device']}  |  "
        f"{ctx_str}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# BUILD UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui(available: list[dict]) -> gr.Blocks:
    """
    available: list of model dicts from discover_models().
    The first model in the list is pre-loaded into globals before build_ui is called.
    """
    # Dropdown: label is human-readable, value is the dir_name key
    choices      = [(_model_label(m), m['dir_name']) for m in available]
    default_dir  = available[-1]['dir_name'] if available else None

    with gr.Blocks(title="Personal GPT") as demo:

        # ── Title ─────────────────────────────────────────────────────────────
        gr.Markdown("# Personal GPT")

        # ── Model selector ─────────────────────────────────────────────────────
        with gr.Row(elem_classes=["model-selector-row"]):
            model_dropdown = gr.Dropdown(
                choices     = choices,
                value       = default_dir,
                label       = "Model",
                scale       = 2,
                min_width   = 240,
                interactive = True,
            )
            load_btn = gr.Button("Load model", scale=1, size="sm", variant="secondary")
            model_info = gr.Markdown(
                value = _model_info_md(META),
                scale = 6,
            )

        def switch_model(dir_name: str):
            """Hot-swap the active model without restarting the app."""
            global MODEL, MODEL_CONFIG, META
            if dir_name is None:
                return _model_info_md(META)
            try:
                MODEL, MODEL_CONFIG, META = load_model_by_dir(dir_name)
                return _model_info_md(META)
            except FileNotFoundError as e:
                return f"⚠ {e}"

        load_btn.click(fn=switch_model, inputs=model_dropdown, outputs=model_info)

        gr.Markdown("---")

        # ── Main two-column layout ─────────────────────────────────────────────
        with gr.Row(equal_height=False):

            # ── LEFT: inputs + controls ───────────────────────────────────────
            with gr.Column(scale=4, min_width=320):

                prompt_box = gr.Textbox(
                    label="Prompt",
                    placeholder=(
                        "Type the start of a sentence and the model will continue it...\n\n"
                        "  e.g.  The history of artificial intelligence began"
                    ),
                    lines=6,
                    value="The history of artificial intelligence began",
                )

                token_counter = gr.HTML(
                    value='<span style="color:#888; font-size:12px;">0 / 512 tokens used</span>',
                    label="",
                )
                prompt_box.change(
                    fn=count_prompt_tokens,
                    inputs=prompt_box,
                    outputs=token_counter,
                )

                generate_btn = gr.Button(
                    "Generate →",
                    variant="primary",
                    size="lg",
                    elem_classes=["generate-btn"],
                )

                gr.Markdown("---")
                gr.Markdown("### Parameters")

                max_tokens_sl = gr.Slider(
                    minimum=20, maximum=500, value=200, step=10,
                    label="Max new tokens  (≈ 100 tokens per 75 words)",
                    info="How many tokens to generate after your prompt",
                )
                temperature_sl = gr.Slider(
                    minimum=0.1, maximum=2.0, value=0.8, step=0.05,
                    label="Temperature",
                    info="Low = focused & repetitive │ High = creative & surprising",
                )
                with gr.Row():
                    top_k_sl = gr.Slider(
                        minimum=1, maximum=200, value=40, step=1,
                        label="Top-K",
                        info="Only sample from the K most likely next tokens",
                    )
                    top_p_sl = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.9, step=0.05,
                        label="Top-P  (nucleus)",
                        info="Keep tokens covering P% of the probability mass",
                    )

                gr.Markdown("**Presets**")
                with gr.Row(elem_classes=["preset-row"]):
                    btn_cons = gr.Button("Conservative", size="sm")
                    btn_bal  = gr.Button("Balanced ✓",   size="sm")
                    btn_cre  = gr.Button("Creative",      size="sm")
                    btn_wild = gr.Button("Wild",           size="sm")

                btn_cons.click(fn=lambda: (0.5, 20, 0.8),  outputs=[temperature_sl, top_k_sl, top_p_sl])
                btn_bal.click( fn=lambda: (0.8, 40, 0.9),  outputs=[temperature_sl, top_k_sl, top_p_sl])
                btn_cre.click( fn=lambda: (1.1, 60, 0.95), outputs=[temperature_sl, top_k_sl, top_p_sl])
                btn_wild.click(fn=lambda: (1.5, 100, 1.0), outputs=[temperature_sl, top_k_sl, top_p_sl])

            # ── RIGHT: output panel ───────────────────────────────────────────
            with gr.Column(scale=6, min_width=400):
                gr.Markdown("### Output")

                output_html = gr.HTML(
                    value=(
                        '<div style="padding:16px; border:1px solid #e0e0e0; border-radius:8px; '
                        'min-height:200px; color:#aaa; font-style:italic; font-family:Georgia,serif;">'
                        'Generated text will appear here…</div>'
                    ),
                )

                with gr.Row():
                    clear_btn = gr.Button("Clear", size="sm", variant="secondary")

                clear_btn.click(
                    fn=lambda: (
                        "",
                        '<div style="padding:16px; border:1px solid #e0e0e0; border-radius:8px; '
                        'min-height:200px; color:#aaa; font-style:italic; font-family:Georgia,serif;">'
                        'Generated text will appear here…</div>',
                        '<span style="color:#888; font-size:12px;">0 / 512 tokens used</span>',
                    ),
                    outputs=[prompt_box, output_html, token_counter],
                )

        # ── Example prompts ───────────────────────────────────────────────────
        gr.Markdown("---")
        gr.Markdown("### Example prompts  *(click to load)*")
        gr.Examples(
            examples=[[p] for p in EXAMPLE_PROMPTS],
            inputs=prompt_box,
            label="",
            examples_per_page=8,
        )

        # ── How it works ──────────────────────────────────────────────────────
        gr.Markdown("---")
        with gr.Accordion("How does this work?", open=False):
            gr.Markdown("""
### The generation pipeline

**1. Tokenization**
Your text is split into BPE subword tokens by GPT-2's tokenizer (50,257 vocab).
`"artificial intelligence"` → subword tokens → integer IDs

**2. Embedding**
Each token ID maps to a learned vector. Position embeddings are added:
`input = token_embedding + position_embedding`

**3. Transformer blocks**
Each block runs attention (every token looks at all previous tokens) then a
feed-forward MLP, with residual connections and LayerNorm for stability.

**4. Language model head**
The final vector for the last token is projected to 50,257 logits → probability
distribution → one token is sampled.

**5. Autoregressive loop**
Append that token, run again, repeat `max_new_tokens` times.

---

### Generation parameters

| Parameter | Effect |
|---|---|
| **Temperature** | Sharpens (↓) or flattens (↑) the probability distribution |
| **Top-K** | Only sample from the K most likely next tokens |
| **Top-P** | Keep tokens covering P% of cumulative probability |

**Why does early training produce gibberish?**
At step 0, the model is random — loss ≈ ln(50257) ≈ 10.8.
Readable sentences typically emerge around 10,000–20,000 steps.
""")

        # ── Wire generate ─────────────────────────────────────────────────────
        inputs  = [prompt_box, max_tokens_sl, temperature_sl, top_k_sl, top_p_sl]
        outputs = [output_html, token_counter]

        generate_btn.click(fn=generate_text, inputs=inputs, outputs=outputs)
        prompt_box.submit( fn=generate_text, inputs=inputs, outputs=outputs)

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Scanning for trained models...")

    available = discover_models()

    if not available:
        print(
            "\nNo trained models found in ./checkpoints/\n"
            "Train one first, for example:\n"
            "  python train.py --size nano    (~15 min)\n"
            "  python train.py --size tiny    (~1-2 hrs)\n"
            "  python train.py                (full medium, ~5 days)\n"
        )
        raise SystemExit(1)

    print(f"Found {len(available)} model(s):")
    for m in available:
        pos = "RoPE" if m['use_rope'] else "AbsPos"
        print(f"  {m['dir_name']:16s}  [{pos}]  {m['params']/1e6:.0f}M params  step {m['step']:,}  {m['ckpt_path']}")

    # Pre-load the largest available model (last in list)
    first = available[-1]
    print(f"\nLoading '{first['dir_name']}' model...")
    MODEL, MODEL_CONFIG, META = load_model_by_dir(first['dir_name'])

    print("\nStarting Gradio UI...")
    print("Open: http://localhost:7860\n")

    demo = build_ui(available)
    demo.launch(
        server_name = "localhost",
        server_port = 7860,
        share       = False,
        inbrowser   = True,
        show_error  = True,
        theme       = gr.themes.Soft(),
        css         = CUSTOM_CSS,
    )
