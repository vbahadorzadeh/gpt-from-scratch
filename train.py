"""
train.py — Training Script for the GPT Language Model

TRAINING TECHNIQUES USED:
──────────────────────────────────────────────────────────────────────────────
1. AdamW Optimizer
   Adam = Adaptive Moment Estimation. Tracks running mean and variance
   of gradients per parameter. AdamW = decoupled weight decay (more correct
   than original Adam which applies WD through the gradient).

2. Cosine Learning Rate Schedule + Linear Warmup
   • Warmup: start with tiny LR, ramp up over 2000 steps
     (prevents large parameter updates before embeddings are stable)
   • Cosine decay: smoothly reduce LR from max → min
     (helps model settle into sharper minima)

3. Gradient Clipping
   Cap gradient norm at 1.0. Prevents "exploding gradients" where a single
   bad batch sends parameters flying off to infinity. Crucial for Transformers.

4. Gradient Accumulation
   Train with small batch (fits in memory) but accumulate gradients over
   N micro-steps before updating. Simulates a larger "effective batch size."
   Effective batch = batch_size × grad_accum_steps = 8 × 8 = 64 sequences.

5. Mixed Precision Training (bfloat16)
   Use 16-bit floats for forward pass (faster, less memory).
   Keep master weights in 32-bit for the optimizer (numerical stability).
   bfloat16 has same exponent range as float32 — safe, no loss scaling needed.

6. Periodic Evaluation + Best Model Saving
   Every N steps, compute validation loss. Save the checkpoint with best val loss.
   This prevents overfitting — we use the best model, not the final one.

7. Checkpoint Resume
   Save model + optimizer state every N steps. If training crashes, resume from
   latest checkpoint (don't start over!). Essential for long training runs.

ESTIMATED TRAINING TIME ON M3 PRO:
   ~1-3 steps/second depending on settings
   50,000 steps ≈ 5-14 hours
   For quick testing, use: python train.py --quick
   (trains 500 steps on a tiny subset — runs in ~5 minutes)
"""

import os
import sys
import json
import math
import time
import argparse
import threading
import tiktoken
import torch
import psutil
from contextlib import nullcontext

from model import GPT, GPTConfig
from dataset import prepare_dataset, get_dataloaders


# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

# ── Model ────────────────────────────────────────────────────────────────────
VOCAB_SIZE  = 50_257   # GPT-2 BPE vocabulary
DROPOUT     = 0.1      # Dropout rate during training

# Model size presets — pick with: python train.py --size nano|tiny|small|medium
#
# WHY VOCAB EMBEDDING SETS THE FLOOR:
# The token embedding table is vocab_size × n_embd parameters.
# With GPT-2's 50K vocab, even n_embd=96 gives 50K×96 = 4.8M params in embeddings
# alone — so a true "1M param" model is impossible with this tokenizer.
#
# Params formula (approx): vocab_size×n_embd + n_layer×12×n_embd²
#
#  Size    n_embd  heads  layers  block   ~params  default steps  ETA (M3 Pro)
#  ------  ------  -----  ------  -----   -------  -------------  ------------
#  nano       96      4      2     128      ~5M         5,000       ~15 min
#  tiny      256      4      4     256     ~16M        10,000       ~1–2 hrs
#  small     512      8      6     512     ~45M        20,000       ~1.5 days
#  medium    768     12      8     512     ~96M        50,000       ~5 days
MODEL_SIZES = {
    'nano':   dict(n_embd=96,  n_head=4,  n_layer=2, block_size=128, batch_size=32, max_iters=5_000),
    'tiny':   dict(n_embd=256, n_head=4,  n_layer=4, block_size=256, batch_size=24, max_iters=10_000),
    'small':  dict(n_embd=512, n_head=8,  n_layer=6, block_size=512, batch_size=16, max_iters=20_000),
    'medium': dict(n_embd=768, n_head=12, n_layer=8, block_size=512, batch_size=16, max_iters=50_000),
}

# ── Training ─────────────────────────────────────────────────────────────────
GRAD_ACCUM_STEPS  = 4    # Micro-steps before optimizer update
                          # Effective batch = batch_size × GRAD_ACCUM_STEPS sequences
EVAL_INTERVAL     = 1_000    # Evaluate on validation set every N steps
SAVE_INTERVAL     = 2_500    # Save checkpoint every N steps
LOG_INTERVAL      = 50       # Print loss every N steps
EVAL_STEPS        = 50       # Number of batches to use for validation estimate

# ── Optimizer ────────────────────────────────────────────────────────────────
LEARNING_RATE = 3e-4    # Peak learning rate (3e-4 is a good default for AdamW)
MIN_LR        = 3e-5    # Minimum LR (cosine schedule decays to this = 10% of max)
WARMUP_ITERS  = 2_000   # Steps for linear warmup
WEIGHT_DECAY  = 0.1     # L2 regularization strength
GRAD_CLIP     = 1.0     # Maximum gradient norm

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = "./data"
# CHECKPOINT_DIR is set per-size inside train() so each size keeps separate checkpoints


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE SELECTION
# ─────────────────────────────────────────────────────────────────────────────

def get_device():
    """
    Select the best available compute device.

    Priority: CUDA (NVIDIA GPU) > MPS (Apple Silicon GPU) > CPU

    MPS = Metal Performance Shaders — Apple's GPU framework.
    PyTorch routes tensor operations through Apple's GPU automatically.
    On M3 Pro, this gives significant speedup over CPU for matrix operations.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Device: CUDA — {gpu_name} ({gpu_mem:.0f}GB VRAM)")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device: MPS (Apple Silicon GPU)")
        print("  Tip: MPS runs in the same unified memory pool as CPU.")
        print("  M3 Pro has 18-36GB — plenty for this 100M model.")
    else:
        device = torch.device("cpu")
        print("Device: CPU (training will be slow — expect ~10× slower than MPS)")

    return device


# ─────────────────────────────────────────────────────────────────────────────
# LEARNING RATE SCHEDULE
# ─────────────────────────────────────────────────────────────────────────────

def get_lr(step: int, max_iters: int = 50_000) -> float:
    """
    Cosine learning rate schedule with linear warmup.

    Why this specific shape?
    ──────────────────────────────────────────────────────────────────
    • Linear warmup (steps 0 → warmup_iters):
      Early in training, model weights are random and gradients are noisy.
      Starting with a tiny LR prevents erratic parameter updates that could
      send the model into a bad region from which recovery is slow.

    • Cosine decay (warmup_iters → max_iters):
      As training progresses, the model approaches a good solution.
      We want to take smaller steps to avoid overshooting minima.
      Cosine is smooth (no sharp transitions) and empirically beats linear decay.

    Visual representation:
         max_lr ─────╮
                    / ╰────────────╮
                   /               ╰──────────╮
         min_lr──╯                             ╰──────
                  │←warmup→│←── cosine decay ──────→│
                  0       2k                       50k
    """
    # Phase 1: Linear warmup
    if step < WARMUP_ITERS:
        return LEARNING_RATE * (step + 1) / WARMUP_ITERS

    # Phase 3: Past max_iters, stay at minimum
    if step >= max_iters:
        return MIN_LR

    # Phase 2: Cosine decay from max_lr to min_lr
    decay_ratio = (step - WARMUP_ITERS) / (max_iters - WARMUP_ITERS)
    # cos(π) = -1, so this goes from 1.0 → 0.0 over the decay phase
    cosine_coefficient = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + cosine_coefficient * (LEARNING_RATE - MIN_LR)


# ─────────────────────────────────────────────────────────────────────────────
# OPTIMIZER SETUP
# ─────────────────────────────────────────────────────────────────────────────

def configure_optimizer(model: GPT) -> torch.optim.AdamW:
    """
    Configure AdamW optimizer with correct weight decay application.

    WHAT IS WEIGHT DECAY?
    Adds a penalty to the loss proportional to the squared magnitude of weights:
      Loss_total = Loss_data + λ/2 × Σ(w²)
    This discourages large weights, acting as regularization.
    Effectively "shrinks" weights toward zero each step.

    WHY DECOUPLED (AdamW vs Adam)?
    Original Adam applies weight decay through the gradient, which interacts
    badly with adaptive learning rates. AdamW applies weight decay directly
    to the weights (after the Adam update), which is the mathematically
    correct formulation. Empirically improves results.

    WHERE NOT TO APPLY WEIGHT DECAY:
    • 1D parameters (biases, LayerNorm γ/β): these are scalar corrections,
      not "real" weights — decaying them hurts training
    • Embedding vectors: not decayed by convention (separately regularized
      by the model's structure)
    """
    # Separate parameters by dimensionality
    # 2D+ = weight matrices (Linear, Embedding) → apply decay
    # 1D  = biases, LayerNorm scales/shifts → no decay
    decay_params    = [p for n, p in model.named_parameters()
                       if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and p.dim() < 2]

    n_decay    = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    print(f"\nOptimizer parameter groups:")
    print(f"  Weight decay (matrices):  {n_decay:,} params")
    print(f"  No weight decay (1D):     {n_no_decay:,} params")

    param_groups = [
        {'params': decay_params,    'weight_decay': WEIGHT_DECAY},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=LEARNING_RATE,
        # β1=0.9: momentum for gradient direction (standard)
        # β2=0.95: momentum for gradient magnitude (GPT-3 uses 0.95, not 0.999)
        #   Lower β2 makes the optimizer respond faster to changes in gradient variance
        betas=(0.9, 0.95),
        eps=1e-8,  # numerical stability in Adam's denominator
        fused=False,  # fused=True is CUDA-only, won't work on MPS
    )
    return optimizer


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def estimate_loss(model, val_loader, device, ctx, eval_steps=100):
    """
    Estimate validation loss and perplexity.

    @torch.no_grad():
    Disables gradient tracking during this function. Since we only need the
    forward pass (no backprop), this:
    - Saves ~50% memory (no need to store activations for backward pass)
    - Runs ~30% faster

    PERPLEXITY:
    perplexity = exp(cross_entropy_loss)

    Intuition: "How many equally likely next-token choices does the model
    effectively consider at each step?"
    • Perfect model:  perplexity = 1 (always knows the next token)
    • Random model:   perplexity ≈ 50,257 (one of the full vocabulary)
    • Good LLM:       perplexity 20-50 on general English text
    • After 10k steps on WikiText-103, expect ~200-500 (still learning)
    • After 50k steps, expect <100 if training is going well
    """
    model.eval()
    losses = []

    for i, (x, y) in enumerate(val_loader):
        if i >= eval_steps:
            break
        x, y = x.to(device), y.to(device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())

    avg_loss   = sum(losses) / len(losses)
    perplexity = math.exp(min(avg_loss, 20))  # cap at exp(20) to avoid overflow display

    model.train()
    return avg_loss, perplexity


# ─────────────────────────────────────────────────────────────────────────────
# TIMING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def format_duration(seconds: float) -> str:
    """Convert seconds to a human-readable string like '2h 34m' or '47m 12s'."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{m}m {s:02d}s"
    elif seconds < 86400:
        h, rem = divmod(seconds, 3600)
        m = rem // 60
        return f"{h}h {m:02d}m"
    else:
        d, rem = divmod(seconds, 86400)
        h = rem // 3600
        return f"{d}d {h:02d}h"


def benchmark_step_time(model, train_loader, optimizer, device, ctx,
                        grad_accum_steps: int, n_warmup: int = 3, n_measure: int = 5) -> float:
    """
    Measure real step time by running actual training steps on this hardware.

    WHY BENCHMARK INSTEAD OF ESTIMATE?
    Theoretical FLOP counts don't account for:
    - Memory bandwidth bottlenecks (often the real limiter)
    - MPS kernel compilation on first runs (JIT warm-up)
    - Data loading overhead
    - Gradient accumulation loop overhead
    - Python interpreter overhead

    We run n_warmup steps first to let MPS compile its Metal shaders,
    then time n_measure steps for an accurate estimate.
    """
    print("\nBenchmarking step time on your hardware...")
    print(f"  Running {n_warmup} warmup steps (MPS kernel compilation)...")

    train_iter = iter(train_loader)

    def run_one_step():
        nonlocal train_iter  # nonlocal must be at the top of the function
        optimizer.zero_grad()
        for _ in range(grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x, y = x.to(device), y.to(device)
            with ctx:
                _, loss = model(x, y)
            (loss / grad_accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        # Synchronize device so timing is accurate (MPS is async by default)
        if device.type == 'mps':
            torch.mps.synchronize()
        elif device.type == 'cuda':
            torch.cuda.synchronize()

    # Warmup: MPS compiles Metal shaders on the first few runs
    # These steps are always slower — don't include them in the measurement
    for _ in range(n_warmup):
        run_one_step()

    print(f"  Measuring {n_measure} timed steps...")
    times = []
    for _ in range(n_measure):
        t0 = time.perf_counter()
        run_one_step()
        times.append(time.perf_counter() - t0)

    avg = sum(times) / len(times)
    print(f"  Step time: {avg:.2f}s  (min {min(times):.2f}s, max {max(times):.2f}s)")
    return avg


def print_time_estimate(step_time: float, start_step: int, max_iters: int,
                        tokens_per_step: int):
    """Print a detailed training time estimate based on measured step speed."""
    steps_remaining = max_iters - start_step
    total_seconds   = steps_remaining * step_time
    tokens_total    = max_iters * tokens_per_step

    # Milestone estimates (absolute time from now)
    milestones = [
        (1_000,  "model starts forming vocabulary patterns"),
        (5_000,  "grammatical sentences begin to appear"),
        (10_000, "coherent paragraphs on familiar topics"),
        (20_000, "solid Wikipedia-style writing"),
        (50_000, "full training complete"),
    ]

    print(f"\n{'='*60}")
    print(f"TIME ESTIMATE (based on measured {step_time:.2f}s/step)")
    print(f"{'='*60}")
    print(f"  Steps remaining:   {steps_remaining:,}")
    print(f"  Total tokens seen: {tokens_total/1e6:.0f}M (at completion)")
    print(f"  Speed:             {tokens_per_step/step_time/1000:.1f}K tokens/sec")
    print(f"  Total time:        {format_duration(total_seconds)}")
    print()
    print(f"  Milestone estimates from now:")
    for target_step, description in milestones:
        if target_step <= max_iters and target_step > start_step:
            secs = (target_step - start_step) * step_time
            print(f"    step {target_step:>6,}  ({format_duration(secs):>8})  — {description}")
    print(f"{'='*60}")
    print(f"  Tip: Press Ctrl+C any time — progress is saved every")
    print(f"       {SAVE_INTERVAL} steps. Resume with: python train.py")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# LIVE SYSTEM MONITOR
# ─────────────────────────────────────────────────────────────────────────────

class LiveMonitor:
    """
    Prints CPU%, RAM, and MPS (GPU) memory live every second using \\r
    (carriage return) — the line rewrites itself in-place without scrolling.

    HOW \\r WORKS:
    A normal print() ends with \\n (newline) → cursor moves to next line.
    \\r (carriage return) moves the cursor back to the START of the current
    line without advancing. So the next write overwrites what was there.
    This gives a "live dashboard" effect with no scroll.

    APPLE SILICON NOTE:
    MPS (Metal Performance Shaders) uses UNIFIED memory — the same physical
    RAM is shared between CPU and GPU. There's no separate VRAM.
    - psutil shows total system RAM (includes both CPU and GPU usage)
    - torch.mps.current_allocated_memory() shows what PyTorch has on the GPU
    - torch.mps.driver_allocated_memory() shows total reserved by the GPU driver
    Apple doesn't expose GPU utilisation % via any public Python API,
    so we show memory as the closest proxy.

    THREAD SAFETY:
    A Lock prevents the monitor thread and the main training thread from
    writing to stdout simultaneously, which would garble the output.
    """

    def __init__(self, device: torch.device, shared: dict,
                 max_iters: int, tokens_per_step: int):
        self.device         = device
        self.shared         = shared          # mutable dict updated by training loop
        self.max_iters      = max_iters
        self.tokens_per_step = tokens_per_step

        self._stop     = threading.Event()
        self._lock     = threading.Lock()
        self._width    = 0                    # track current \\r line width for clearing
        self._thread   = threading.Thread(target=self._run, daemon=True)

    def start(self):
        # Prime psutil CPU counter — first call always returns 0.0, so discard it
        psutil.cpu_percent(interval=None)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)
        # Clear the last status line so normal output isn't confused by leftover text
        with self._lock:
            sys.stdout.write('\r' + ' ' * self._width + '\r')
            sys.stdout.flush()

    def log(self, *lines: str):
        """
        Print one or more log lines safely.

        The monitor's \\r line sits at the bottom. Before printing a normal
        log line (with \\n), we clear the \\r line with spaces so there's no
        leftover text, then print normally. The monitor thread immediately
        redraws the status line on the next 1-second tick.
        """
        with self._lock:
            # Erase the current status line
            sys.stdout.write('\r' + ' ' * self._width + '\r')
            for line in lines:
                sys.stdout.write(line + '\n')
            self._width = 0
            sys.stdout.flush()

    def _collect(self) -> dict:
        """Gather system metrics. All values are safe to call from any thread."""
        mem = psutil.virtual_memory()
        stats = {
            'cpu_pct':      psutil.cpu_percent(interval=None),
            'ram_used_gb':  mem.used  / 1e9,
            'ram_total_gb': mem.total / 1e9,
            'ram_pct':      mem.percent,
        }
        if self.device.type == 'mps':
            # Bytes PyTorch has allocated on the MPS device (active tensors)
            stats['gpu_alloc_gb']  = torch.mps.current_allocated_memory() / 1e9
            # Bytes the MPS driver has reserved (includes fragmentation buffer)
            stats['gpu_driver_gb'] = torch.mps.driver_allocated_memory()  / 1e9
        elif self.device.type == 'cuda':
            stats['gpu_alloc_gb']    = torch.cuda.memory_allocated()  / 1e9
            stats['gpu_reserved_gb'] = torch.cuda.memory_reserved()   / 1e9
        return stats

    def _build_line(self, stats: dict) -> str:
        """Compose the one-line status string."""
        step_times = self.shared.get('step_times', [])
        step       = self.shared.get('step', 0)
        loss       = self.shared.get('loss', float('nan'))
        lr         = self.shared.get('lr', float('nan'))
        grad_norm  = self.shared.get('grad_norm', float('nan'))

        # ── Progress bar ─────────────────────────────────────────────────────
        pct     = step / self.max_iters * 100 if self.max_iters > 0 else 0
        bar_len = 12
        filled  = int(bar_len * pct / 100)
        bar     = '█' * filled + '░' * (bar_len - filled)

        # ── Speed + ETA (from rolling average over last 20 steps) ─────────────
        if step_times:
            avg_time  = sum(step_times[-20:]) / len(step_times[-20:])
            remaining = (self.max_iters - step) * avg_time
            speed     = self.tokens_per_step / avg_time
            eta_str   = format_duration(remaining)
            spd_str   = f"{speed/1000:.1f}K tok/s"
        else:
            eta_str = "--"
            spd_str = "--"

        # ── CPU ───────────────────────────────────────────────────────────────
        cpu_str = f"CPU {stats['cpu_pct']:3.0f}%"

        # ── GPU (MPS or CUDA) ─────────────────────────────────────────────────
        if 'gpu_alloc_gb' in stats and 'gpu_driver_gb' in stats:
            gpu_str = f"GPU {stats['gpu_alloc_gb']:.1f}/{stats['gpu_driver_gb']:.1f}GB"
        elif 'gpu_alloc_gb' in stats and 'gpu_reserved_gb' in stats:
            gpu_str = f"GPU {stats['gpu_alloc_gb']:.1f}/{stats['gpu_reserved_gb']:.1f}GB"
        else:
            gpu_str = "GPU N/A"

        # ── RAM ───────────────────────────────────────────────────────────────
        ram_str = f"RAM {stats['ram_used_gb']:.1f}/{stats['ram_total_gb']:.0f}GB"

        loss_str     = f"loss {loss:.3f}"     if loss == loss     else "loss --"
        lr_str       = f"lr {lr:.1e}"         if lr == lr         else ""
        grad_str     = f"|g| {grad_norm:.2f}" if grad_norm == grad_norm else ""
        step_str     = f"{step}/{self.max_iters}"

        return (
            f"  {step_str} [{bar}] {pct:3.0f}%"
            f"  {loss_str}  {lr_str}  {grad_str}"
            f"  {cpu_str}  {gpu_str}  {ram_str}"
            f"  ETA {eta_str}  {spd_str}"
        )

    def _run(self):
        while not self._stop.wait(1.0):
            try:
                stats = self._collect()
                line  = self._build_line(stats)
                with self._lock:
                    # Overwrite previous line — pad with spaces to erase any
                    # leftover characters if this line is shorter than the last
                    pad = max(0, self._width - len(line))
                    sys.stdout.write('\r' + line + ' ' * pad)
                    sys.stdout.flush()
                    self._width = len(line)
            except Exception:
                pass  # never crash the training run due to a monitor error


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE GENERATION (to see model progress during training)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def sample_text(model, device, prompt="The history of", max_new_tokens=100):
    """
    Generate a text sample to monitor training progress.
    Early in training: random-looking text.
    Later: coherent sentences with real vocabulary.
    """
    enc = tiktoken.get_encoding("gpt2")
    model.eval()

    tokens = enc.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)

    output = model.generate(x, max_new_tokens=max_new_tokens,
                            temperature=0.8, top_k=40)
    text = enc.decode(output[0].tolist())

    model.train()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _save_meta(ckpt_dir: str, size: str, step: int, config, val_loss, best_val_loss):
    """Write a tiny meta.json beside the checkpoint so the UI can discover models
    without loading the full weight tensors (which can be hundreds of MB each)."""
    data = {
        'size':          size,
        'step':          step,
        'val_loss':      float(val_loss)       if val_loss       is not None else None,
        'best_val_loss': float(best_val_loss)  if best_val_loss  != float('inf') else None,
        'config':        config.__dict__,
    }
    with open(os.path.join(ckpt_dir, 'meta.json'), 'w') as f:
        json.dump(data, f, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train(size: str = 'medium', quick_mode: bool = False, use_rope: bool = False):
    """
    Main training function.

    THE TRAINING LOOP IN PSEUDOCODE:
    ──────────────────────────────────────────────────────────────────
    for each step:
        for each micro-step in grad_accum_steps:
            x, y = get_next_batch()
            logits = model(x)              # forward pass
            loss   = cross_entropy(logits, y) / grad_accum_steps
            loss.backward()               # compute gradients
        clip_gradients(max_norm=1.0)      # safety
        optimizer.step()                  # update weights
        optimizer.zero_grad()             # reset gradients

        if step % eval_interval == 0:
            val_loss = evaluate(val_set)
            save_best_checkpoint(val_loss)

        if step % save_interval == 0:
            save_latest_checkpoint(step)
    ──────────────────────────────────────────────────────────────────
    """
    # Separate checkpoint dirs for RoPE vs absolute-position models of the same size
    # so they never conflict (they have different weight shapes / keys).
    CHECKPOINT_DIR = os.path.join("./checkpoints", f"{size}-rope" if use_rope else size)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = get_device()

    # ── Mixed Precision Setup ────────────────────────────────────────────────
    # bfloat16: brain float 16-bit format
    #   - Same exponent range as float32 (avoids overflow/underflow)
    #   - Half the memory of float32
    #   - Hardware support on M2/M3 and NVIDIA Ampere+
    #   - No loss scaling needed (unlike float16 which has narrow exponent range)
    if device.type in ('cuda', 'mps'):
        dtype = torch.bfloat16
        try:
            ctx = torch.autocast(device_type=device.type, dtype=dtype)
            print(f"Mixed precision: bfloat16 autocast enabled")
        except Exception:
            # Fallback if autocast not supported (older PyTorch)
            ctx = nullcontext()
            print("Mixed precision: not available, using float32")
    else:
        ctx = nullcontext()
        print("Mixed precision: disabled (CPU training)")

    # ── Model size + training duration ───────────────────────────────────────
    # --size controls the architecture (n_embd, n_layer, block_size, batch_size)
    # --quick overrides max_iters to 500 for any size (smoke-test / setup check)
    size_cfg   = MODEL_SIZES[size]
    n_embd     = size_cfg['n_embd']
    n_head     = size_cfg['n_head']
    n_layer    = size_cfg['n_layer']
    block_size = size_cfg['block_size']
    batch_size = size_cfg['batch_size']
    max_iters  = 500 if quick_mode else size_cfg['max_iters']

    approx_params = VOCAB_SIZE * n_embd + n_layer * 12 * n_embd ** 2
    pos_label     = "RoPE (extensible)" if use_rope else f"AbsPos (max={block_size})"
    mode_label = (
        f"SIZE={size.upper()}  ~{approx_params/1e6:.0f}M params  "
        f"{'QUICK — 500 steps' if quick_mode else f'{max_iters:,} steps'}  "
        f"context={block_size}  pos={pos_label}"
    )
    print(f"\n{mode_label}")

    prepare_dataset(DATA_DIR, block_size)

    # PERFORMANCE: DataLoader workers run in separate processes, loading the
    # NEXT batch from disk while the GPU is still computing the CURRENT batch.
    # This "pipeline" eliminates the data-loading gap between steps.
    # Workers only handle CPU numpy arrays — they never touch MPS, so they're safe.
    # Quick mode keeps 0 workers (batch is tiny, overhead not worth it).
    num_dl_workers = 0 if quick_mode else 4
    train_loader, val_loader = get_dataloaders(
        data_dir    = DATA_DIR,
        block_size  = block_size,
        batch_size  = batch_size,
        num_workers = num_dl_workers,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    print("\nInitializing model...")
    config = GPTConfig(
        vocab_size  = VOCAB_SIZE,
        block_size  = block_size,
        n_embd      = n_embd,
        n_head      = n_head,
        n_layer     = n_layer,
        dropout     = DROPOUT,
        use_rope    = use_rope,
    )
    model = GPT(config).to(device)

    # ── Optimizer ────────────────────────────────────────────────────────────
    optimizer = configure_optimizer(model)

    # ── Resume from checkpoint (MUST happen before torch.compile) ────────────
    # torch.compile() wraps the model in OptimizedModule, which prefixes every
    # parameter name with "_orig_mod." — e.g. "transformer.wte.weight" becomes
    # "_orig_mod.transformer.wte.weight". A checkpoint saved from an uncompiled
    # model uses the plain names, so load_state_dict() would fail if we compile
    # first. Loading weights into the raw model first avoids the key mismatch.
    start_step    = 0
    best_val_loss = float('inf')
    latest_ckpt   = os.path.join(CHECKPOINT_DIR, "latest.pt")

    if os.path.exists(latest_ckpt):
        print(f"\nResuming from checkpoint: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)

        # Validate architecture compatibility before loading weights.
        # With absolute position embeddings, block_size determines the shape of
        # wpe (the position table), so a mismatch causes a RuntimeError.
        # With RoPE there is no wpe, so block_size is just a training hyperparameter
        # and can differ between runs safely — we skip that check.
        ckpt_cfg = ckpt.get('config', {})
        mismatches = []
        keys = ['n_embd', 'n_head', 'n_layer', 'vocab_size', 'use_rope']
        # block_size only affects weight shapes for absolute-position models
        if not ckpt_cfg.get('use_rope', False):
            keys.append('block_size')
        for key in keys:
            ckpt_val    = ckpt_cfg.get(key)
            current_val = getattr(config, key, None)
            if ckpt_val is not None and ckpt_val != current_val:
                mismatches.append(f"  {key}: checkpoint={ckpt_val}, current={current_val}")

        if mismatches:
            print("  ⚠ Checkpoint architecture differs from current config:")
            for m in mismatches:
                print(m)
            print("  Skipping checkpoint — starting from scratch.")
            print("  (Delete checkpoints/ to suppress this message.)")
        else:
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            start_step    = ckpt['step']
            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            print(f"  Resumed from step {start_step}")

    # ── torch.compile() — biggest single speed-up ─────────────────────────────
    # MUST run after checkpoint loading (see comment above).
    #
    # torch.compile() traces the model's computation graph, then uses the
    # TorchInductor compiler to:
    #   1. Fuse multiple operations into single GPU kernels (e.g. LayerNorm + Dropout)
    #   2. Eliminate redundant memory reads/writes
    #   3. Generate optimised Metal shaders for MPS
    #
    # First 2-3 steps are SLOW (compilation happens lazily on first forward pass).
    # After that, expect 20-40% speedup on MPS.
    # mode='default' — balanced; 'reduce-overhead' fuses more aggressively.
    # Skipped in quick mode (too few steps to amortise compilation cost).
    if not quick_mode and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile() — first few steps will pause...")
        try:
            model = torch.compile(model, mode='default')
            print("  torch.compile() ready (compiles on first forward pass)")
        except Exception as e:
            print(f"  torch.compile() skipped: {e}")

    # ── Training info ────────────────────────────────────────────────────────
    eff_batch_size  = batch_size * GRAD_ACCUM_STEPS
    tokens_per_step = eff_batch_size * block_size

    print(f"\n{'='*60}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*60}")
    # count_parameters() is defined on the underlying GPT, not OptimizedModule.
    # Access it through _orig_mod when compiled, or directly when not.
    raw_model = getattr(model, '_orig_mod', model)
    print(f"  Model parameters:    {raw_model.count_parameters():,} ({raw_model.count_parameters()/1e6:.1f}M)")
    print(f"  Training steps:      {max_iters:,}")
    print(f"  Batch size:          {batch_size} sequences")
    print(f"  Grad accum steps:    {GRAD_ACCUM_STEPS}")
    print(f"  Effective batch:     {eff_batch_size} sequences = {tokens_per_step:,} tokens")
    print(f"  Context window:      {block_size} tokens")
    print(f"  Peak learning rate:  {LEARNING_RATE:.1e}")
    print(f"  Warmup steps:        {WARMUP_ITERS:,}")
    print(f"{'='*60}\n")

    model.train()

    # ── Shared state dict (read by monitor thread, written by training thread) ─
    # Using a plain dict is safe here: the monitor only reads, the training
    # loop only writes, and Python's GIL prevents torn reads on simple assignments.
    shared = {'step': start_step, 'step_times': [], 'loss': float('nan'),
              'lr': float('nan'), 'grad_norm': float('nan')}

    # ── Benchmark: measure real step time before starting ─────────────────────
    if not quick_mode:
        measured_step_time = benchmark_step_time(
            model, train_loader, optimizer, device, ctx,
            grad_accum_steps=GRAD_ACCUM_STEPS,
            n_warmup=3,
            n_measure=5,
        )
        print_time_estimate(measured_step_time, start_step, max_iters, tokens_per_step)
    else:
        print(f"\n  Quick mode: ~{500 * 0.5:.0f}–{500 * 2:.0f}s estimated (500 steps)\n")

    # ── Start live monitor (runs in background thread every 1s) ───────────────
    monitor = LiveMonitor(device, shared, max_iters, tokens_per_step)
    monitor.start()

    train_iter = iter(train_loader)
    t0         = time.perf_counter()

    try:
        for step in range(start_step, max_iters):
            # ── Update learning rate (cosine schedule) ───────────────────────
            current_lr = get_lr(step, max_iters) if not quick_mode else LEARNING_RATE
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            # ── Gradient Accumulation Loop ───────────────────────────────────
            # We run GRAD_ACCUM_STEPS mini-batches before updating weights.
            # Gradients accumulate (add up) across micro-steps.
            # We divide loss by GRAD_ACCUM_STEPS so the total is equivalent
            # to a single large-batch forward pass.

            # set_to_none=True: deallocates gradient tensors entirely instead of
            # filling them with zeros. Saves memory and skips a memset kernel call.
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0

            for micro_step in range(GRAD_ACCUM_STEPS):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    # Exhausted dataset — restart from beginning (one epoch done)
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x, y = x.to(device), y.to(device)

                # Forward pass in mixed precision context
                with ctx:
                    _, loss = model(x, y)

                # Scale loss by 1/grad_accum so gradients are properly averaged
                loss = loss / GRAD_ACCUM_STEPS

                # BACKWARD PASS: compute gradients via backpropagation
                # ∂Loss/∂w_i = ∂Loss/∂output × ∂output/∂w_i (chain rule)
                loss.backward()

                total_loss += loss.item()

            # ── Gradient Clipping ─────────────────────────────────────────────
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            # ── Optimizer Step ────────────────────────────────────────────────
            optimizer.step()

            # ── Timing + shared state update ──────────────────────────────────
            t1        = time.perf_counter()
            step_time = t1 - t0
            t0        = t1

            # Update shared dict — monitor thread reads these every second
            shared['step_times'].append(step_time)
            if len(shared['step_times']) > 200:
                shared['step_times'] = shared['step_times'][-200:]
            shared['step']      = step
            shared['loss']      = total_loss
            shared['lr']        = current_lr
            shared['grad_norm'] = grad_norm.item()

            # ── Evaluation ────────────────────────────────────────────────────
            if step % EVAL_INTERVAL == 0 and step > 0:
                # Free the MPS allocator cache before eval.
                # Training builds up memory fragments; clearing them gives the
                # eval pass a clean slate and prevents out-of-memory errors on
                # long runs. Has no effect on CUDA or CPU.
                if device.type == 'mps':
                    torch.mps.empty_cache()
                val_loss, val_ppl = estimate_loss(model, val_loader, device, ctx,
                                                   eval_steps=EVAL_STEPS)
                saved_marker = ""
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # Save raw_model.state_dict() not model.state_dict().
                    # When compiled, model is an OptimizedModule whose keys are
                    # prefixed with "_orig_mod." — saving those keys would break
                    # the next resume. raw_model always has plain key names.
                    torch.save({
                        'step':          step,
                        'model':         raw_model.state_dict(),
                        'optimizer':     optimizer.state_dict(),
                        'config':        config.__dict__,
                        'val_loss':      val_loss,
                        'best_val_loss': best_val_loss,
                    }, os.path.join(CHECKPOINT_DIR, "best.pt"))
                    # meta.json lets the UI discover this model without loading weights
                    _save_meta(CHECKPOINT_DIR, size, step, config, val_loss, best_val_loss)
                    saved_marker = "  ← new best, saved"

                sample = sample_text(model, device,
                                     prompt="In the beginning", max_new_tokens=80)

                monitor.log(
                    f"\n{'─'*60}",
                    f"  EVAL @ step {step}",
                    f"  val_loss = {val_loss:.4f}  val_ppl = {val_ppl:.1f}{saved_marker}",
                    f"\n  Sample: {sample[:300]}",
                    f"{'─'*60}",
                )

            # ── Checkpoint ────────────────────────────────────────────────────
            if step % SAVE_INTERVAL == 0:
                torch.save({
                    'step':          step,
                    'model':         raw_model.state_dict(),
                    'optimizer':     optimizer.state_dict(),
                    'config':        config.__dict__,
                    'best_val_loss': best_val_loss,
                }, latest_ckpt)
                _save_meta(CHECKPOINT_DIR, size, step, config, None, best_val_loss)

    except KeyboardInterrupt:
        monitor.log("\nTraining interrupted by user (Ctrl+C). Saving checkpoint...")
        torch.save({
            'step':          step,
            'model':         raw_model.state_dict(),
            'optimizer':     optimizer.state_dict(),
            'config':        config.__dict__,
            'best_val_loss': best_val_loss,
        }, latest_ckpt)
        _save_meta(CHECKPOINT_DIR, size, step, config, None, best_val_loss)
        monitor.log(f"Saved to {latest_ckpt}. Resume with: python train.py")

    finally:
        # Always stop the monitor thread cleanly
        monitor.stop()

    # ── Training complete ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Best val perplexity:  {math.exp(best_val_loss):.1f}")
    print(f"  Checkpoints saved in: {CHECKPOINT_DIR}/")
    print("=" * 60)
    print("\nTo run the model UI: python app.py")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a GPT language model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Model sizes (--size):
  nano    ~5M params   context=128   5,000 steps   ~15 min
  tiny   ~16M params   context=256  10,000 steps   ~1-2 hrs
  small  ~45M params   context=512  20,000 steps   ~1.5 days
  medium ~96M params   context=512  50,000 steps   ~5 days  (default)

Position encoding (--rope):
  Default  — learned absolute embeddings; block_size is a hard architectural limit
  --rope   — Rotary Position Embeddings; block_size only sets the training window,
             not a weight-shape constraint; context can be extended after training

Examples:
  python train.py                           medium, absolute pos (~5 days)
  python train.py --rope                    medium, RoPE (~5 days, extensible context)
  python train.py --size nano               nano, absolute pos (~15 min)
  python train.py --size nano --rope        nano, RoPE (~15 min, extensible context)
  python train.py --size nano --quick       500-step smoke test

Resume: re-run the same command with the same flags — resumes from checkpoint.
Note:  --rope checkpoints are NOT compatible with non-rope runs of the same size.
        """
    )
    parser.add_argument(
        "--size",
        choices=list(MODEL_SIZES.keys()),
        default="medium",
        help="Model size preset (default: medium)",
    )
    parser.add_argument(
        "--rope",
        action="store_true",
        help="Use Rotary Position Embeddings instead of learned absolute embeddings",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Override steps to 500 — fast smoke-test for any --size",
    )
    args = parser.parse_args()

    train(size=args.size, quick_mode=args.quick, use_rope=args.rope)
