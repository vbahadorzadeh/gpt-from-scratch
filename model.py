"""
model.py — GPT-Style Transformer Language Model

Supports two position encoding strategies, selectable via GPTConfig.use_rope:

  Absolute Position Embeddings (default, use_rope=False):
    A learned lookup table wpe of shape [block_size, n_embd].
    Position information is added to the token embedding before the first layer.
    Hard limit: sequence length can never exceed block_size at training OR inference.

  Rotary Position Embeddings (use_rope=True):
    Position information is injected into every attention layer by rotating the
    Query and Key vectors before the dot product, using a position-dependent
    rotation matrix derived from a fixed frequency formula.
    No lookup table → no hard parameter constraint on sequence length.
    The model can be fine-tuned or even inferred at longer contexts than it
    was trained on, with only a smooth quality degradation (vs. a hard crash).
"""

import math
import torch
import torch.nn as nn
from torch.nn import functional as F


# ─────────────────────────────────────────────────────────────────────────────
# ROTARY POSITION EMBEDDINGS (RoPE)
# ─────────────────────────────────────────────────────────────────────────────

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    """
    Precompute cosine and sine tables for RoPE.

    INTUITION:
    RoPE encodes position m by rotating the Query/Key vectors in attention.
    For dimension pair i, the rotation angle is m × θ_i where:
        θ_i = 1 / (theta ^ (2i / head_dim))

    Low-frequency pairs (large i) rotate slowly → capture long-range patterns.
    High-frequency pairs (small i) rotate fast  → capture short-range patterns.

    This is similar to how a clock uses different hand speeds (seconds, minutes,
    hours) to encode time — the combination of all frequencies uniquely
    identifies any position.

    Args:
        head_dim:    size of each attention head (n_embd // n_head)
        max_seq_len: maximum sequence length to precompute for
        theta:       base frequency (10000 follows the original RoPE paper)

    Returns:
        freqs_cos: (max_seq_len, head_dim // 2)
        freqs_sin: (max_seq_len, head_dim // 2)
    """
    # One frequency per dimension pair: θ_i = 1 / (10000 ^ (2i / d))
    freqs     = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len)
    # Outer product: angle[m, i] = m × θ_i
    angles    = torch.outer(positions, freqs)       # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary position embeddings to x.

    Args:
        x:         (B, n_head, T, head_dim) — query or key tensor
        freqs_cos: (max_seq_len, head_dim // 2) — precomputed cosines
        freqs_sin: (max_seq_len, head_dim // 2) — precomputed sines

    HOW THE ROTATION WORKS ("rotate half" formulation):
    Split x into two equal halves along the last dim: x = [x1 | x2]
    The 2D rotation matrix applied to each pair (x1_i, x2_i) is:
        [x1_rot]   [cos  -sin] [x1]
        [x2_rot] = [sin   cos] [x2]
    So: x1_rot = x1*cos - x2*sin
        x2_rot = x1*sin + x2*cos

    This gives every head dimension a position-dependent rotation,
    making the attention score Q·K implicitly encode relative distance.
    """
    T  = x.shape[-2]
    d  = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]

    # Slice to actual sequence length, add batch + head dims for broadcasting
    cos = freqs_cos[:T].unsqueeze(0).unsqueeze(0)   # (1, 1, T, d)
    sin = freqs_sin[:T].unsqueeze(0).unsqueeze(0)   # (1, 1, T, d)

    return torch.cat([
        x1 * cos - x2 * sin,   # rotated first half
        x1 * sin + x2 * cos,   # rotated second half
    ], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

class GPTConfig:
    """All model hyperparameters in one place."""

    def __init__(self, **kwargs):
        self.vocab_size = 50_257   # GPT-2 BPE tokenizer vocabulary size
        self.block_size = 512      # max sequence length (training window)
        self.n_embd     = 768      # embedding / hidden dimension
        self.n_head     = 12       # attention heads per block
        self.n_layer    = 8        # number of transformer blocks
        self.dropout    = 0.1      # dropout rate
        self.bias       = False    # linear layer biases (False = like GPT-3/LLaMA)

        # Position encoding strategy:
        #   False (default) → learned absolute embeddings (wpe lookup table)
        #   True            → Rotary Position Embeddings (no extra parameters,
        #                     no hard context-length constraint in weights)
        self.use_rope   = False

        for k, v in kwargs.items():
            setattr(self, k, v)


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-HEAD CAUSAL SELF-ATTENTION
# ─────────────────────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.

    Each token creates three vectors from its embedding:
      Q (Query)  — "What am I looking for?"
      K (Key)    — "What do I contain?"
      V (Value)  — "What information do I carry?"

    Attention score(i→j) = softmax(Q_i · K_j / √head_dim)
    Token i's output     = weighted sum of all V vectors

    Causal mask: token i can only attend to positions 0..i, never the future.

    With use_rope=True:  position is injected by rotating Q and K before the
                         dot product (see apply_rope above). No wpe needed.
    With use_rope=False: position was already added to the embedding in GPT.forward.
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, \
            "n_embd must be divisible by n_head"

        self.c_attn      = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj      = nn.Linear(config.n_embd, config.n_embd,     bias=config.bias)
        self.attn_dropout  = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head  = config.n_head
        self.n_embd  = config.n_embd
        self.dropout = config.dropout
        self.use_rope = config.use_rope

        self.flash = hasattr(F, 'scaled_dot_product_attention')
        if not self.flash:
            self.register_buffer(
                "causal_mask",
                torch.tril(torch.ones(config.block_size, config.block_size))
                    .view(1, 1, config.block_size, config.block_size)
            )

        if config.use_rope:
            head_dim    = config.n_embd // config.n_head
            # Precompute up to 4× training length so context can be extended
            # at inference without hitting an index error.
            # persistent=False: derived from config, no need to save in checkpoint.
            max_seq     = config.block_size * 4
            cos, sin    = precompute_rope_freqs(head_dim, max_seq)
            self.register_buffer('freqs_cos', cos, persistent=False)
            self.register_buffer('freqs_sin', sin, persistent=False)

    def forward(self, x):
        B, T, C = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # RoPE: rotate Q and K with position-dependent angles BEFORE the dot product.
        # V is intentionally not rotated — values carry content, not position.
        if self.use_rope:
            q = apply_rope(q, self.freqs_cos, self.freqs_sin)
            k = apply_rope(k, self.freqs_cos, self.freqs_sin)

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scale = 1.0 / math.sqrt(head_dim)
            att   = (q @ k.transpose(-2, -1)) * scale
            att   = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
            att   = F.softmax(att, dim=-1)
            att   = self.attn_dropout(att)
            y     = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


# ─────────────────────────────────────────────────────────────────────────────
# FEED-FORWARD NETWORK
# ─────────────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """
    Per-token feed-forward network: Linear(C→4C) → GELU → Linear(4C→C).

    After attention mixes information across tokens, the MLP processes
    each token independently. The 4× expansion gives the network capacity
    to learn complex non-linear transformations.
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMER BLOCK
# ─────────────────────────────────────────────────────────────────────────────

class Block(nn.Module):
    """
    One transformer block: pre-norm → attention → residual,
                           pre-norm → MLP → residual.

    Pre-norm (LayerNorm before each sub-layer) is more stable than the original
    post-norm and allows training much deeper networks.
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp  = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# FULL GPT MODEL
# ─────────────────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    """
    Full autoregressive GPT-style language model.

    Training objective: predict the next token at every position.
    Given [t1, t2, ..., tN], learn to output [t2, t3, ..., tN+1].
    Loss = cross-entropy averaged over all positions.

    Weight tying: token embedding (wte) and output head (lm_head) share weights.
    This saves ~38M parameters for the medium model and improves quality.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Build the core module dict.
        # wpe (position embedding table) is omitted when using RoPE —
        # position is handled inside each attention layer instead.
        modules = dict(
            wte  = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd),
        )
        if not config.use_rope:
            modules['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(modules)

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight   # weight tying

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # Maximum context we can process: for RoPE this is the precomputed table
        # size (block_size × 4); for absolute embeddings it is block_size.
        if config.use_rope:
            self.max_seq_len = config.block_size * 4
        else:
            self.max_seq_len = config.block_size

        pos_str = "RoPE" if config.use_rope else f"AbsPos(max={config.block_size})"
        print(f"GPT initialized: {self.count_parameters():,} parameters "
              f"({self.count_parameters()/1e6:.1f}M)  pos={pos_str}")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.max_seq_len, (
            f"Sequence length {T} exceeds max context {self.max_seq_len}. "
            + ("Use a larger block_size or extend the RoPE table." if self.config.use_rope
               else "Increase block_size in config.")
        )

        tok_emb = self.transformer.wte(idx)   # (B, T, C)

        if self.config.use_rope:
            # RoPE: position is injected inside each attention layer via Q/K rotation.
            # No position embedding added here.
            x = self.transformer.drop(tok_emb)
        else:
            # Absolute position embeddings: add a learned position vector to each token.
            pos     = torch.arange(0, T, dtype=torch.long, device=idx.device)
            pos_emb = self.transformer.wpe(pos)   # (T, C)
            x       = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss   = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss   = None

        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """
        Autoregressive generation.

        With RoPE the context window is self.max_seq_len (= block_size × 4),
        so you can generate up to 4× the training length without retraining.
        With absolute embeddings the limit is block_size (hard constraint).
        """
        for _ in range(max_new_tokens):
            idx_cond = (idx if idx.size(1) <= self.max_seq_len
                        else idx[:, -self.max_seq_len:])

            logits, _ = self(idx_cond)
            logits     = logits[:, -1, :] / temperature

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                top_values, _ = torch.topk(logits, k)
                logits[logits < top_values[:, [-1]]] = float('-inf')

            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove_mask      = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[remove_mask] = float('-inf')
                logits.scatter_(1, sorted_indices, sorted_logits)

            probs    = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat((idx, idx_next), dim=1)

        return idx
