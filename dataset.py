"""
dataset.py — Dataset Loading, Tokenization, and Data Pipeline

DATASET: WikiText-103
A standard NLP benchmark built from "Good" and "Featured" Wikipedia articles.
  • ~103 million tokens of clean English text
  • General knowledge across many topics
  • Already sentence-tokenized and cleaned
  • Available via Hugging Face Datasets in one line

TOKENIZATION — HOW TEXT BECOMES NUMBERS:
Language models don't work with raw text. We must convert text to integers.
Strategy choices:
  1. Character-level: 256 possible tokens, very long sequences, no vocabulary
  2. Word-level:      ~100K+ tokens, handles out-of-vocab poorly
  3. Subword (BPE):   ~50K tokens, handles any text, balances length ✓ ← WE USE THIS

BPE (BYTE-PAIR ENCODING):
  Start with individual characters, then iteratively merge the most frequent pair.
  Example evolution:
    "lower", "lowest" → "low" + "er", "low" + "est"
    Common words become single tokens; rare words split into subwords.
  GPT-2's BPE vocabulary: 50,257 tokens (50,000 merges + 256 bytes + <|endoftext|>)

WE USE tiktoken — OpenAI's production BPE tokenizer (same one GPT-4 uses for
the GPT-2 encoding). It's 3-5× faster than HuggingFace tokenizers.

DATA PIPELINE:
  Raw text → BPE tokens → one big flat array → sliding window chunks → DataLoader

  Why a flat array?
  Language models learn from context, not from document boundaries.
  We concatenate all text into one stream, separated by <|endoftext|> tokens.
  Then we take random fixed-length slices for training.
"""

import os
import struct
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import tiktoken
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# DATASET PREPARATION (DOWNLOAD + TOKENIZE)
# ─────────────────────────────────────────────────────────────────────────────

def prepare_dataset(data_dir: str = "./data", block_size: int = 512,
                    force_reprocess: bool = False):
    """
    Download WikiText-103 and tokenize it into binary files.

    We save .bin files (raw uint16 arrays) because:
    - Much faster to load than JSON or text
    - uint16 fits values 0–65535, covering our 50,257-token vocabulary
    - Can be memory-mapped for zero-copy loading during training

    The process:
      1. Download dataset from Hugging Face Hub (~180MB compressed)
      2. Tokenize each article with GPT-2 BPE
      3. Append <|endoftext|> between articles to mark document boundaries
      4. Concatenate all tokens into one big flat array
      5. Save train/validation splits to disk
    """
    os.makedirs(data_dir, exist_ok=True)

    train_path = os.path.join(data_dir, "train.bin")
    val_path   = os.path.join(data_dir, "val.bin")

    if os.path.exists(train_path) and os.path.exists(val_path) and not force_reprocess:
        # Check sizes to make sure files aren't empty/corrupted
        train_tokens = len(np.memmap(train_path, dtype=np.uint16, mode='r'))
        val_tokens   = len(np.memmap(val_path,   dtype=np.uint16, mode='r'))
        print(f"Found existing tokenized data:")
        print(f"  Train: {train_tokens:,} tokens ({train_tokens/1e6:.1f}M)")
        print(f"  Val:   {val_tokens:,} tokens ({val_tokens/1e6:.1f}M)")
        return

    print("=" * 60)
    print("PREPARING DATASET: WikiText-103")
    print("=" * 60)
    print("\nStep 1: Downloading WikiText-103 from Hugging Face Hub...")
    print("  (This will download ~180MB — only happens once)\n")

    # 'wikitext-103-v1' is the standard preprocessed version
    # It has train/validation/test splits already
    # Newer huggingface_hub requires full "namespace/repo" format: Salesforce/wikitext
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-v1", trust_remote_code=False)

    print("\nStep 2: Loading GPT-2 BPE tokenizer (tiktoken)...")
    # 'gpt2' encoding = 50,257 token vocabulary using BPE
    # This is the same tokenizer used by GPT-2 and GPT-3
    enc = tiktoken.get_encoding("gpt2")

    # The end-of-text token (ID 50256) marks document boundaries
    # Without this, the model might try to learn relationships across unrelated articles
    eot_token = enc.eot_token

    def save_readable_samples(dataset, enc, data_dir: str):
        """
        Write human-readable files to data/ so you can inspect what the model trains on.

        Files produced:
          data/articles.txt          — first 40 full Wikipedia articles (plain text)
          data/validation.txt        — first 10 validation articles
          data/tokenization_example.txt — step-by-step breakdown of how text becomes tokens
          data/dataset_stats.txt     — vocabulary and token frequency statistics
        """
        print("\nStep 4: Saving readable dataset files to data/ ...")

        # ── 1. articles.txt — readable training text ─────────────────────────
        articles_path = os.path.join(data_dir, "articles.txt")
        print(f"  Writing {articles_path} ...")

        train_articles = []
        for ex in dataset["train"]:
            text = ex["text"].strip()
            # Articles start with " = Title =" (level-1 heading in WikiText format)
            if text.startswith("= ") and not text.startswith("= = "):
                train_articles.append([text])       # start a new article
            elif train_articles and text:
                train_articles[-1].append(text)     # append paragraph to current article

        with open(articles_path, "w", encoding="utf-8") as f:
            f.write("WIKITEXT-103 TRAINING SET — SAMPLE ARTICLES\n")
            f.write("=" * 70 + "\n")
            f.write("These are the first 40 Wikipedia articles the model trains on.\n")
            f.write("The model sees ALL 103M tokens of training text, not just these.\n")
            f.write("=" * 70 + "\n\n")

            for i, paragraphs in enumerate(train_articles[:40]):
                f.write(f"{'─' * 70}\n")
                f.write(f"ARTICLE {i+1:02d}\n")
                f.write(f"{'─' * 70}\n")
                for para in paragraphs:
                    f.write(para + "\n\n")
                f.write("\n")

        # ── 2. validation.txt — readable validation text ──────────────────────
        val_path_txt = os.path.join(data_dir, "validation.txt")
        print(f"  Writing {val_path_txt} ...")

        val_articles = []
        for ex in dataset["validation"]:
            text = ex["text"].strip()
            if text.startswith("= ") and not text.startswith("= = "):
                val_articles.append([text])
            elif val_articles and text:
                val_articles[-1].append(text)

        with open(val_path_txt, "w", encoding="utf-8") as f:
            f.write("WIKITEXT-103 VALIDATION SET — SAMPLE ARTICLES\n")
            f.write("=" * 70 + "\n")
            f.write("The model NEVER trains on these articles.\n")
            f.write("We use them to measure how well the model generalises.\n")
            f.write("=" * 70 + "\n\n")

            for i, paragraphs in enumerate(val_articles[:10]):
                f.write(f"{'─' * 70}\n")
                f.write(f"ARTICLE {i+1:02d}\n")
                f.write(f"{'─' * 70}\n")
                for para in paragraphs:
                    f.write(para + "\n\n")
                f.write("\n")

        # ── 3. tokenization_example.txt — how text maps to tokens ────────────
        tok_path = os.path.join(data_dir, "tokenization_example.txt")
        print(f"  Writing {tok_path} ...")

        # Grab a real paragraph from the dataset for the example
        sample_text = ""
        for ex in dataset["train"]:
            t = ex["text"].strip()
            if len(t) > 200 and not t.startswith("="):
                sample_text = t[:500]
                break

        token_ids   = enc.encode_ordinary(sample_text)
        token_words = [enc.decode([tid]) for tid in token_ids]

        with open(tok_path, "w", encoding="utf-8") as f:
            f.write("HOW BPE TOKENIZATION WORKS\n")
            f.write("=" * 70 + "\n\n")
            f.write("BPE (Byte-Pair Encoding) splits text into subword pieces.\n")
            f.write("Common words → single token. Rare words → multiple tokens.\n")
            f.write("Numbers and punctuation each become their own tokens.\n\n")

            f.write("─" * 70 + "\n")
            f.write("ORIGINAL TEXT:\n")
            f.write("─" * 70 + "\n")
            f.write(sample_text[:300] + "\n\n")

            f.write("─" * 70 + "\n")
            f.write(f"TOKEN IDs ({len(token_ids[:80])} shown):\n")
            f.write("─" * 70 + "\n")
            ids_str = "  [" + ", ".join(str(t) for t in token_ids[:80]) + ", ...]\n\n"
            f.write(ids_str)

            f.write("─" * 70 + "\n")
            f.write(f"DECODED TOKENS (what each ID represents):\n")
            f.write("─" * 70 + "\n")
            f.write("  Format: TOKEN_ID → 'decoded text'\n\n")
            for i, (tid, word) in enumerate(zip(token_ids[:80], token_words[:80])):
                safe = repr(word)                   # show whitespace/special chars
                f.write(f"  {i:>3}. [{tid:>5}] → {safe}\n")
            f.write("\n  ... (truncated) ...\n\n")

            f.write("─" * 70 + "\n")
            f.write("COMPRESSION RATIO:\n")
            f.write("─" * 70 + "\n")
            chars = len(sample_text[:300])
            toks  = len(enc.encode_ordinary(sample_text[:300]))
            f.write(f"  {chars} characters → {toks} tokens\n")
            f.write(f"  Ratio: {chars/toks:.1f} characters per token\n")
            f.write(f"  (GPT-2 BPE averages ~4 chars/token on English text)\n\n")

            f.write("─" * 70 + "\n")
            f.write("SUBWORD EXAMPLES (how rare/long words are split):\n")
            f.write("─" * 70 + "\n")
            examples = [
                "unbelievable",
                "tokenization",
                "artificial intelligence",
                "hyperparameter",
                "2024",
                "hello world",
            ]
            for phrase in examples:
                pieces = [enc.decode([t]) for t in enc.encode_ordinary(phrase)]
                f.write(f"  '{phrase}'\n")
                f.write(f"    → {pieces}\n")
                f.write(f"    → {len(pieces)} token(s)\n\n")

        # ── 4. dataset_stats.txt — vocabulary statistics ──────────────────────
        stats_path = os.path.join(data_dir, "dataset_stats.txt")
        print(f"  Writing {stats_path} ...")

        # Count token frequencies from first 500k tokens
        train_bin = os.path.join(data_dir, "train.bin")
        sample_tokens = np.memmap(train_bin, dtype=np.uint16, mode='r')[:500_000]
        unique, counts = np.unique(sample_tokens, return_counts=True)
        freq_order     = np.argsort(-counts)  # sort descending

        with open(stats_path, "w", encoding="utf-8") as f:
            f.write("DATASET STATISTICS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"  Vocabulary size:   50,257 possible tokens\n")
            f.write(f"  Unique tokens seen in first 500K: {len(unique):,}\n")
            f.write(f"  (Some rare tokens never appear in training data)\n\n")

            f.write("─" * 70 + "\n")
            f.write("TOP 50 MOST FREQUENT TOKENS (from first 500K tokens)\n")
            f.write("─" * 70 + "\n")
            f.write(f"  {'RANK':>4}  {'ID':>6}  {'COUNT':>7}  {'%':>5}  DECODED\n")
            f.write(f"  {'─'*4}  {'─'*6}  {'─'*7}  {'─'*5}  {'─'*20}\n")
            for rank, idx in enumerate(freq_order[:50], 1):
                tid   = int(unique[idx])
                count = int(counts[idx])
                pct   = count / 500_000 * 100
                word  = repr(enc.decode([tid]))
                f.write(f"  {rank:>4}  {tid:>6}  {count:>7,}  {pct:>4.1f}%  {word}\n")

            f.write("\n")
            f.write("─" * 70 + "\n")
            f.write("WHAT THIS MEANS FOR TRAINING:\n")
            f.write("─" * 70 + "\n")
            f.write("  The model must predict the next token at every step.\n")
            f.write("  Common tokens (spaces, 'the', ',') are easy to predict.\n")
            f.write("  Rare, content-heavy tokens are where the model must\n")
            f.write("  actually learn facts and language patterns.\n")
            f.write("  Cross-entropy loss is averaged across ALL token predictions.\n")

        print(f"\n  Readable files saved to {data_dir}/:")
        print(f"    articles.txt           — 40 training articles (plain text)")
        print(f"    validation.txt         — 10 validation articles")
        print(f"    tokenization_example.txt — how text maps to token IDs")
        print(f"    dataset_stats.txt      — token frequency analysis")

    def tokenize_split(split_name: str, output_path: str):
        """
        Tokenize one split and write directly to disk — no large in-memory list.

        WHY STREAM TO DISK?
        A Python list of 103M integers uses ~3GB RAM (each Python int is ~28 bytes).
        Instead, we write each article's tokens to the binary file immediately
        using struct.pack, so peak memory is just one article at a time (~few KB).
        uint16 = 2 bytes per token, so the final file is ~200MB for 103M tokens.
        """
        print(f"\nStep 3: Tokenizing '{split_name}' split...")

        split_data  = dataset[split_name]
        total_count = 0

        # Open file for binary writing — stream tokens directly, never accumulate
        with open(output_path, 'wb') as out_f:
            for example in tqdm(split_data, desc=f"  Tokenizing {split_name}"):
                text = example['text']

                # Skip empty lines (WikiText has many blank lines between articles)
                if not text.strip():
                    continue

                # Encode text to token IDs
                # encode_ordinary: like encode() but ignores special tokens in input
                token_ids = enc.encode_ordinary(text)

                # Append end-of-text token to mark document boundaries
                token_ids.append(eot_token)

                # Write directly to file as uint16 (2 bytes each, range 0–65535)
                # struct.pack format: f'{n}H' = n unsigned short (uint16) values
                # This uses only ~len(token_ids)*2 bytes of RAM, not 28× that
                out_f.write(struct.pack(f'{len(token_ids)}H', *token_ids))
                total_count += len(token_ids)

        size_mb = os.path.getsize(output_path) / 1e6
        print(f"  → {total_count:,} tokens ({total_count/1e6:.1f}M)")
        print(f"  → Saved to {output_path} ({size_mb:.0f}MB)")

    tokenize_split("train",      train_path)
    tokenize_split("validation", val_path)

    # Save human-readable versions so you can inspect what the model learns from
    save_readable_samples(dataset, enc, data_dir)

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE!")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# PYTORCH DATASET CLASS
# ─────────────────────────────────────────────────────────────────────────────

class TokenDataset(Dataset):
    """
    PyTorch Dataset that reads token sequences from a memory-mapped binary file.

    MEMORY MAPPING (mmap):
    Instead of loading the entire 200MB file into RAM, memory mapping lets
    the OS page-in only the bytes we actually access. This means:
    - The dataset "loads" instantly (no reading at startup)
    - Memory usage stays low even for huge datasets
    - The OS handles caching automatically

    HOW NEXT-TOKEN PREDICTION WORKS:
    Each training example is a pair (input, target) where target is input
    shifted by 1 position to the right:

        Tokens:  [The, cat, sat, on, the, mat, .]
        Input:   [The, cat, sat, on, the, mat]    → feed into model
        Target:  [cat, sat, on, the, mat, .]      → model should predict these

    The model sees position 0 and predicts position 1,
    sees positions 0-1 and predicts position 2, etc.
    This is called "teacher forcing" — during training, we always give
    the correct previous tokens, not the model's own predictions.
    """

    def __init__(self, data_path: str, block_size: int):
        self.block_size = block_size

        # Open the binary file as a memory-mapped array
        # dtype=np.uint16 matches how we saved it
        # mode='r' = read-only (safe, no accidental corruption)
        self.data = np.memmap(data_path, dtype=np.uint16, mode='r')

        print(f"Dataset: {os.path.basename(data_path)}")
        print(f"  Tokens: {len(self.data):,} ({len(self.data)/1e6:.1f}M)")
        print(f"  Sequences of length {block_size}: {len(self):,}")

    def __len__(self):
        # Each sequence needs block_size+1 tokens (input + target)
        # So the last valid starting position is len(data) - block_size - 1
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        """
        Return one training example: (input_tokens, target_tokens).

        We fetch block_size+1 tokens, then:
          x = chunk[:-1]  (all but last  = input)
          y = chunk[1:]   (all but first = target, shifted by 1)
        """
        # Grab block_size+1 consecutive tokens
        chunk = self.data[idx : idx + self.block_size + 1].astype(np.int64)
        chunk = torch.from_numpy(chunk)

        x = chunk[:-1]  # input:  tokens 0 to block_size-1
        y = chunk[1:]   # target: tokens 1 to block_size
        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# DATALOADER CREATION
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    data_dir: str   = "./data",
    block_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 0,
):
    """
    Create PyTorch DataLoaders for training and validation.

    PERFORMANCE — why num_workers matters:
    With num_workers=0, the main thread loads data synchronously:
      [GPU computing batch N] → [CPU loading batch N+1] → [GPU computing N+1] ...
    With num_workers=4, worker processes run in parallel with the GPU:
      [GPU computing batch N] + [workers loading batch N+1 in background]
    The GPU never sits idle waiting for data — this is "pipeline parallelism."

    Workers use memory-mapped numpy arrays (no GPU interaction), so they're
    safe alongside MPS. If you see DataLoader errors, drop to num_workers=2.

    persistent_workers=True: keeps worker processes alive between epochs
    instead of respawning them (spawning has ~0.5s overhead per epoch).

    prefetch_factor=2: each worker pre-loads 2 batches ahead.
    """
    train_path = os.path.join(data_dir, "train.bin")
    val_path   = os.path.join(data_dir, "val.bin")

    train_dataset = TokenDataset(train_path, block_size)
    val_dataset   = TokenDataset(val_path,   block_size)

    # Extra kwargs only relevant when using workers
    worker_kwargs = (
        dict(persistent_workers=True, prefetch_factor=2)
        if num_workers > 0 else {}
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,          # Randomize order every epoch
        num_workers = num_workers,
        pin_memory  = False,         # pin_memory is CUDA-only, skip for MPS
        drop_last   = True,          # Drop partial last batch for consistent sizes
        **worker_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = False,
        drop_last   = True,
        **worker_kwargs,
    )

    return train_loader, val_loader
