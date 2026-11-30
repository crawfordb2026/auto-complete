"""WikiText-2 loading, GPT-2 BPE tokenization, and fixed-length block batching.

Each split is joined into one text stream, optionally detokenized, encoded with
GPT-2's BPE, and cached as a flat uint16 array. Batches are cut from that stream
as non-overlapping blocks: x = stream[i*T : i*T+T], y = stream[i*T+1 : i*T+T+1].
With stride T, every token after the first is a prediction target exactly once,
which is what makes validation/test perplexity cover the whole split.

Run `python data.py` to build the cache and run the sanity checks.
"""

import json
import re
from pathlib import Path

import numpy as np
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

from config import Config

SPLITS = ("train", "validation", "test")

# ordered: number separators must be fixed before the generic punctuation rule
_DETOK_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r" @([-,.])@ "), r"\1"),  # role @-@ playing, 1 @,@ 000, 2 @.@ 5
    (re.compile(r" '(t|s|re|ve|ll|d|m)\b"), r"'\1"),  # wasn 't, game 's
    (re.compile(r"s ' "), "s' "),  # plural possessive: players ' turns
    (re.compile(r" ([.,;:!?%)\]}])"), r"\1"),  # no space before closing punctuation
    (re.compile(r"([(\[{$]) "), r"\1"),  # no space after opening brackets / currency
    (re.compile(r'" ([^"\n]*?) "'), r'"\1"'),  # " quoted text " -> "quoted text"
    (re.compile(r"(?<==) (?==)"), ""),  # section headers: = = Gameplay = = -> == Gameplay ==
    (re.compile(r"^ +| +$", re.MULTILINE), ""),  # every line has a leading space
]


def detokenize(text: str) -> str:
    for pattern, repl in _DETOK_RULES:
        text = pattern.sub(repl, text)
    return text


def get_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def load_text(cfg: Config, split: str) -> str:
    """Return one split as a single string, exactly as it will be tokenized."""
    from datasets import load_dataset  # heavy import; only needed when (re)building

    records = load_dataset(cfg.dataset, cfg.dataset_config, split=split)["text"]
    # non-blank records already end in "\n" and blank ones are "", so a plain join
    # reproduces the original file layout
    text = "".join(records)
    return detokenize(text) if cfg.detokenize else text


def _cache_dir(cfg: Config) -> Path:
    variant = "detok" if cfg.detokenize else "raw"
    return Path(cfg.data_dir) / f"{cfg.dataset_config}-gpt2-{variant}"


def prepare(cfg: Config, force: bool = False) -> dict:
    """Tokenize every split once and cache it. Returns per-split stats."""
    out = _cache_dir(cfg)
    meta_path = out / "meta.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text())

    out.mkdir(parents=True, exist_ok=True)
    enc = get_tokenizer()
    # GPT-2 ids top out at 50256, so uint16 halves the cache vs int32
    assert enc.n_vocab <= np.iinfo(np.uint16).max + 1

    meta: dict = {"vocab_size": enc.n_vocab, "detokenize": cfg.detokenize, "splits": {}}
    for split in SPLITS:
        text = load_text(cfg, split)
        # encode_ordinary: treat any literal "<|endoftext|>" in the text as plain text
        ids = enc.encode_ordinary(text)
        np.array(ids, dtype=np.uint16).tofile(out / f"{split}.bin")
        meta["splits"][split] = {"chars": len(text), "words": len(text.split()), "tokens": len(ids)}

    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def load_tokens(cfg: Config, split: str) -> torch.Tensor:
    """The full token stream for a split as int64 (what nn.Embedding and cross_entropy expect)."""
    path = _cache_dir(cfg) / f"{split}.bin"
    if not path.exists():
        prepare(cfg)
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).astype(np.int64))


def load_train_tokens(cfg: Config) -> torch.Tensor:
    """The training stream described by cfg.train_data, e.g. "wt2+wt103:4M+fwedu:5M"."""
    from sources import load_source_tokens, parse_size  # sources imports this module

    parts = []
    for spec in cfg.train_data.split("+"):
        name, _, size = spec.partition(":")
        if name == "wt2":
            parts.append(load_tokens(cfg, "train"))
        else:
            parts.append(torch.from_numpy(load_source_tokens(cfg, name, parse_size(size)).astype(np.int64)))
    return torch.cat(parts)


class BlockDataset(Dataset):
    """Non-overlapping (input, target) blocks of length block_size, target shifted by one."""

    def __init__(self, tokens: torch.Tensor, block_size: int, random_offsets: bool = False) -> None:
        self.tokens = tokens
        self.block_size = block_size
        self.random_offsets = random_offsets
        # each block needs T+1 tokens; consecutive blocks share one boundary token.
        # the leftover tail (< T tokens) is dropped.
        self.n_blocks = (len(tokens) - 1) // block_size

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = i * self.block_size
        if self.random_offsets:
            start += int(torch.randint(0, self.block_size, ()))
            start = min(start, len(self.tokens) - self.block_size - 1)
        chunk = self.tokens[start : start + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def get_dataloader(cfg: Config, split: str) -> DataLoader:
    is_train = split == "train"
    tokens = load_train_tokens(cfg) if is_train else load_tokens(cfg, split)
    return DataLoader(
        BlockDataset(tokens, cfg.block_size, random_offsets=is_train and cfg.random_offsets),
        batch_size=cfg.batch_size,
        shuffle=is_train,
        # partial final batch is fine for eval (we average per token), but keep
        # train batches a constant size so step-to-step loss is comparable
        drop_last=is_train,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(cfg.seed) if is_train else None,
    )


def _sanity_check(cfg: Config) -> None:
    enc = get_tokenizer()
    meta = prepare(cfg)

    print(f"tokenizer: gpt2, vocab_size={meta['vocab_size']}, detokenize={meta['detokenize']}\n")
    print(f"{'split':<11}{'chars':>12}{'words':>12}{'tokens':>12}{'tok/word':>10}{'blocks':>9}{'batches':>9}")
    for split in SPLITS:
        s = meta["splits"][split]
        loader = get_dataloader(cfg, split)
        print(
            f"{split:<11}{s['chars']:>12,}{s['words']:>12,}{s['tokens']:>12,}"
            f"{s['tokens'] / s['words']:>10.2f}{len(loader.dataset):>9,}{len(loader):>9,}"
        )

    # 1. tokenization is lossless: decoding the cached stream gives back the exact text
    for split in SPLITS:
        assert enc.decode(load_tokens(cfg, split).tolist()) == load_text(cfg, split), split
    print("\n[ok] decode(encode(text)) == text for all splits")

    # 2. batch shapes, dtypes, id range, and the one-token shift between x and y
    x, y = next(iter(get_dataloader(cfg, "train")))
    assert x.shape == y.shape == (cfg.batch_size, cfg.block_size), x.shape
    assert x.dtype == y.dtype == torch.int64
    assert 0 <= int(x.min()) and int(x.max()) < meta["vocab_size"]
    assert torch.equal(x[:, 1:], y[:, :-1])
    print(f"[ok] train batch x, y: {tuple(x.shape)} {x.dtype}, y is x shifted left by one")

    # 3. unshuffled blocks tile the stream with no gaps or overlaps
    val_tokens = load_tokens(cfg, "validation")
    val_loader = get_dataloader(cfg, "validation")
    xs, ys = zip(*val_loader)
    xs, ys = torch.cat(xs).flatten(), torch.cat(ys).flatten()
    n = len(xs)
    assert torch.equal(xs, val_tokens[:n]) and torch.equal(ys, val_tokens[1 : n + 1])
    print(f"[ok] validation blocks cover tokens [0, {n:,}] contiguously ({len(val_tokens) - n - 1} tail tokens dropped)")

    # 4. eyeball it: one training example decoded back to text
    print("\n--- train example 0, decoded x ---")
    print(enc.decode(x[0].tolist()))
    print("--- end ---\n")
    print("first 12 positions (input -> target):")
    for xi, yi in zip(x[0, :12].tolist(), y[0, :12].tolist()):
        print(f"  {xi:>6} {enc.decode([xi])!r:<16} -> {yi:>6} {enc.decode([yi])!r}")


if __name__ == "__main__":
    _sanity_check(Config())
