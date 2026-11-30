"""Extra training-data sources for the data-scaling experiments.

Every source is evaluated against the same WikiText-2 validation/test sets, so the
main risk is leakage: any training document containing val/test text would inflate
the gains. Two guards:
  - WikiText-103 shares WikiText-2's val/test articles by construction and excludes
    them from its train split; we additionally drop articles already in WikiText-2.
  - every document from every source is dropped if it shares any 13-word sequence
    with WikiText-2 val/test (the decontamination rule used for GPT-3).

Sources (name in Config.train_data -> what it is):
  wt103    WikiText-103 train articles not in WikiText-2 (in-domain: Good/Featured Wikipedia)
  fwedu    FineWeb-Edu sample-10BT (web pages filtered for educational content)
  fineweb  FineWeb sample-10BT (general filtered web crawl)

    python sources.py fwedu 5M    # build one source cache and print its stats
"""

import json
import os
import random
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from config import Config
from data import SPLITS, detokenize, get_tokenizer, load_text

_HEADER = re.compile(r"^ = (?!=)(.+?) = \n$")  # top-level " = Title = " lines start an article
_WORD = re.compile(r"\w+")


def parse_size(size: str) -> int:
    """'500k' -> 500_000, '4M' -> 4_000_000."""
    size = size.strip()
    mult = {"k": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get(size[-1], 1)
    return int(float(size[:-1] if mult > 1 else size) * mult)


def _wikitext_articles(records: list[str]) -> Iterator[tuple[str, str]]:
    title, lines = None, []
    for line in records:
        match = _HEADER.match(line)
        if match:
            if title is not None:
                yield title, "".join(lines)
            title, lines = match.group(1), []
        lines.append(line)
    if title is not None:
        yield title, "".join(lines)


def _wt103_docs(cfg: Config) -> Iterator[str]:
    from datasets import load_dataset

    wt2_titles = set()
    for split in SPLITS:
        records = load_dataset(cfg.dataset, "wikitext-2-raw-v1", split=split)["text"]
        wt2_titles.update(title for title, _ in _wikitext_articles(records))

    records = load_dataset(cfg.dataset, "wikitext-103-raw-v1", split="train")["text"]
    articles = [text for title, text in _wikitext_articles(records) if title not in wt2_titles]
    # fixed shuffle so a 4M-token subset is a random sample of articles, not the first N
    random.Random(cfg.seed).shuffle(articles)
    for text in articles:
        yield detokenize(text) if cfg.detokenize else text


def _hf_stream_docs(path: str, name: str) -> Iterator[str]:
    from datasets import load_dataset

    for row in load_dataset(path, name=name, split="train", streaming=True):
        yield row["text"]


_SOURCES = {
    "wt103": _wt103_docs,
    "fwedu": lambda cfg: _hf_stream_docs("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "fineweb": lambda cfg: _hf_stream_docs("HuggingFaceFW/fineweb", "sample-10BT"),
}


class Decontaminator:
    """Flags any text sharing an n-word sequence (lowercased) with the reference texts."""

    def __init__(self, texts: list[str], n: int = 13) -> None:
        self.n = n
        self.grams: set[int] = set()
        for text in texts:
            words = _WORD.findall(text.lower())
            self.grams.update(hash(tuple(words[i : i + n])) for i in range(len(words) - n + 1))

    def is_contaminated(self, text: str) -> bool:
        words = _WORD.findall(text.lower())
        n = self.n
        return any(hash(tuple(words[i : i + n])) in self.grams for i in range(len(words) - n + 1))


def _source_path(cfg: Config, name: str, n_tokens: int) -> Path:
    variant = "detok" if cfg.detokenize else "raw"
    return Path(cfg.data_dir) / "sources" / f"{name}-{n_tokens}-gpt2-{variant}.bin"


def build_source(cfg: Config, name: str, n_tokens: int) -> dict:
    """Collect decontaminated documents from a source until n_tokens, cache as uint16."""
    if name not in _SOURCES:
        raise ValueError(f"unknown source {name!r}; choose from {sorted(_SOURCES)}")
    path = _source_path(cfg, name, n_tokens)
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())

    enc = get_tokenizer()
    guard = Decontaminator([load_text(cfg, "validation"), load_text(cfg, "test")])
    ids: list[int] = []
    kept, dropped = 0, 0
    for doc in _SOURCES[name](cfg):
        if guard.is_contaminated(doc):
            dropped += 1
            continue
        ids.extend(enc.encode_ordinary(doc.strip() + "\n\n"))
        kept += 1
        if len(ids) >= n_tokens:
            break
    if len(ids) < n_tokens:
        raise RuntimeError(f"{name} ran out of documents at {len(ids):,} tokens")

    path.parent.mkdir(parents=True, exist_ok=True)
    np.array(ids[:n_tokens], dtype=np.uint16).tofile(path)
    meta = {"source": name, "tokens": n_tokens, "docs_kept": kept, "docs_dropped_contaminated": dropped}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def load_source_tokens(cfg: Config, name: str, n_tokens: int) -> np.ndarray:
    path = _source_path(cfg, name, n_tokens)
    if not path.exists():
        build_source(cfg, name, n_tokens)
    return np.fromfile(path, dtype=np.uint16)


def preview(cfg: Config, name: str, n_tokens: int, chars: int = 400) -> None:
    meta = build_source(cfg, name, n_tokens)
    print(json.dumps(meta))
    text = get_tokenizer().decode(load_source_tokens(cfg, name, n_tokens)[:2000].tolist())
    print(text[:chars].replace("\n", " / "))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python sources.py <wt103|fwedu|fineweb> <size, e.g. 5M>")
    preview(Config(), sys.argv[1], parse_size(sys.argv[2]))
    # HF streaming datasets leave non-daemon prefetch threads behind when iteration
    # stops early, which hangs interpreter shutdown; the cache is already written
    sys.stdout.flush()
    os._exit(0)
