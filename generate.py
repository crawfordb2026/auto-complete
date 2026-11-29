"""Autocomplete with a trained checkpoint.

    python generate.py                                  # interactive: type a prompt, get a completion
    python generate.py "The game was released in"       # one prompt
    python generate.py --prompts                        # the fixed comparison prompt set
    python generate.py --prompts --runs baseline data-s1-wt103   # same prompts, side by side
    python generate.py "In 1945," --n 3 --temperature 1.0 --top_k 0   # options

Sampling: logits / temperature, keep the top_k most likely tokens (0 = all), sample.
temperature 0 means greedy (always the single most likely token). Generation stops
at the end of the first sentence unless --no_stop is given, or after --max_tokens.
"""

import argparse
import sys
from pathlib import Path

import torch

from data import get_tokenizer
from evaluation import load_checkpoint
from model import GPT

# fixed prompts so runs can be compared side by side: a mix of WikiText-style openings
# (what the model was trained on) and everyday sentences (what a user would type)
PROMPTS = [
    "The game was released in",
    "In 1945, the army",
    "The city is located on the",
    "She was born in London and",
    "The album received positive reviews from",
    "Scientists have discovered that",
    "The president announced that",
    "My favorite thing about summer is",
]

_SENTENCE_END = (".", "!", "?")


@torch.no_grad()
def generate(
    model: GPT,
    prompt: str,
    max_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int = 50,
    stop_at_sentence_end: bool = True,
) -> str:
    """Return the completion only (not including the prompt)."""
    enc = get_tokenizer()
    device = next(model.parameters()).device
    # a trailing space would become its own token, which the model rarely saw before a
    # word (GPT-2 tokens carry their leading space), so it derails the continuation
    idx = torch.tensor([enc.encode_ordinary(prompt.rstrip())], device=device)
    out: list[int] = []

    for _ in range(max_tokens + 1):  # +1: one token of lookahead to confirm a sentence end
        logits, _ = model(idx[:, -model.cfg.block_size :])
        logits = logits[0, -1]
        if temperature == 0:
            next_id = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[-1]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            next_id = int(torch.multinomial(logits.softmax(-1), 1))

        piece = enc.decode([next_id])
        # a "." only ends a sentence if the next token starts a new word, which skips
        # decimals ("2.5") and initialisms ("U.S."); a newline ends the paragraph
        if stop_at_sentence_end and out:
            prev = enc.decode([out[-1]]).rstrip()
            if prev.endswith(_SENTENCE_END) and piece[:1].isspace():
                break
            if "\n" in piece:
                break
        if len(out) == max_tokens:
            break
        out.append(next_id)
        idx = torch.cat([idx, torch.tensor([[next_id]], device=device)], dim=1)

    return enc.decode(out)


def _load(run: str, device: torch.device) -> GPT:
    path = Path(run) if run.endswith(".pt") else Path("runs") / run / "best.pt"
    model, _, _ = load_checkpoint(path, device)
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="?", help="omit for interactive mode")
    p.add_argument("--runs", nargs="+", default=["data-s1-wt103"], help="run names under runs/, or .pt paths")
    p.add_argument("--prompts", action="store_true", help="use the fixed comparison prompt set")
    p.add_argument("--n", type=int, default=1, help="samples per prompt")
    p.add_argument("--max_tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--no_stop", action="store_true", help="don't stop at the end of a sentence")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    models = {run: _load(run, device) for run in args.runs}
    bold, reset = ("\033[1m", "\033[0m") if sys.stdout.isatty() else ("", "")

    def complete(prompt: str) -> None:
        for run, model in models.items():
            torch.manual_seed(args.seed)  # same seed per run, so differences come from the model
            for _ in range(args.n):
                text = generate(model, prompt, args.max_tokens, args.temperature, args.top_k, not args.no_stop)
                label = f"[{run}] " if len(models) > 1 else ""
                print(f"  {label}{prompt.rstrip()}{bold}{text}{reset}")

    if args.prompts or args.prompt:
        for prompt in PROMPTS if args.prompts else [args.prompt]:
            complete(prompt)
            print()
        return

    print(f"model: {', '.join(models)} | temperature {args.temperature}, top_k {args.top_k}. ctrl-d to quit.")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if prompt.strip():
            complete(prompt)


if __name__ == "__main__":
    main()
