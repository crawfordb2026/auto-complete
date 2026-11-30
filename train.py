"""Training: AdamW, warmup + cosine LR, periodic train/val eval, best-checkpoint saving.

    python train.py                               # full run with Config defaults
    python train.py --n_layer 6 --run_name l6     # any Config field is a flag
    python train.py --overfit                     # sanity check: memorize one batch

Outputs go to {out_dir}/{run_name}/: best.pt, history.json, summary.json, and
(via evaluation.py) val/test perplexity in summary.json plus curves.png.
"""

import argparse
import json
import math
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import fields, replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from config import Config
from data import BlockDataset, get_dataloader, load_tokens
from model import GPT


def get_device(preference: str) -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_ctx(device: torch.device) -> AbstractContextManager:
    # bf16 only on Ampere+ (A100, L4, H100). T4 reports bf16 "support" via slow emulation,
    # so it, MPS and CPU stay in fp32
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def get_lr(step: int, cfg: Config) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.learning_rate - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def configure_optimizer(model: nn.Module, cfg: Config, device: torch.device) -> torch.optim.AdamW:
    # decaying biases and LayerNorm gains just pulls them toward 0 for no regularization
    # benefit, so only matrices (linear weights, embeddings) get weight decay.
    # model.parameters() yields the tied embedding/head matrix once.
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), fused=device.type == "cuda"
    )


def train_step(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    cfg: Config,
    ctx: AbstractContextManager,
) -> tuple[float, float]:
    """One optimizer step. Returns (loss, pre-clip gradient norm)."""
    for group in optimizer.param_groups:
        group["lr"] = lr
    with ctx:
        _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    max_norm = cfg.grad_clip if cfg.grad_clip > 0 else math.inf
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    return loss.item(), grad_norm.item()


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, device: torch.device, ctx: AbstractContextManager) -> float:
    """Mean cross-entropy per token over the loader (exp of this is perplexity)."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with ctx:
            _, loss = model(x, y)
        # weight by token count so a short final batch doesn't skew the mean
        total += loss.item() * y.numel()
        count += y.numel()
    model.train(was_training)
    return total / count


def _forever(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    # not itertools.cycle: that would replay epoch 1's order instead of reshuffling
    while True:
        yield from loader


def _train_eval_loader(cfg: Config) -> DataLoader:
    # always WikiText-2 train with fixed block boundaries: when extra sources are mixed
    # in, this keeps "train loss" meaning the same thing (fit to WT2 train text) in every run
    dataset = BlockDataset(load_tokens(cfg, "train"), cfg.block_size)
    n = min(len(dataset), cfg.eval_train_batches * cfg.batch_size)
    indices = torch.linspace(0, len(dataset) - 1, n).long().tolist()
    return DataLoader(Subset(dataset, indices), batch_size=cfg.batch_size)


def train(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.device)
    ctx = autocast_ctx(device)
    out = Path(cfg.out_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)

    train_loader = get_dataloader(cfg, "train")
    val_loader = get_dataloader(cfg, "validation")
    train_eval_loader = _train_eval_loader(cfg)
    train_tokens = len(train_loader.dataset.tokens)

    model = GPT(cfg).to(device)
    optimizer = configure_optimizer(model, cfg, device)
    tokens_per_step = cfg.batch_size * cfg.block_size
    epochs = cfg.max_steps * tokens_per_step / train_tokens
    print(
        f"run={cfg.run_name} device={device} params={model.num_params():,} "
        f"train_data={cfg.train_data} ({train_tokens:,} tokens) steps={cfg.max_steps} (~{epochs:.1f} epochs)"
    )

    history: list[dict] = []
    best_val, best_step = math.inf, -1
    batches = _forever(train_loader)
    train_time, window_loss, window_steps = 0.0, 0.0, 0
    wall_start = time.perf_counter()

    for step in range(cfg.max_steps + 1):
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            train_loss = evaluate(model, train_eval_loader, device, ctx)
            val_loss = evaluate(model, val_loader, device, ctx)
            improved = val_loss < best_val
            if improved:
                best_val, best_step = val_loss, step
                torch.save(
                    {"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "val_loss": val_loss},
                    out / "best.pt",
                )
            history.append(
                {"step": step, "train_loss": train_loss, "val_loss": val_loss,
                 "val_ppl": math.exp(val_loss), "lr": get_lr(step, cfg), "train_time_s": train_time}
            )
            (out / "history.json").write_text(json.dumps(history, indent=2))
            print(
                f"[eval] step {step:>5} | train {train_loss:.4f} | val {val_loss:.4f} "
                f"| val ppl {math.exp(val_loss):>8.2f}{'  * saved' if improved else ''}"
            )
        if step == cfg.max_steps:
            break

        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        lr = get_lr(step, cfg)
        t = time.perf_counter()
        loss, grad_norm = train_step(model, optimizer, x, y, lr, cfg, ctx)
        train_time += time.perf_counter() - t  # .item() syncs, so this is real compute time
        window_loss += loss
        window_steps += 1

        if (step + 1) % cfg.log_interval == 0:
            ms = 1000 * train_time / (step + 1)
            print(
                f"step {step + 1:>5} | loss {window_loss / window_steps:.4f} | lr {lr:.2e} "
                f"| grad norm {grad_norm:.2f} | {ms:.0f} ms/step | {tokens_per_step / ms * 1000:,.0f} tok/s"
            )
            window_loss, window_steps = 0.0, 0

    summary = {
        "run_name": cfg.run_name,
        "params": model.num_params(),
        "train_tokens": train_tokens,
        "epochs": epochs,
        "best_val_loss": best_val,
        "best_val_ppl": math.exp(best_val),
        "best_step": best_step,
        "train_time_s": train_time,
        "wall_time_s": time.perf_counter() - wall_start,
        "device": str(device),
        "config": cfg.to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}) at step {best_step} -> {out / 'best.pt'}")
    return summary


def overfit_one_batch(cfg: Config, steps: int, target_loss: float = 0.05) -> bool:
    """Train repeatedly on one batch. A correct model + loss + optimizer drives loss to ~0.

    Dropout and weight decay are off because both deliberately fight memorization.
    Uses the same optimizer and train_step as real training, so this exercises that path.
    """
    cfg = replace(cfg, dropout=0.0, weight_decay=0.0)
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.device)
    ctx = autocast_ctx(device)
    model = GPT(cfg).to(device)
    optimizer = configure_optimizer(model, cfg, device)
    x, y = next(iter(get_dataloader(cfg, "train")))
    x, y = x.to(device), y.to(device)
    print(f"overfitting one batch {tuple(x.shape)} on {device}, lr={cfg.learning_rate}, target loss < {target_loss}")

    warmup = 20
    start = time.perf_counter()
    loss = math.inf
    for step in range(1, steps + 1):
        lr = cfg.learning_rate * min(1.0, step / warmup)
        loss, grad_norm = train_step(model, optimizer, x, y, lr, cfg, ctx)
        if step == 1 or step % 25 == 0 or loss < target_loss:
            print(f"step {step:>4} | loss {loss:.4f} | grad norm {grad_norm:.2f}")
        if loss < target_loss:
            break

    model.eval()
    with torch.no_grad(), ctx:
        logits, _ = model(x)
    acc = (logits.argmax(-1) == y).float().mean().item()
    passed = loss < target_loss
    print(
        f"[{'ok' if passed else 'FAIL'}] loss {loss:.4f} after {step} steps "
        f"({time.perf_counter() - start:.0f}s), next-token accuracy on the batch {acc:.1%}"
    )
    return passed


def _parse_args() -> tuple[Config, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overfit", action="store_true", help="run the single-batch overfit check")
    parser.add_argument("--overfit_steps", type=int, default=500)
    for f in fields(Config):
        if isinstance(f.default, bool):
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = parser.parse_args()
    return Config(**{f.name: getattr(args, f.name) for f in fields(Config)}), args


if __name__ == "__main__":
    config, cli = _parse_args()
    if cli.overfit:
        raise SystemExit(0 if overfit_one_batch(config, cli.overfit_steps) else 1)
    train(config)

    from evaluation import finalize_run  # deferred: evaluation imports from this module

    finalize_run(Path(config.out_dir) / config.run_name)
