"""Post-training evaluation for a run directory.

Loads the best checkpoint (by val loss), computes validation and test perplexity
over the full splits, adds them to summary.json, and plots the loss curves.

    python evaluation.py runs/baseline

train.py calls finalize_run() automatically at the end of every run.
"""

import json
import math
import sys
from pathlib import Path

import torch

from config import Config
from data import get_dataloader
from model import GPT
from train import autocast_ctx, evaluate, get_device, get_lr

# reference palette: categorical slots 1-2 (validated as a pair for CVD), text inks, surface
_SERIES = {"train": "#257de0", "val": "#f47230"}
_TEXT, _TEXT_2, _GRID, _SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"


def load_checkpoint(path: Path, device: torch.device) -> tuple[GPT, Config, dict]:
    ckpt = torch.load(path, map_location=device)
    cfg = Config(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def plot_curves(history: list[dict], cfg: Config, best_step: int, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["step"] for h in history]
    fig, (ax, ax_lr) = plt.subplots(
        2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.12},
        facecolor=_SURFACE,
    )
    for a in (ax, ax_lr):
        a.set_facecolor(_SURFACE)
        a.grid(axis="y", color=_GRID, linewidth=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(_GRID)
        a.tick_params(colors=_TEXT_2, labelsize=9, length=0)

    for key, label in (("train_loss", "train"), ("val_loss", "val")):
        values = [h[key] for h in history]
        ax.plot(steps, values, color=_SERIES[label], linewidth=2, label=label, solid_capstyle="round")
        # direct label at the line end, in text ink (the line beside it carries the identity)
        ax.annotate(f"{label} {values[-1]:.2f}", (steps[-1], values[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=_TEXT)

    best = next(h for h in history if h["step"] == best_step)
    ax.plot([best_step], [best["val_loss"]], "o", markersize=8, color=_SERIES["val"],
            markeredgecolor=_SURFACE, markeredgewidth=2, zorder=3)
    ax.annotate(f"best checkpoint\nstep {best_step}, val ppl {best['val_ppl']:.1f}",
                (best_step, best["val_loss"]), xytext=(0, 26), textcoords="offset points",
                ha="center", fontsize=9, color=_TEXT,
                arrowprops={"arrowstyle": "-", "color": _TEXT_2, "linewidth": 0.8})

    # step 0 sits at ~10.9 (uniform guessing) and would flatten everything after it,
    # so the y range is set by the post-warmup points and step 0 is noted instead
    later = [v for h in history if h["step"] >= cfg.warmup_steps for v in (h["train_loss"], h["val_loss"])]
    if later and history[0]["val_loss"] > max(later) + 1:
        lo, hi = min(later), max(later)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.text(0.01, 0.98, f"step 0 loss {history[0]['val_loss']:.2f} (off scale)", transform=ax.transAxes,
                va="top", fontsize=8, color=_TEXT_2)

    ax.set_ylabel("cross-entropy loss", color=_TEXT_2, fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=_TEXT)
    ax.set_title(
        f"{cfg.run_name}: loss per token  ({cfg.n_layer} layers, {cfg.n_head} heads, d={cfg.n_embd}, "
        f"dropout {cfg.dropout})", loc="left", fontsize=11, color=_TEXT,
    )

    lr_steps = list(range(0, cfg.max_steps + 1, max(1, cfg.max_steps // 400)))
    ax_lr.plot(lr_steps, [get_lr(s, cfg) for s in lr_steps], color=_TEXT_2, linewidth=1.5)
    ax_lr.set_ylabel("learning rate", color=_TEXT_2, fontsize=9)
    ax_lr.set_xlabel("step", color=_TEXT_2, fontsize=9)
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax_lr.yaxis.get_offset_text().set(color=_TEXT_2, fontsize=8)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)


def finalize_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    device = get_device("auto")
    ctx = autocast_ctx(device)
    model, cfg, ckpt = load_checkpoint(run_dir / "best.pt", device)

    results = {}
    for split in ("validation", "test"):
        loss = evaluate(model, get_dataloader(cfg, split), device, ctx)
        results[split] = {"loss": loss, "ppl": math.exp(loss)}

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update(
        {
            "best_step": ckpt["step"],
            "val_loss": results["validation"]["loss"],
            "val_ppl": results["validation"]["ppl"],
            "test_loss": results["test"]["loss"],
            "test_ppl": results["test"]["ppl"],
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2))

    history = json.loads((run_dir / "history.json").read_text())
    plot_curves(history, cfg, ckpt["step"], run_dir / "curves.png")

    print(f"best checkpoint: step {ckpt['step']}")
    print(f"  val  loss {results['validation']['loss']:.4f}  ppl {results['validation']['ppl']:.2f}")
    print(f"  test loss {results['test']['loss']:.4f}  ppl {results['test']['ppl']:.2f}")
    print(f"curves -> {run_dir / 'curves.png'}")
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python evaluation.py runs/<run_name>")
    finalize_run(Path(sys.argv[1]))
