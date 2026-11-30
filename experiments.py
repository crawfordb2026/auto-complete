"""Run named suites of training runs and collect every run into one results table.

    python experiments.py tune1 data      # run suites in order (finished runs are skipped)
    python experiments.py --table         # rebuild runs/results.md from every runs/*/summary.json

Every run here uses the baseline's compute budget (max_steps x batch_size x block_size
= 4000 x 4096 = 16.4M training tokens processed), so differences come from the data or
the model, not from training longer. Configs that change block_size adjust batch_size
to keep tokens per step at 4096.
"""

import json
import sys
from pathlib import Path

from config import Config

# cumulative data stages: each adds one source to the previous stage.
# ~16M tokens at the last stage is about one pass at this compute budget
DATA_S1 = "wt2+wt103:4M"
DATA_S2 = DATA_S1 + "+fwedu:5M"
DATA_S3 = DATA_S2 + "+fineweb:5M"

SUITES: dict[str, list[tuple[str, dict]]] = {
    # data scaling, baseline model
    "data": [
        ("data-s1-wt103", {"train_data": DATA_S1}),
        ("data-s2-fwedu", {"train_data": DATA_S2}),
        ("data-s3-fineweb", {"train_data": DATA_S3}),
    ],
    # model tuning on WikiText-2 only, round 1: regularization, plus a seed rerun to
    # measure run-to-run noise
    "tune1": [
        ("baseline-seed2", {"seed": 2}),
        ("drop0.2", {"dropout": 0.2}),
        ("drop0.3", {"dropout": 0.3}),
        ("offsets", {"random_offsets": True}),
    ],
    # round 2. round 1 showed more dropout hurts at this budget (val loss is still
    # falling at the last step, so the model is under-trained, not over-fit) and random
    # offsets help a little. so: keep offsets, and try ways to learn more per token
    "tune2": [
        ("off-drop0", {"random_offsets": True, "dropout": 0.0}),
        ("off-lr2e-3", {"random_offsets": True, "learning_rate": 2e-3, "min_lr": 2e-4}),
        ("off-ctx512", {"random_offsets": True, "block_size": 512, "batch_size": 8}),
        ("off-6l384", {"random_offsets": True, "n_layer": 6, "n_head": 6, "n_embd": 384}),
    ],
    # round 3. round 2 winners: the bigger model (by far) and lr 2e-3 (slightly).
    # larger models often want a lower lr, so check the combination rather than assume
    "tune3": [
        ("off-6l384-lr2e-3", {"random_offsets": True, "n_layer": 6, "n_head": 6, "n_embd": 384,
                              "learning_rate": 2e-3, "min_lr": 2e-4}),
    ],
}

# candidates for "the tuned model" in the 2x2; final picks whichever has the best val ppl
TUNED_CANDIDATES = ("off-6l384", "off-6l384-lr2e-3")
NEW_DATA = DATA_S1  # best data stage at this compute budget


def _final_suite(out_dir: str = "runs") -> list[tuple[str, dict]]:
    by_name = {s["run_name"]: s for s in load_summaries(out_dir)}
    best = min((by_name[n] for n in TUNED_CANDIDATES if n in by_name), key=lambda s: s["val_ppl"])
    model_keys = ("random_offsets", "n_layer", "n_head", "n_embd", "learning_rate", "min_lr",
                  "dropout", "block_size", "batch_size")
    overrides = {k: best["config"][k] for k in model_keys}
    print(f"tuned model = {best['run_name']} (val ppl {best['val_ppl']:.1f})")
    return [("final-tuned-newdata", {**overrides, "train_data": NEW_DATA})]


def run_suite(name: str) -> None:
    from evaluation import finalize_run
    from train import train

    runs = _final_suite() if name == "final" else SUITES[name]
    for run_name, overrides in runs:
        cfg = Config(run_name=run_name, **overrides)
        summary_path = Path(cfg.out_dir) / run_name / "summary.json"
        if summary_path.exists() and "test_ppl" in json.loads(summary_path.read_text()):
            print(f"skip {run_name}: already finished")
            continue
        print(f"\n=== {name}: {run_name} {overrides} ===", flush=True)
        train(cfg)
        finalize_run(Path(cfg.out_dir) / run_name)
        write_table(cfg.out_dir)


def load_summaries(out_dir: str = "runs") -> list[dict]:
    summaries = []
    for path in sorted(Path(out_dir).glob("*/summary.json")):
        summary = json.loads(path.read_text())
        if "test_ppl" in summary:
            summaries.append(summary)
    return summaries


def write_table(out_dir: str = "runs") -> str:
    header = (
        "| run | train data | train tokens | epochs | layers | heads | d | ctx | dropout | offsets "
        "| params | best step | val ppl | test ppl | train min |"
    )
    rows = [header, "|" + "---|" * (header.count("|") - 1)]
    for s in sorted(load_summaries(out_dir), key=lambda s: s["val_ppl"]):
        c = s["config"]
        tokens = s.get("train_tokens", 2_286_785)  # the baseline predates this field (WT2 train)
        epochs = s.get("epochs", c["max_steps"] * c["batch_size"] * c["block_size"] / tokens)
        rows.append(
            f"| {s['run_name']} | {c.get('train_data', 'wt2')} | {tokens / 1e6:.1f}M | {epochs:.1f} "
            f"| {c['n_layer']} | {c['n_head']} | {c['n_embd']} | {c['block_size']} | {c['dropout']} "
            f"| {'yes' if c.get('random_offsets') else 'no'} | {s['params'] / 1e6:.1f}M | {s['best_step']} "
            f"| {s['val_ppl']:.1f} | {s['test_ppl']:.1f} | {s['train_time_s'] / 60:.0f} |"
        )
    table = "\n".join(rows) + "\n"
    (Path(out_dir) / "results.md").write_text("Sorted by validation perplexity.\n\n" + table)
    return table


_STAGE_LABELS = {"wt2": "WikiText-2", DATA_S1: "+ WikiText-103", DATA_S2: "+ FineWeb-Edu", DATA_S3: "+ FineWeb"}
_SERIES = ["#257de0", "#f47230"]  # reference palette slots 1-2
_TEXT, _TEXT_2, _GRID = "#191919", "#666666", "#e5e5e5"


def plot_data_scaling(series: dict[str, list[str]], out_path: Path, out_dir: str = "runs") -> None:
    """Test ppl vs unique training tokens. series maps a label to run names in stage order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_name = {s["run_name"]: s for s in load_summaries(out_dir)}
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="white")
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_TEXT_2, labelsize=9, length=0)

    for color, (label, run_names) in zip(_SERIES, series.items()):
        runs = [by_name[n] for n in run_names if n in by_name]
        if not runs:
            continue
        xs = [r.get("train_tokens", 2_286_785) / 1e6 for r in runs]
        ys = [r["test_ppl"] for r in runs]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=_TEXT)

    # stage names live on the x axis, one tick per data stage
    stages = {}
    for run_names in series.values():
        for name in run_names:
            if name in by_name:
                r = by_name[name]
                stages[r.get("train_tokens", 2_286_785) / 1e6] = _STAGE_LABELS.get(
                    r["config"].get("train_data", "wt2"), "")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(sorted(stages))
    ax.set_xticklabels([f"{stages[x]}\n{x:.1f}M tokens" for x in sorted(stages)])
    ax.set_xlabel("training data, cumulative (log scale; same 16.4M tokens of compute for every point)",
                  color=_TEXT_2, fontsize=9, labelpad=8)
    ax.set_ylabel("WikiText-2 test perplexity", color=_TEXT_2, fontsize=9)
    ax.set_title("Adding training data, one source at a time", loc="left", fontsize=11, color=_TEXT)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=_TEXT)
    ax.margins(x=0.12, y=0.15)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def two_by_two(old_old: str, new_data: str, new_model: str, new_new: str, out_dir: str = "runs") -> str:
    by_name = {s["run_name"]: s for s in load_summaries(out_dir)}

    def cell(name: str) -> str:
        s = by_name.get(name)
        return f"{s['test_ppl']:.1f} (val {s['val_ppl']:.1f})" if s else "pending"

    return (
        "| test ppl (val ppl) | baseline model | tuned model |\n|---|---|---|\n"
        f"| **WikiText-2 only** | {cell(old_old)} | {cell(new_model)} |\n"
        f"| **+ extra data** | {cell(new_data)} | {cell(new_new)} |\n"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--table"]:
        print(write_table())
    elif args and all(a in SUITES or a == "final" for a in args):
        for suite in args:
            run_suite(suite)
        print(write_table())
    else:
        raise SystemExit(f"usage: python experiments.py <suite...> | --table   (suites: {', '.join(SUITES)})")
