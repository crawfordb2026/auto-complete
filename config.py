"""Single source of truth for run configuration.

Every knob lives here so experiments can vary them without touching code.
Model and training fields get added as those pieces are built.
"""

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # data
    dataset: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    data_dir: str = "data"
    # undo WikiText's pre-tokenized spacing ("it 's" -> "it's", "1 @,@ 000" -> "1,000")
    # so the model sees text the way a user would type it. changing this changes the
    # token stream, so perplexity is only comparable between runs with the same value.
    detokenize: bool = True
    # training stream: "wt2" plus optional extra sources joined with "+", each "name:size",
    # e.g. "wt2+wt103:4M+fwedu:5M". see sources.py. validation/test are always WikiText-2.
    train_data: str = "wt2"

    # batching
    block_size: int = 128  # context length; shared with the model's positional embeddings
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 1337
    # shift each training block by a random 0..block_size-1 tokens, so every epoch cuts
    # the stream at different boundaries (cheap augmentation against memorization)
    random_offsets: bool = False

    # model
    vocab_size: int = 50257  # GPT-2 BPE
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = True  # biases in Linear and LayerNorm, as in GPT-2
    # share the token embedding matrix with the output head. at n_embd=256 that matrix
    # is ~12.9M params, most of the model, so tying roughly halves the size and
    # tends to help on a dataset this small
    tie_weights: bool = True

    # optimization: AdamW, linear warmup then cosine decay from learning_rate to min_lr
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 200
    max_steps: int = 4000  # one epoch of train is ~558 steps at batch_size=32
    weight_decay: float = 0.1  # applied to weight matrices only, not biases/LayerNorm
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0  # max global grad norm; 0 disables

    # logging, eval, checkpoints
    log_interval: int = 50
    eval_interval: int = 250
    # train loss is measured in eval mode on this many fixed batches (spread across the
    # split) so it's directly comparable to val loss; val always uses the full split
    eval_train_batches: int = 20
    out_dir: str = "runs"
    run_name: str = "baseline"
    device: str = "auto"  # auto picks cuda > mps > cpu

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")

    def to_dict(self) -> dict:
        return asdict(self)
