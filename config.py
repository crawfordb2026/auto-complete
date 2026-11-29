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

    # batching
    block_size: int = 128  # context length; shared with the model's positional embeddings
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 1337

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

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")

    def to_dict(self) -> dict:
        return asdict(self)
