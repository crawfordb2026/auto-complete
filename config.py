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

    def to_dict(self) -> dict:
        return asdict(self)
