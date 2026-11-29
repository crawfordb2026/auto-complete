"""A small GPT-style decoder-only Transformer, written from scratch.

    tokens -> token emb + position emb -> dropout
           -> n_layer x [ x + Attn(LN(x)),  x + MLP(LN(x)) ]   (pre-LayerNorm blocks)
           -> LN -> linear head -> logits over the vocabulary

Run `python model.py` for shape, initial-loss, and causality checks.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from config import Config


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # one projection producing q, k, v for all heads at once
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # lower-triangular mask: position i may attend to positions 0..i only.
        # a buffer so it follows .to(device) but isn't a trained parameter
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim) so each head attends independently
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # scaling by 1/sqrt(d) keeps score variance ~1 so softmax doesn't saturate at init
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, nh, T, T)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v  # (B, nh, T, head_dim)

        out = out.transpose(1, 2).contiguous().view(B, T, C)  # re-merge heads
        return self.resid_dropout(self.proj(out))


class MLP(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2: each residual branch adds to the stream, so variance grows with depth.
        # scale the projections that write into it by 1/sqrt(2 * n_layer) (2 per block)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        """Unique parameter count (a tied matrix counts once).

        non_embedding=True excludes the embedding tables (and the untied head, if any),
        which is the number that scales with depth/width rather than vocab size.
        """
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
            if not self.cfg.tie_weights:
                n -= self.head.weight.numel()
        return n

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx, targets: (B, T) token ids. Returns logits (B, T, vocab) and mean CE loss."""
        _, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")

        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C); pos broadcasts over B
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def _sanity_check(cfg: Config) -> None:
    from data import get_dataloader

    torch.manual_seed(cfg.seed)
    model = GPT(cfg)
    print(
        f"config: n_layer={cfg.n_layer} n_head={cfg.n_head} n_embd={cfg.n_embd} "
        f"block_size={cfg.block_size} dropout={cfg.dropout} tie_weights={cfg.tie_weights}"
    )
    print(f"params: {model.num_params():,} total, {model.num_params(non_embedding=True):,} non-embedding\n")

    x, y = next(iter(get_dataloader(cfg, "train")))

    # 1. output shape
    model.eval()  # no dropout, so the checks below are deterministic
    with torch.no_grad():
        logits, loss = model(x, y)
    assert logits.shape == (cfg.batch_size, cfg.block_size, cfg.vocab_size), logits.shape
    print(f"[ok] logits shape {tuple(logits.shape)} == (batch, block_size, vocab_size)")

    # 2. initial loss: an untrained model should be near-uniform over the vocab
    uniform = math.log(cfg.vocab_size)
    print(f"[{'ok' if abs(loss.item() - uniform) < 0.3 else 'FAIL'}] initial loss {loss.item():.4f} vs ln({cfg.vocab_size}) = {uniform:.4f}")
    probs = logits.softmax(-1)
    print(f"     max prob over vocab: mean {probs.max(-1).values.mean():.2e} (uniform = {1 / cfg.vocab_size:.2e})")

    # 3. causality: changing token t must not affect predictions at positions < t
    t = cfg.block_size // 2
    x2 = x.clone()
    x2[:, t] = (x2[:, t] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits2, _ = model(x2)
    before = (logits2[:, :t] - logits[:, :t]).abs().max().item()
    after = (logits2[:, t:] - logits[:, t:]).abs().max().item()
    assert before == 0.0 and after > 0.0, (before, after)
    print(f"[ok] causal mask: perturbing position {t} changes logits at >= {t} (max diff {after:.2e}), not < {t} (diff {before})")

    # 4. hand-written attention matches PyTorch's reference causal attention
    attn = model.blocks[0].attn
    h = torch.randn(2, cfg.block_size, cfg.n_embd)
    with torch.no_grad():
        ours = attn(h)
        q, k, v = attn.qkv(h).split(cfg.n_embd, dim=2)
        q, k, v = (z.view(2, -1, cfg.n_head, attn.head_dim).transpose(1, 2) for z in (q, k, v))
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = attn.proj(ref.transpose(1, 2).reshape(2, -1, cfg.n_embd))
    diff = (ours - ref).abs().max().item()
    assert diff < 1e-5, diff
    print(f"[ok] attention matches F.scaled_dot_product_attention(is_causal=True) (max diff {diff:.1e})")

    # 5. gradients reach every parameter
    model.train()
    _, loss = model(x, y)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, missing
    print(f"[ok] backward: nonzero grads for all {len(list(model.parameters()))} parameter tensors (train-mode loss {loss.item():.4f})")


if __name__ == "__main__":
    _sanity_check(Config())
