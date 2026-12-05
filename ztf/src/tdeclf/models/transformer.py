"""Transformer encoder on raw g/r observations (no hand-made features).

Each detection is a token: a linear projection of [flux, flux_err, mag] plus a
band embedding plus a sinusoidal encoding of its (irregular) time. A learned
[CLS] token is pooled for classification, so empty or tiny sequences still work.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .torch_utils import balanced_bce, device, seed_everything


class TimeEncoding(nn.Module):
    """Sinusoidal encoding of continuous time; periods from ~1 day to ~1000 days."""

    def __init__(self, d_model: int):
        super().__init__()
        periods = torch.logspace(0, 3, d_model // 2) / 100.0  # t is in units of 100 d
        self.register_buffer("freq", 2 * math.pi / periods)

    def forward(self, t):  # (B, L) -> (B, L, d_model)
        ang = t.unsqueeze(-1) * self.freq
        return torch.cat([ang.sin(), ang.cos()], dim=-1)


class LightCurveTransformer(nn.Module):
    def __init__(self, d_model=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.value_proj = nn.Linear(3, d_model)
        self.band_emb = nn.Embedding(2, d_model)
        self.time_enc = TimeEncoding(d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x, pad_mask):
        # x: (B, L, 5) = [t, flux, flux_err, mag, band]; pad_mask: (B, L) True = padding
        tok = self.value_proj(x[..., 1:4]) + self.band_emb(x[..., 4].long()) + self.time_enc(x[..., 0])
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], dim=1)
        mask = torch.cat([torch.zeros_like(pad_mask[:, :1]), pad_mask], dim=1)
        h = self.encoder(tok, src_key_padding_mask=mask)
        return self.head(h[:, 0]).squeeze(-1)


def subsample(seq: np.ndarray, max_len: int, rng: np.random.Generator | None,
              keep_frac: float = 1.0) -> np.ndarray:
    """Random observation dropout (training augmentation) then cap the length."""
    if rng is not None and keep_frac < 1.0 and len(seq) > 4:
        keep = rng.random(len(seq)) < keep_frac
        if keep.sum() >= 3:
            seq = seq[keep]
    if len(seq) > max_len:
        idx = (np.sort(rng.choice(len(seq), max_len, replace=False)) if rng is not None
               else np.linspace(0, len(seq) - 1, max_len).round().astype(int))
        seq = seq[idx]
    return seq


def length_bucketed_batches(idx: np.ndarray, lengths: np.ndarray, batch_size: int,
                            rng: np.random.Generator, pool: int = 50) -> list[np.ndarray]:
    """Batches of similar-length sequences, so padding to the batch maximum wastes
    little compute (~4x fewer tokens on ZTF light curves). Shuffle, sort within pools
    of `pool` batches, then shuffle batch order: still a random epoch, just less padding."""
    order = rng.permutation(idx)
    batches = []
    for start in range(0, len(order), batch_size * pool):
        chunk = order[start:start + batch_size * pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(seqs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(max(len(s) for s in seqs), 1)
    x = np.zeros((len(seqs), L, seqs[0].shape[1] if seqs[0].ndim == 2 else 5), dtype=np.float32)
    mask = np.ones((len(seqs), L), dtype=bool)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
        mask[i, :len(s)] = False
    return torch.from_numpy(x), torch.from_numpy(mask)


class TransformerSpec:
    name = "transformer"

    def __init__(self, max_len: int = 200, epochs: int = 40, batch_size: int = 64):
        self.max_len, self.epochs, self.batch_size = max_len, epochs, batch_size

    def suggest(self, trial) -> dict:
        d_model = trial.suggest_categorical("d_model", [32, 64, 128])
        return {
            "d_model": d_model,
            "n_heads": trial.suggest_categorical("n_heads", [2, 4]),
            "n_layers": trial.suggest_int("n_layers", 1, 4),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
            "keep_frac": trial.suggest_float("keep_frac", 0.6, 1.0),
        }

    def fit_predict(self, data, train_idx, test_idx, params, seed, trace=None) -> np.ndarray:
        """trace(epoch, model, stats) is called after every epoch, if given."""
        if data.seqs is None:
            raise ValueError("transformer needs raw sequences; build the dataset with light curves")
        seed_everything(seed)
        dev = device()
        rng = np.random.default_rng(seed)
        model = LightCurveTransformer(params["d_model"], params["n_heads"],
                                      params["n_layers"], params["dropout"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=params["lr"], total_steps=self.epochs * math.ceil(len(train_idx) / self.batch_size))
        loss_fn = balanced_bce(data.y[train_idx])
        y = torch.from_numpy(data.y.astype(np.float32))
        lengths = np.array([min(len(s), self.max_len) for s in data.seqs])

        for epoch in range(self.epochs):
            model.train()
            losses, grads = [], []
            for b in length_bucketed_batches(train_idx, lengths, self.batch_size, rng):
                x, mask = collate([subsample(data.seqs[j], self.max_len, rng, params["keep_frac"]) for j in b])
                opt.zero_grad()
                loss = loss_fn(model(x.to(dev), mask.to(dev)), y[b].to(dev))
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if trace:
                    losses.append(loss.item())
                    grads.append(grad_norm.item())
                opt.step()
                sched.step()
            if trace:
                trace(epoch, model, {"loss": float(np.mean(losses)), "grad_norm": float(np.mean(grads)),
                                     "lr": sched.get_last_lr()[0]})

        model.eval()
        out = np.empty(len(test_idx), dtype=np.float32)
        by_len = np.argsort(lengths[test_idx], kind="stable")  # bucket for speed, then restore order
        with torch.no_grad():
            for i in range(0, len(by_len), 256):
                pos = by_len[i:i + 256]
                x, mask = collate([subsample(data.seqs[j], self.max_len, None) for j in test_idx[pos]])
                out[pos] = torch.sigmoid(model(x.to(dev), mask.to(dev))).cpu().numpy()
        return out
