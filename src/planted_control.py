"""Planted-mechanism (ground-truth) control for the head-attribution audit.

Everything here is synthetic. Nothing in this module is evidence about DNABERT-2 or about any biological
system. The point is to check the *audit procedure* (edit-position denoising per head, motif-minus-sham
contrast averaged within sequence, genomic-block cluster bootstrap, max-|t| block sign flips across all heads)
on models where the true answer is known by construction:

* a planted task whose label is determined by a fixed k-mer, and a matched null task on the *same sequences*
  whose label is independent of that k-mer (a decoy k-mer rule, or pure label noise);
* a toy transformer encoder (mean-pooled, linear readout) whose motif side channel feeds the keys and values
  of exactly one layer-0 head (planted mechanism) or of every layer-0 head (distributed mismatch arm);
* the audit estimators imported unchanged from ``src.round3_heads`` (they are model-agnostic NumPy);
* a case-level versus cluster-level inference arm on the trained null models' own effect values.

The module is organised as: data, model, audit, inference arms, one job per (condition, seed), and the pure
summarising code that both the runner and ``check`` use.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import torch
from scipy import stats as scipy_stats
from torch import nn
from torch.nn import functional

from . import round3_heads as rh

ALPHABET = "ACGT"
SELECTED_HEAD: tuple[int, int] = (0, 0)
MASTER_SEED = 20261224
PURPOSE = {
    "train": 1, "val": 2, "audit": 3, "pool": 4, "batches": 5, "init": 6, "bootstrap": 7, "signflip": 8,
    "calibration": 9, "noise_labels": 10,
}
FLAG_LEVEL = 0.05


class PlantedError(RuntimeError):
    """Raised when an invariant of the planted control fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PlantedError(message)


# --------------------------------------------------------------------------- parameters and conditions


@dataclass(frozen=True)
class Motif:
    name: str
    sequence: str
    decoy: str

    def codes(self, which: str = "motif") -> np.ndarray:
        text = self.sequence if which == "motif" else self.decoy
        return np.array([ALPHABET.index(c) for c in text], dtype=np.int64)

    @property
    def length(self) -> int:
        return len(self.sequence)


MOTIFS: Mapping[str, Motif] = {
    "A": Motif("A", "TCGAGGATCA", "GGTACCTAGC"),
    "B": Motif("B", "CATTGCGACTAG", "TTAGGCCAATGC"),
}


# Audit layouts. "tight": blocks of near-duplicate sequences (1% resampling), one shared motif position per block and the
# same sham starts shared across the block, like overlapping windows of one genomic block. "loose": 5% resampling, jittered
# motif positions and independent sham starts. Training data always use the loose generator (mutation_rate, jitter).
AUDIT_LAYOUTS: Mapping[str, Mapping[str, Any]] = {
    "tight": {"mutation_rate": 0.01, "jitter": 0, "share_sham": True},
    "loose": {"mutation_rate": 0.05, "jitter": 6, "share_sham": False},
}


@dataclass(frozen=True)
class Condition:
    name: str
    routing: str  # "single": side channel into layer-0 head 0 only; "all": into every layer-0 head
    label_rule: str  # "motif" | "decoy" | "noise"
    motif: str  # key of MOTIFS
    role: str  # "mechanism" | "null" | "distributed" | "replication"


CONDITIONS: tuple[Condition, ...] = (
    Condition("planted", "single", "motif", "A", "mechanism"),
    Condition("null_decoy", "single", "decoy", "A", "null"),
    Condition("null_noise", "single", "noise", "A", "null"),
    Condition("distributed", "all", "motif", "A", "distributed"),
    Condition("planted_rep", "single", "motif", "B", "replication"),
)


@dataclass(frozen=True)
class Params:
    length: int = 128
    margin: int = 8
    jitter: int = 6
    mutation_rate: float = 0.05
    block_presence_sd: float = 1.0
    label_noise: float = 0.10
    train_blocks: int = 150
    val_blocks: int = 40
    per_block: int = 8
    d_model: int = 64
    n_heads: int = 8
    n_layers: int = 3
    ff_mult: int = 2
    side_dim: int = 16
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 5e-3
    weight_decay: float = 0.01
    head_dropout: float = 0.5
    audit_layout: str = "tight"
    calibration_layouts: tuple[str, ...] = ("tight", "loose")
    audit_blocks: int = 24
    audit_per_block: int = 4
    edits_per_sequence: int = 2
    pool_blocks: int = 120
    bootstrap_draws: int = rh.BOOTSTRAP_DRAWS
    signflip_draws: int = rh.SIGN_FLIP_DRAWS
    calibration_replicates: int = 400
    calibration_signflips: int = 999
    n_seeds: int = 20
    seed_offset: int = 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def grid(self) -> list[tuple[int, int]]:
        return [(layer, head) for layer in range(self.n_layers) for head in range(self.n_heads)]


# --------------------------------------------------------------------------- randomness


def make_rng(purpose: str, seed_index: int, motif_index: int = 0) -> np.random.Generator:
    """Independent PCG64 stream per (purpose, seed, motif); conditions of one motif share their data streams."""
    sequence = np.random.SeedSequence(entropy=MASTER_SEED, spawn_key=(PURPOSE[purpose], int(seed_index), int(motif_index)))
    return np.random.Generator(np.random.PCG64(sequence))


def torch_seed(seed_index: int, motif_index: int, routing: str) -> int:
    state = np.random.SeedSequence(
        entropy=MASTER_SEED, spawn_key=(PURPOSE["init"], int(seed_index), int(motif_index), 0 if routing == "single" else 1)
    ).generate_state(1)
    return int(state[0] % (2**31 - 1))


def motif_index(motif: str) -> int:
    return list(MOTIFS).index(motif)


# --------------------------------------------------------------------------- data


@dataclass
class Dataset:
    tokens: np.ndarray  # (n, length) int64 in 0..3
    block: np.ndarray  # (n,) block id, contiguous from 0
    has_motif: np.ndarray
    has_decoy: np.ndarray
    motif_start: np.ndarray  # valid where has_motif
    decoy_start: np.ndarray  # valid where has_decoy
    flip: np.ndarray  # label-noise mask shared by the motif and decoy rules
    noise_label: np.ndarray  # pure-noise labels

    def labels(self, rule: str) -> np.ndarray:
        if rule == "motif":
            return (self.has_motif ^ self.flip).astype(np.float32)
        if rule == "decoy":
            return (self.has_decoy ^ self.flip).astype(np.float32)
        if rule == "noise":
            return self.noise_label.astype(np.float32)
        raise PlantedError(f"unknown label rule {rule!r}")


def occurrences(tokens: np.ndarray, kmer: np.ndarray) -> np.ndarray:
    """Boolean ``(n, length - k + 1)`` mask of exact occurrences of ``kmer``."""
    windows = np.lib.stride_tricks.sliding_window_view(tokens, kmer.size, axis=1)
    return np.asarray((windows == kmer[None, None, :]).all(axis=2))


def scrub(tokens: np.ndarray, kmer: np.ndarray) -> None:
    """Break every accidental occurrence of ``kmer`` in place (one substitution inside the occurrence)."""
    for _ in range(20):
        hits = occurrences(tokens, kmer)
        rows, cols = np.nonzero(hits)
        if rows.size == 0:
            return
        tokens[rows, cols + kmer.size // 2] = (tokens[rows, cols + kmer.size // 2] + 1) % 4
    raise PlantedError("could not scrub accidental motif occurrences")


def plant(tokens: np.ndarray, starts: np.ndarray, kmer: np.ndarray, mask: np.ndarray) -> None:
    rows = np.flatnonzero(mask)
    cols = starts[rows][:, None] + np.arange(kmer.size)[None, :]
    tokens[rows[:, None], cols] = kmer[None, :]


def generate_dataset(
    rng: np.random.Generator, n_blocks: int, per_block: int, params: Params, motif: Motif, force_motif: bool = False
) -> Dataset:
    """Blocks share a template (sequences are mutated copies) and a block-level motif/decoy propensity and position."""
    length, k = params.length, motif.length
    lo, hi = params.margin, params.length - k - params.margin  # inclusive start range
    n = n_blocks * per_block
    block = np.repeat(np.arange(n_blocks), per_block)
    template = rng.integers(0, 4, size=(n_blocks, length))
    tokens = template[block].copy()
    mutate = rng.random((n, length)) < params.mutation_rate
    tokens[mutate] = rng.integers(0, 4, size=int(mutate.sum()))
    motif_codes, decoy_codes = motif.codes("motif"), motif.codes("decoy")
    scrub(tokens, motif_codes)
    scrub(tokens, decoy_codes)
    z_motif = rng.normal(0.0, params.block_presence_sd, size=n_blocks)
    z_decoy = rng.normal(0.0, params.block_presence_sd, size=n_blocks)
    has_motif = rng.random(n) < 1.0 / (1.0 + np.exp(-z_motif[block]))
    has_decoy = rng.random(n) < 1.0 / (1.0 + np.exp(-z_decoy[block]))
    if force_motif:
        has_motif = np.ones(n, dtype=bool)
    motif_base = rng.integers(lo, hi + 1, size=n_blocks)
    motif_start = np.clip(motif_base[block] + rng.integers(-params.jitter, params.jitter + 1, size=n), lo, hi)
    decoy_start = rng.integers(lo, hi + 1, size=n)
    for _ in range(200):
        clash = np.abs(decoy_start - motif_start) < k
        if not clash.any():
            break
        decoy_start[clash] = rng.integers(lo, hi + 1, size=int(clash.sum()))
    else:
        raise PlantedError("could not place non-overlapping decoys")
    flip = rng.random(n) < params.label_noise
    noise_label = rng.random(n) < 0.5
    plant(tokens, motif_start, motif_codes, has_motif)
    plant(tokens, decoy_start, decoy_codes, has_decoy)
    return Dataset(tokens, block, has_motif, has_decoy, motif_start, decoy_start, flip, noise_label)


def transition(tokens: np.ndarray) -> np.ndarray:
    """A<->G and C<->T (with A,C,G,T = 0..3): the transition substitution of every base."""
    return np.asarray((tokens + 2) % 4)


@dataclass
class AuditSet:
    data: Dataset
    sham_start: np.ndarray  # (n, edits)
    edits: int
    motif_length: int

    @property
    def n_sequences(self) -> int:
        return int(self.data.tokens.shape[0])

    def edit_sequence(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_sequences), self.edits)


def build_audit_set(
    rng: np.random.Generator, n_blocks: int, per_block: int, params: Params, motif: Motif, layout: str | None = None
) -> AuditSet:
    """Clean sequences all carry the motif; each gets ``edits`` sham spans matched on length and edit class.

    A sham span is uniform over the motif's own start range and never overlaps the motif or the decoy. In the "tight"
    layout the sham start is drawn once per block and shared by its sequences (re-drawn per sequence only on a clash).
    """
    name = layout or params.audit_layout
    spec = AUDIT_LAYOUTS[name]
    generator_params = replace(params, mutation_rate=float(spec["mutation_rate"]), jitter=int(spec["jitter"]))
    data = generate_dataset(rng, n_blocks, per_block, generator_params, motif, force_motif=True)
    n, k, edits = data.tokens.shape[0], motif.length, params.edits_per_sequence
    lo, hi = params.margin, params.length - k - params.margin
    sham = np.zeros((n, edits), dtype=np.int64)
    for j in range(edits):
        if spec["share_sham"]:
            draw = rng.integers(lo, hi + 1, size=n_blocks)[data.block]
        else:
            draw = np.asarray(rng.integers(lo, hi + 1, size=n))
        for _ in range(500):
            clash = (np.abs(draw - data.motif_start) < k) | (data.has_decoy & (np.abs(draw - data.decoy_start) < k))
            for earlier in range(j):
                clash |= draw == sham[:, earlier]
            if not clash.any():
                break
            draw[clash] = rng.integers(lo, hi + 1, size=int(clash.sum()))
        else:
            raise PlantedError("could not place non-overlapping sham spans")
        sham[:, j] = draw
    return AuditSet(data, sham, edits, k)


def intraclass_correlation(values: np.ndarray, block: np.ndarray) -> float:
    """One-way ANOVA ICC(1) of equal-size blocks; ``values`` is ``(sequences,)``."""
    values = np.asarray(values, dtype=float)
    _, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
    groups = len(counts)
    size = float(counts.mean())
    means = np.bincount(inverse, weights=values) / counts
    grand = values.mean()
    between = float((counts * (means - grand) ** 2).sum() / (groups - 1))
    within = float(((values - means[inverse]) ** 2).sum() / (values.size - groups))
    denominator = between + (size - 1.0) * within
    return 0.0 if denominator <= 0 else (between - within) / denominator


# --------------------------------------------------------------------------- model


class Block(nn.Module):
    """Pre-LN transformer block whose per-head context is exposed before the output projection."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int, side_dim: int, routed: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim, self.routed = n_heads, d_model // n_heads, routed
        self.ln1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ff_mult * d_model)
        self.ff2 = nn.Linear(ff_mult * d_model, d_model)
        self.side_dropout = 0.0
        if routed:
            self.side_k = nn.Linear(side_dim, routed * self.head_dim, bias=False)
            self.side_v = nn.Linear(side_dim, routed * self.head_dim, bias=False)

    def attend(self, x: torch.Tensor, side: torch.Tensor | None) -> torch.Tensor:
        """Per-head context ``(B, heads, N, head_dim)``; ``side`` enters only the keys and values of the routed heads."""
        batch, n, _ = x.shape
        h = self.ln1(x)
        shape = (batch, n, self.n_heads, self.head_dim)
        q = self.q(h).view(shape).transpose(1, 2)
        k = self.k(h).view(shape).transpose(1, 2)
        v = self.v(h).view(shape).transpose(1, 2)
        if self.routed and side is not None:
            extra = (batch, n, self.routed, self.head_dim)
            side_key = self.side_k(side).view(extra).transpose(1, 2)
            side_value = self.side_v(side).view(extra).transpose(1, 2)
            if self.training and self.side_dropout > 0.0:
                # Head dropout: each routed head loses its side input for a random half of the sequences, which pushes the
                # model to carry the motif redundantly in several heads (the distributed mis-specification arm).
                keep = (torch.rand(batch, self.routed, 1, 1) >= self.side_dropout).float() / (1.0 - self.side_dropout)
                side_key, side_value = side_key * keep, side_value * keep
            k = torch.cat([k[:, : self.routed] + side_key, k[:, self.routed :]], dim=1)
            v = torch.cat([v[:, : self.routed] + side_value, v[:, self.routed :]], dim=1)
        weights = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.head_dim), dim=-1)
        return weights @ v

    def finish(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch, n, _ = x.shape
        x = x + self.o(context.transpose(1, 2).reshape(batch, n, -1))
        return x + self.ff2(functional.gelu(self.ff1(self.ln2(x))))


class Encoder(nn.Module):
    def __init__(self, params: Params, motif_length: int, routed: int) -> None:
        super().__init__()
        self.params, self.motif_length = params, motif_length
        d = params.d_model
        self.embed = nn.Embedding(4, d)
        self.position = nn.Parameter(torch.randn(params.length, d) * 0.02)
        self.stem = nn.Conv1d(4, params.side_dim, kernel_size=motif_length)
        modules = [
            Block(d, params.n_heads, params.ff_mult, params.side_dim, routed if layer == 0 else 0)
            for layer in range(params.n_layers)
        ]
        self.blocks = nn.ModuleList(modules)
        self.layers: tuple[Block, ...] = tuple(modules)  # typed view of the same modules
        self.final_norm = nn.LayerNorm(d)
        self.readout = nn.Linear(d, 1)

    def side_features(self, tokens: torch.Tensor) -> torch.Tensor:
        onehot = functional.one_hot(tokens.long(), 4).float().transpose(1, 2)
        padded = functional.pad(onehot, (0, self.motif_length - 1))
        return torch.relu(self.stem(padded)).transpose(1, 2)

    def decision(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.final_norm(x).mean(dim=1)).squeeze(-1)

    def forward(
        self, tokens: torch.Tensor, patch: tuple[int, int, torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Decision score (logit). ``patch`` = (layer, head, rows (B,k), values (B,k,head_dim)) overwrites that head's context."""
        x = self.embed(tokens.long()) + self.position[None, : tokens.shape[1]]
        side = self.side_features(tokens)
        for index, block in enumerate(self.layers):
            context = block.attend(x, side if index == 0 else None)
            if patch is not None and patch[0] == index:
                context = context.clone()
                batch = torch.arange(tokens.shape[0])[:, None]
                context[batch, patch[1], patch[2]] = patch[3]
            x = block.finish(x, context)
        return self.decision(x)


def build_model(params: Params, motif: Motif, routing: str, seed: int) -> Encoder:
    require(routing in ("single", "all"), f"unknown routing {routing!r}")
    torch.manual_seed(seed)
    model = Encoder(params, motif.length, 1 if routing == "single" else params.n_heads)
    if routing == "all":
        model.layers[0].side_dropout = params.head_dropout
    return model


def train_model(
    model: Encoder, params: Params, train: Dataset, rule: str, order_rng: np.random.Generator, val: Dataset | None = None
) -> dict[str, float]:
    """Full-batch-free AdamW training with a fixed, seed-determined batch order. Returns final accuracies and loss."""
    tokens = torch.as_tensor(train.tokens)
    labels = torch.as_tensor(train.labels(rule))
    optimiser = torch.optim.AdamW(model.parameters(), lr=params.learning_rate, weight_decay=params.weight_decay)
    n = tokens.shape[0]
    last_loss = float("nan")
    model.train()
    for _ in range(params.epochs):
        order = order_rng.permutation(n)
        total = 0.0
        for start in range(0, n, params.batch_size):
            index = torch.as_tensor(order[start : start + params.batch_size])
            loss = functional.binary_cross_entropy_with_logits(model(tokens[index]), labels[index])
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += float(loss.detach()) * len(index)
        last_loss = total / n
    model.eval()
    result = {"train_loss": last_loss, "train_accuracy": accuracy(model, train, rule)}
    result["val_accuracy"] = accuracy(model, val, rule) if val is not None else float("nan")
    return result


@torch.no_grad()
def scores(model: Encoder, tokens: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = [model(torch.as_tensor(tokens[i : i + chunk])).double().numpy() for i in range(0, tokens.shape[0], chunk)]
    return np.concatenate(out)


def accuracy(model: Encoder, data: Dataset, rule: str) -> float:
    return float(((scores(model, data.tokens) > 0) == (data.labels(rule) > 0.5)).mean())


# --------------------------------------------------------------------------- audit (edit-position denoising)


@dataclass
class AuditArrays:
    """The model-layer output the NumPy estimators consume (shapes as in ``round3_heads.AnalysisInputs``)."""

    grid: list[tuple[int, int]]
    patched: np.ndarray  # (heads, edits, 2): role order (motif, sham)
    corrupted: np.ndarray  # (edits, 2)
    clean: np.ndarray  # (edits,)
    edit_sequence: np.ndarray
    block_codes: np.ndarray  # per sequence


@torch.no_grad()
def audit_arrays(model: Encoder, audit: AuditSet, params: Params, chunk: int = 128) -> AuditArrays:
    """Cached, batched edit-position denoising over every head; the clean head output at the edited rows is pasted
    into the corrupted run and the decision score is read from the patched run."""
    data = audit.data
    n_seq, edits, k = audit.n_sequences, audit.edits, audit.motif_length
    n_heads, n_layers, dh = params.n_heads, params.n_layers, params.head_dim
    tokens = torch.as_tensor(data.tokens)
    clean_context: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    clean_score = np.zeros(n_seq)
    for start in range(0, n_seq, chunk):
        x = model.embed(tokens[start : start + chunk]) + model.position[None]
        side = model.side_features(tokens[start : start + chunk])
        for index, block in enumerate(model.layers):
            context = block.attend(x, side if index == 0 else None)
            clean_context[index].append(context)
            x = block.finish(x, context)
        clean_score[start : start + chunk] = model.decision(x).double().numpy()
    clean_ctx = [torch.cat(parts) for parts in clean_context]
    n_edits = n_seq * edits
    edit_sequence = audit.edit_sequence()
    starts = np.zeros((n_edits, 2), dtype=np.int64)
    starts[:, 0] = data.motif_start[edit_sequence]
    starts[:, 1] = audit.sham_start.reshape(-1)
    pair_sequence = np.repeat(edit_sequence, 2)  # flattened (edit, role)
    pair_start = starts.reshape(-1)
    corrupted_tokens = data.tokens[pair_sequence].copy()
    cols = pair_start[:, None] + np.arange(k)[None, :]
    rows_idx = np.arange(pair_sequence.size)[:, None]
    corrupted_tokens[rows_idx, cols] = transition(corrupted_tokens[rows_idx, cols])
    patched = np.zeros((n_layers * n_heads, n_edits * 2))
    corrupted = np.zeros(n_edits * 2)
    for begin in range(0, pair_sequence.size, chunk):
        sel = slice(begin, begin + chunk)
        tok = torch.as_tensor(corrupted_tokens[sel])
        seq_index = torch.as_tensor(pair_sequence[sel])
        rows = torch.as_tensor(cols[sel])
        batch = torch.arange(tok.shape[0])[:, None]
        hidden: list[torch.Tensor] = []
        contexts: list[torch.Tensor] = []
        x = model.embed(tok) + model.position[None]
        side = model.side_features(tok)
        for index, block in enumerate(model.layers):
            hidden.append(x)
            context = block.attend(x, side if index == 0 else None)
            contexts.append(context)
            x = block.finish(x, context)
        corrupted[sel] = model.decision(x).double().numpy()
        for layer in range(n_layers):
            for head in range(n_heads):
                values = clean_ctx[layer][seq_index[:, None], head, rows]
                context = contexts[layer].clone()
                context[batch, head, rows] = values
                x = model.layers[layer].finish(hidden[layer], context)
                for later in range(layer + 1, n_layers):
                    x = model.layers[later].finish(x, model.layers[later].attend(x, None))
                patched[layer * n_heads + head, sel] = model.decision(x).double().numpy()
    require(clean_ctx[0].shape[-1] == dh, "head dimension mismatch")
    return AuditArrays(
        grid=params.grid(),
        patched=patched.reshape(n_layers * n_heads, n_edits, 2),
        corrupted=corrupted.reshape(n_edits, 2),
        clean=clean_score[edit_sequence],
        edit_sequence=edit_sequence,
        block_codes=data.block.copy(),
    )


@torch.no_grad()
def reference_patched_score(
    model: Encoder, audit: AuditSet, sequence: int, edit: int, role: int, layer: int, head: int
) -> float:
    """Single-example path through ``Encoder.forward(..., patch=...)``: independent of the batched cached path."""
    data, k = audit.data, audit.motif_length
    start = int(data.motif_start[sequence] if role == 0 else audit.sham_start[sequence, edit])
    clean = torch.as_tensor(data.tokens[sequence : sequence + 1])
    corrupted = data.tokens[sequence : sequence + 1].copy()
    corrupted[0, start : start + k] = transition(corrupted[0, start : start + k])
    x = model.embed(clean) + model.position[None]
    side = model.side_features(clean)
    clean_context = None
    for index, block in enumerate(model.layers):
        context = block.attend(x, side if index == 0 else None)
        if index == layer:
            clean_context = context
        x = block.finish(x, context)
    require(clean_context is not None, "layer out of range")
    assert clean_context is not None
    rows = torch.arange(start, start + k)[None, :]
    values = clean_context[:, head, start : start + k, :]
    return float(model(torch.as_tensor(corrupted), patch=(layer, head, rows, values)).double())


def sequence_effects(arrays: AuditArrays) -> np.ndarray:
    """``(heads, sequences)``: signed patched-minus-corrupted change, motif minus sham, averaged within sequence."""
    effects = rh.edit_effects(arrays.patched, arrays.corrupted)
    return rh.sequence_values(effects, arrays.edit_sequence, int(arrays.block_codes.size))


def total_contrast(arrays: AuditArrays) -> dict[str, float]:
    """Full clean-minus-corrupted decision change (no patching): the ceiling a single head's effect is read against."""
    change = arrays.clean[:, None] - arrays.corrupted
    return {
        "total_motif_effect": float(change[:, 0].mean()),
        "total_sham_effect": float(change[:, 1].mean()),
        "total_contrast": float((change[:, 0] - change[:, 1]).mean()),
    }


# --------------------------------------------------------------------------- inference (frozen audit procedure)


@dataclass
class AuditResult:
    grid: list[tuple[int, int]]
    effect: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    t: np.ndarray
    adjusted_p: np.ndarray
    rank_best: np.ndarray
    selected_rank: dict[str, Any]
    contrasts: dict[str, dict[str, Any]]


def run_audit_inference(
    y: np.ndarray,
    block_codes: np.ndarray,
    grid: Sequence[tuple[int, int]],
    bootstrap_rng: np.random.Generator,
    signflip_rng: np.random.Generator,
    bootstrap_draws: int,
    signflip_draws: int,
    selected: tuple[int, int] = SELECTED_HEAD,
) -> AuditResult:
    """The frozen Round 3 head-specificity statistics (``round3_heads.analyse_heads``) on ``y`` = (heads, sequences)."""
    _, _, n_blocks = rh.block_layout(block_codes)
    resample = rh.bootstrap_resample_array(bootstrap_rng, n_blocks, bootstrap_draws)
    signs = signflip_rng.integers(0, 2, size=(signflip_draws, n_blocks)) * 2 - 1
    result = rh.analyse_heads(y, block_codes, list(grid), resample, signs, selected)
    ranks = np.array([1 + int((result.effects > value).sum()) for value in result.effects])
    return AuditResult(
        grid=list(grid), effect=result.effects, ci_low=result.ci_low, ci_high=result.ci_high, t=result.t,
        adjusted_p=result.adjusted_p, rank_best=ranks, selected_rank=result.rank, contrasts=result.contrasts,
    )


# --------------------------------------------------------------------------- case-level versus cluster-level arm


def student_t_p(values: np.ndarray) -> np.ndarray:
    """Two-sided one-sample t-test p of mean zero for each column of ``values`` (rows are the units)."""
    n = values.shape[0]
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / math.sqrt(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, mean / np.where(se > 0, se, 1.0), 0.0)
    return np.asarray(2.0 * scipy_stats.t.sf(np.abs(t), df=n - 1))


def calibration_arm(
    pool_y: np.ndarray, pool_block: np.ndarray, params: Params, rng: np.random.Generator
) -> dict[str, float]:
    """Zero-mean-by-construction inference check on one model's own effect values.

    ``pool_y`` is ``(heads, sequences)`` for a large pool of independent blocks. Every head is centred at its pool
    mean, so the null hypothesis 'population mean effect is zero' holds exactly for the resampling population (blocks
    drawn with replacement from the pool). Each replicate draws ``audit_blocks`` blocks and applies, per head, the
    case-level paired t (sequences as independent units) and the cluster-level t (block means), and, across all
    heads, the max-|t| sign-flip test with block flips (the frozen procedure, CR0 studentised) and with sequence flips.
    """
    heads = pool_y.shape[0]
    centred = pool_y - pool_y.mean(axis=1, keepdims=True)
    block_ids = np.unique(pool_block)
    members = [np.flatnonzero(pool_block == b) for b in block_ids]
    size = len(members[0])
    require(all(len(m) == size for m in members), "pool blocks must have equal size")
    member_matrix = np.stack(members)  # (pool blocks, size)
    reps, flips = params.calibration_replicates, params.calibration_signflips
    n_blocks = params.audit_blocks
    cluster_rej = np.zeros((reps, heads), dtype=bool)
    case_rej = np.zeros((reps, heads), dtype=bool)
    cluster_fw = np.zeros(reps, dtype=bool)
    case_fw = np.zeros(reps, dtype=bool)
    for rep in range(reps):
        chosen = rng.integers(0, member_matrix.shape[0], size=n_blocks)
        index = member_matrix[chosen]  # (n_blocks, size)
        values = centred[:, index.reshape(-1)]  # (heads, n_blocks * size)
        block_sum = values.reshape(heads, n_blocks, size).sum(axis=2).T  # (blocks, heads)
        cluster_rej[rep] = student_t_p(block_sum / size) <= FLAG_LEVEL
        case_rej[rep] = student_t_p(values.T) <= FLAG_LEVEL
        counts = np.full(n_blocks, float(size))
        signs = rng.integers(0, 2, size=(flips, n_blocks)) * 2 - 1
        t, _, _ = rh.cr0_studentized(block_sum, counts, n_blocks * size)
        maxima = rh.signflip_max_t(block_sum, counts, n_blocks * size, signs)
        cluster_fw[rep] = bool((rh.signflip_adjusted_p(t[0], maxima, denominator=flips + 1) <= FLAG_LEVEL).any())
        seq_signs = rng.integers(0, 2, size=(flips, n_blocks * size)) * 2 - 1
        seq_sums = values.T
        ones = np.ones(n_blocks * size)
        t_case, _, _ = rh.cr0_studentized(seq_sums, ones, n_blocks * size)
        maxima_case = rh.signflip_max_t(seq_sums, ones, n_blocks * size, seq_signs)
        case_fw[rep] = bool((rh.signflip_adjusted_p(t_case[0], maxima_case, denominator=flips + 1) <= FLAG_LEVEL).any())
    icc = float(np.mean([intraclass_correlation(pool_y[h], pool_block) for h in range(heads)]))
    pool_block_means = centred[:, member_matrix].mean(axis=2)  # (heads, pool blocks)
    return {
        "pool_sequences": float(pool_y.shape[1]),
        "mean_abs_skew": float(np.nanmean(np.abs(scipy_stats.skew(pool_block_means, axis=1)))),
        "mean_excess_kurtosis": float(np.nanmean(scipy_stats.kurtosis(pool_block_means, axis=1))),
        "mean_icc": icc,
        "design_effect": 1.0 + (size - 1.0) * icc,
        "tests": float(reps * heads),
        "cluster_t_rejections": float(cluster_rej.sum()),
        "case_t_rejections": float(case_rej.sum()),
        "replicates": float(reps),
        "cluster_fw_rejections": float(cluster_fw.sum()),
        "case_fw_rejections": float(case_fw.sum()),
    }


ANCHOR_COLUMNS: tuple[str, ...] = (
    "source", "pool_sequences", "mean_icc", "design_effect", "mean_abs_skew", "mean_excess_kurtosis", "heads", "replicates",
    "tests", "cluster_t_rejections", "case_t_rejections", "cluster_fw_rejections", "case_fw_rejections",
)


def anchor_arm(params: Params, rho: float = 0.7, cluster_size: int = 3, clusters: int = 20, heads: int = 24) -> dict[str, Any]:
    """The same calibration machinery on independent Gaussian clustered nulls in the repo's stress layout
    (``src.round2_benchmark``: 20 clusters of 3, rho 0.7), as an anchor for the reference rates 0.2195 and 0.0455."""
    rng = make_rng("calibration", 99999)
    pool_clusters = 600
    shared = rng.standard_normal((heads, pool_clusters))
    resid = rng.standard_normal((heads, pool_clusters * cluster_size))
    y = math.sqrt(rho) * np.repeat(shared, cluster_size, axis=1) + math.sqrt(1.0 - rho) * resid
    anchor_params = replace(params, audit_blocks=clusters, calibration_replicates=params.calibration_replicates * 5 // 4)
    stats = calibration_arm(y, np.repeat(np.arange(pool_clusters), cluster_size), anchor_params, rng)
    return {
        "source": f"gaussian_{clusters}x{cluster_size}_rho{rho}", "heads": heads,
        **{key: (_round(value) if key in ("mean_icc", "design_effect", "mean_abs_skew", "mean_excess_kurtosis") else int(value))
           for key, value in stats.items() if key in ANCHOR_COLUMNS},
    }


# --------------------------------------------------------------------------- one job


JOB_COLUMNS: tuple[str, ...] = (
    "condition", "role", "seed", "routing", "label_rule", "motif", "train_accuracy", "val_accuracy", "train_loss",
    "total_motif_effect", "total_sham_effect", "total_contrast", "selected_effect", "selected_t",
    "selected_adjusted_p", "selected_best_rank", "selected_worst_rank", "selected_recovery", "n_flagged",
    "any_flagged", "top_layer", "top_head", "top_effect", "top_adjusted_p", "max_abs_t", "layer0_flagged",
    "layer0_top_share", "layer0_top_recovery", "layer0_rank1_head", "selected_ci_excludes_zero", "mean_audit_icc",
    "max_abs_effect", "contrast_all_estimate", "contrast_all_p_holm", "contrast_same_layer_p_holm",
)
HEAD_COLUMNS: tuple[str, ...] = (
    "condition", "seed", "layer", "head", "effect", "ci_low", "ci_high", "t", "adjusted_p", "best_rank",
)
CALIBRATION_COLUMNS: tuple[str, ...] = (
    "condition", "layout", "seed", "pool_sequences", "mean_icc", "design_effect", "mean_abs_skew", "mean_excess_kurtosis", "heads", "replicates", "tests",
    "cluster_t_rejections", "case_t_rejections", "cluster_fw_rejections", "case_fw_rejections",
)


@dataclass
class JobOutput:
    row: dict[str, Any]
    heads: list[dict[str, Any]]
    calibration: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _round(value: float) -> float:
    return float(f"{value:.10g}")


def run_job(condition: Condition, seed_index: int, params: Params, with_calibration: bool = True) -> JobOutput:
    """Train one model and run the full audit (and the inference arm for null conditions)."""
    torch.set_num_threads(1)
    seed = seed_index + params.seed_offset
    motif = MOTIFS[condition.motif]
    m_index = motif_index(condition.motif)
    train = generate_dataset(make_rng("train", seed, m_index), params.train_blocks, params.per_block, params, motif)
    val = generate_dataset(make_rng("val", seed, m_index), params.val_blocks, params.per_block, params, motif)
    model = build_model(params, motif, condition.routing, torch_seed(seed, m_index, condition.routing))
    fit = train_model(model, params, train, condition.label_rule, make_rng("batches", seed, m_index), val)
    audit = build_audit_set(make_rng("audit", seed, m_index), params.audit_blocks, params.audit_per_block, params, motif)
    arrays = audit_arrays(model, audit, params)
    y = sequence_effects(arrays)
    grid = params.grid()
    result = run_audit_inference(
        y, arrays.block_codes, grid, make_rng("bootstrap", seed, m_index), make_rng("signflip", seed, m_index),
        params.bootstrap_draws, params.signflip_draws,
    )
    totals = total_contrast(arrays)
    selected_index = grid.index(SELECTED_HEAD)
    flagged = result.adjusted_p <= FLAG_LEVEL
    abs_t = np.abs(result.t)
    top = int(abs_t.argmax())
    layer0 = np.arange(params.n_heads)
    layer0_effects = result.effect[layer0]
    positive = np.clip(layer0_effects, 0.0, None)
    share = float(positive.max() / positive.sum()) if positive.sum() > 0 else float("nan")
    ranks_layer0 = [1 + int((layer0_effects > v).sum()) for v in layer0_effects]
    ci_excludes = bool((result.ci_low[selected_index] > 0) or (result.ci_high[selected_index] < 0))
    mean_icc = float(np.mean([intraclass_correlation(y[h], arrays.block_codes) for h in range(y.shape[0])]))
    row: dict[str, Any] = {
        "condition": condition.name, "role": condition.role, "seed": seed_index, "routing": condition.routing,
        "label_rule": condition.label_rule, "motif": condition.motif,
        "train_accuracy": fit["train_accuracy"], "val_accuracy": fit["val_accuracy"], "train_loss": fit["train_loss"],
        **totals,
        "selected_effect": float(result.effect[selected_index]), "selected_t": float(result.t[selected_index]),
        "selected_adjusted_p": float(result.adjusted_p[selected_index]),
        "selected_best_rank": int(result.selected_rank["best_rank"]),
        "selected_worst_rank": int(result.selected_rank["worst_rank"]),
        "selected_recovery": float(result.effect[selected_index] / totals["total_contrast"])
        if abs(totals["total_contrast"]) > 1e-12 else float("nan"),
        "n_flagged": int(flagged.sum()), "any_flagged": int(flagged.any()),
        "top_layer": grid[top][0], "top_head": grid[top][1], "top_effect": float(result.effect[top]),
        "top_adjusted_p": float(result.adjusted_p[top]), "max_abs_t": float(abs_t.max()),
        "layer0_flagged": int(flagged[layer0].sum()), "layer0_top_share": share,
        "layer0_top_recovery": float(layer0_effects.max() / totals["total_contrast"])
        if abs(totals["total_contrast"]) > 1e-12 else float("nan"),
        "max_abs_effect": float(np.abs(result.effect).max()),
        "contrast_all_estimate": float(result.contrasts["vs_other_143"]["estimate"]),
        "contrast_all_p_holm": float(result.contrasts["vs_other_143"]["p_holm"]),
        "contrast_same_layer_p_holm": float(result.contrasts["vs_other_11_same_layer"]["p_holm"]),
        "layer0_rank1_head": int(np.flatnonzero(np.array(ranks_layer0) == 1)[0]),
        "selected_ci_excludes_zero": int(ci_excludes), "mean_audit_icc": mean_icc,
    }
    row = {key: (_round(value) if isinstance(value, float) else value) for key, value in row.items()}
    head_rows = [
        {
            "condition": condition.name, "seed": seed_index, "layer": layer, "head": head,
            "effect": _round(float(result.effect[i])), "ci_low": _round(float(result.ci_low[i])),
            "ci_high": _round(float(result.ci_high[i])), "t": _round(float(result.t[i])),
            "adjusted_p": _round(float(result.adjusted_p[i])), "best_rank": int(result.rank_best[i]),
        }
        for i, (layer, head) in enumerate(grid)
    ]
    calibration: list[dict[str, Any]] = []
    if with_calibration and condition.role == "null":
        for layout in params.calibration_layouts:
            pool = build_audit_set(
                make_rng("pool", seed, m_index), params.pool_blocks, params.audit_per_block, params, motif, layout
            )
            pool_arrays = audit_arrays(model, pool, params)
            stats = calibration_arm(
                sequence_effects(pool_arrays), pool_arrays.block_codes, params, make_rng("calibration", seed, m_index)
            )
            calibration.append({
                "condition": condition.name, "layout": layout, "seed": seed_index, "heads": len(grid),
                **{key: (_round(value) if key in ("mean_icc", "design_effect", "mean_abs_skew", "mean_excess_kurtosis") else int(value)) for key, value in stats.items()
                   if key in CALIBRATION_COLUMNS},
            })
    return JobOutput(row=row, heads=head_rows, calibration=calibration)


# --------------------------------------------------------------------------- statistics for summaries


def wilson(successes: int, n: int, level: float = 0.95) -> list[float]:
    """Wilson score interval; same formula as ``src.round2_benchmark._wilson``."""
    z = float(scipy_stats.norm.ppf((1 + level) / 2))
    rate = successes / n
    scale = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / scale
    half = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / scale
    low = 0.0 if successes == 0 else center - half
    high = 1.0 if successes == n else center + half
    return [_round(low), _round(high)]


def rate(successes: int, n: int) -> dict[str, Any]:
    return {"successes": int(successes), "n": int(n), "rate": _round(successes / n) if n else None,
            "wilson95": wilson(successes, n) if n else None}


def csv_text(columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row[c] for c in columns])
    return buffer.getvalue()


def parse_csv(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def numeric(rows: Sequence[Mapping[str, str]], column: str) -> np.ndarray:
    return np.array([float(r[column]) for r in rows], dtype=float)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def _mean_and_range(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size), "mean": _round(float(values.mean())), "median": _round(float(np.median(values))),
        "min": _round(float(values.min())), "max": _round(float(values.max())),
    }


def _bool_column(rows: Sequence[Mapping[str, str]], column: str) -> np.ndarray:
    return numeric(rows, column) > 0.5


def summarise(
    per_seed_csv: str, heads_csv: str, calibration_csv: str, design: Mapping[str, Any], anchor_csv: str = ""
) -> dict[str, Any]:
    """Every reported number, recomputed from the per-seed CSV files and the frozen design (used by ``check``)."""
    rows = parse_csv(per_seed_csv)
    head_rows = parse_csv(heads_csv)
    calibration_rows = parse_csv(calibration_csv)
    criteria = design["criteria"]
    names = [c["name"] for c in design["conditions"]]
    by_condition = {name: [r for r in rows if r["condition"] == name] for name in names}
    n_heads = int(design["params"]["n_layers"]) * int(design["params"]["n_heads"])
    conditions: dict[str, Any] = {}
    for name in names:
        subset = by_condition[name]
        n = len(subset)
        if n == 0:
            conditions[name] = {"n_seeds": 0}
            continue
        adjusted = numeric(subset, "selected_adjusted_p")
        best_rank = numeric(subset, "selected_best_rank")
        any_flag = _bool_column(subset, "any_flagged")
        flagged_selected = adjusted <= FLAG_LEVEL
        rank1 = best_rank == 1
        top_heads = [(int(r["top_layer"]), int(r["top_head"])) for r in subset]
        top_counts: dict[str, int] = {}
        for layer, head in top_heads:
            top_counts[f"{layer}/{head}"] = top_counts.get(f"{layer}/{head}", 0) + 1
        layer0_rank1: dict[str, int] = {}
        for r in subset:
            key = str(int(float(r["layer0_rank1_head"])))
            layer0_rank1[key] = layer0_rank1.get(key, 0) + 1
        conditions[name] = {
            "n_seeds": n,
            "val_accuracy": _mean_and_range(numeric(subset, "val_accuracy")),
            "train_accuracy": _mean_and_range(numeric(subset, "train_accuracy")),
            "total_contrast": _mean_and_range(numeric(subset, "total_contrast")),
            "selected_effect": _mean_and_range(numeric(subset, "selected_effect")),
            "selected_recovery": _mean_and_range(numeric(subset, "selected_recovery")[np.isfinite(numeric(subset, "selected_recovery"))]),
            "selected_flagged": rate(int(flagged_selected.sum()), n),
            "selected_rank1": rate(int(rank1.sum()), n),
            "selected_rank1_and_flagged": rate(int((rank1 & flagged_selected).sum()), n),
            "selected_detected": rate(int((rank1 & flagged_selected & (numeric(subset, "contrast_all_p_holm") <= FLAG_LEVEL)).sum()), n),
            "layer0_top_recovery": _mean_and_range(_finite(numeric(subset, "layer0_top_recovery"))),
            "max_abs_effect": _mean_and_range(numeric(subset, "max_abs_effect")),
            "selected_ci_excludes_zero": rate(int(_bool_column(subset, "selected_ci_excludes_zero").sum()), n),
            "any_head_flagged": rate(int(any_flag.sum()), n),
            "n_flagged": _mean_and_range(numeric(subset, "n_flagged")),
            "layer0_flagged": _mean_and_range(numeric(subset, "layer0_flagged")),
            "layer0_top_share": _mean_and_range(numeric(subset, "layer0_top_share")[np.isfinite(numeric(subset, "layer0_top_share"))]),
            "top_head_counts": dict(sorted(top_counts.items())),
            "layer0_rank1_head_counts": dict(sorted(layer0_rank1.items())),
            "mean_audit_icc": _mean_and_range(numeric(subset, "mean_audit_icc")),
        }
    calibration: dict[str, Any] = {}
    layouts = sorted({r["layout"] for r in calibration_rows})
    for layout in layouts:
        in_layout = [r for r in calibration_rows if r["layout"] == layout]
        for name in sorted({r["condition"] for r in in_layout}):
            subset = [r for r in in_layout if r["condition"] == name]
            per_model_cluster = np.array([float(r["cluster_t_rejections"]) / float(r["tests"]) for r in subset])
            per_model_case = np.array([float(r["case_t_rejections"]) / float(r["tests"]) for r in subset])
            calibration[f"{name}/{layout}"] = {
                **_pool_calibration(subset),
                "per_model_cluster_t_rate": _mean_and_range(per_model_cluster),
                "per_model_case_t_rate": _mean_and_range(per_model_case),
                "wilson_note": "Wilson intervals treat tests as independent; heads, replicates and resamples of one pool are "
                               "dependent, so these intervals are too narrow. The per-model ranges show the between-model spread.",
            }
        calibration[f"pooled/{layout}"] = _pool_calibration(in_layout)
    head_effects: dict[str, Any] = {}
    for name in names:
        subset = [r for r in head_rows if r["condition"] == name]
        if not subset:
            continue
        per_head: dict[str, Any] = {}
        for layer in range(int(design["params"]["n_layers"])):
            for head in range(int(design["params"]["n_heads"])):
                cell = [r for r in subset if int(r["layer"]) == layer and int(r["head"]) == head]
                per_head[f"{layer}/{head}"] = {
                    "mean_effect": _round(float(numeric(cell, "effect").mean())),
                    "flag_rate": _round(float((numeric(cell, "adjusted_p") <= FLAG_LEVEL).mean())),
                }
        head_effects[name] = per_head
    anchor_rows = parse_csv(anchor_csv) if anchor_csv else []
    if anchor_rows:
        calibration["anchor_gaussian"] = _pool_calibration(anchor_rows)
    summary: dict[str, Any] = {
        "heads_per_model": n_heads, "conditions": conditions, "calibration": calibration, "head_effects": head_effects,
        "derived": derived_metrics(rows, head_rows, conditions, calibration, design),
    }
    summary["criteria"] = evaluate_criteria(summary, criteria)
    return summary


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _pool_calibration(subset: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    tests = int(sum(float(r["tests"]) for r in subset))
    replicates = int(sum(float(r["replicates"]) for r in subset))
    return {
        "models": len(subset), "tests": tests, "replicates": replicates,
        "mean_icc": _mean_and_range(numeric(subset, "mean_icc")),
        "design_effect": _mean_and_range(numeric(subset, "design_effect")),
        "mean_abs_skew": _mean_and_range(numeric(subset, "mean_abs_skew")),
        "mean_excess_kurtosis": _mean_and_range(numeric(subset, "mean_excess_kurtosis")),
        "cluster_t_per_head": rate(int(sum(float(r["cluster_t_rejections"]) for r in subset)), tests),
        "case_t_per_head": rate(int(sum(float(r["case_t_rejections"]) for r in subset)), tests),
        "cluster_signflip_familywise": rate(int(sum(float(r["cluster_fw_rejections"]) for r in subset)), replicates),
        "case_signflip_familywise": rate(int(sum(float(r["case_fw_rejections"]) for r in subset)), replicates),
    }


MATERIAL_FRACTION = 0.05


def derived_metrics(
    rows: Sequence[Mapping[str, str]], head_rows: Sequence[Mapping[str, str]], conditions: Mapping[str, Any],
    calibration: Mapping[str, Any], design: Mapping[str, Any],
) -> dict[str, Any]:
    """Quantities that combine conditions: effect-size-aware flags, case-minus-cluster gaps, rank-1 concentration."""
    out: dict[str, Any] = {"material_fraction_of_planted_effect": MATERIAL_FRACTION}
    planted = [float(r["selected_effect"]) for r in rows if r["condition"] == "planted"]
    if planted:
        threshold = MATERIAL_FRACTION * float(np.median(planted))
        out["planted_median_selected_effect"] = _round(float(np.median(planted)))
        out["material_threshold"] = _round(threshold)
        for name in [c["name"] for c in design["conditions"] if c["role"] == "null"]:
            seeds = sorted({int(r["seed"]) for r in head_rows if r["condition"] == name})
            hits = 0
            for seed in seeds:
                cell = [r for r in head_rows if r["condition"] == name and int(r["seed"]) == seed]
                hits += int(any(float(r["adjusted_p"]) <= FLAG_LEVEL and abs(float(r["effect"])) >= threshold for r in cell))
            out[f"{name}_material_flag"] = rate(hits, len(seeds)) if seeds else None
    pooled = calibration.get("pooled/tight")
    if pooled:
        out["case_minus_cluster_t_rate"] = _round(pooled["case_t_per_head"]["rate"] - pooled["cluster_t_per_head"]["rate"])
        out["case_minus_cluster_familywise_rate"] = _round(
            pooled["case_signflip_familywise"]["rate"] - pooled["cluster_signflip_familywise"]["rate"]
        )
    dist = conditions.get("distributed", {})
    if dist.get("n_seeds"):
        counts = dist["layer0_rank1_head_counts"]
        out["distributed_max_rank1_frequency"] = _round(max(counts.values()) / dist["n_seeds"])
    return out


def default_criteria() -> list[dict[str, Any]]:
    """Pre-specified criteria, fixed in the design file before the final run."""
    def c(cid: str, description: str, metric: str, op: str, threshold: Any, gate: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"id": cid, "description": description, "metric": metric, "op": op, "threshold": threshold}
        if gate:
            out["applies_if"] = gate
        return out

    icc_gate = {"metric": "calibration.pooled/tight.mean_icc.mean", "op": ">=", "threshold": 0.15}
    return [
        c("C1", "Detection: planted head (0,0) has best rank 1, max-|t| adjusted p <= 0.05 and Holm p <= 0.05 for its "
          "contrast against all other heads, in at least 90% of planted seeds",
          "conditions.planted.selected_detected.rate", ">=", 0.90),
        c("C2", "Replication on a second planted motif (12-mer, different sequence): same detection rate >= 0.90",
          "conditions.planted_rep.selected_detected.rate", ">=", 0.90),
        c("C3", "Effect size: the planted head recovers at least 10% of the full clean-minus-corrupted contrast (median)",
          "conditions.planted.selected_recovery.median", ">=", 0.10),
        c("C4", "Null (decoy label rule), literal criterion: at most 10% of seeds have any head with adjusted p <= 0.05",
          "conditions.null_decoy.any_head_flagged.rate", "<=", 0.10),
        c("C5", "Null (pure label noise), literal criterion: at most 10% of seeds have any head with adjusted p <= 0.05",
          "conditions.null_noise.any_head_flagged.rate", "<=", 0.10),
        c("C6", "Null (decoy), effect-size-aware: at most 10% of seeds have a head with adjusted p <= 0.05 AND |effect| >= 5% "
          "of the planted median effect", "derived.null_decoy_material_flag.rate", "<=", 0.10),
        c("C7", "Null (noise), effect-size-aware: same as C6", "derived.null_noise_material_flag.rate", "<=", 0.10),
        c("C8", "Cluster-level calibration: per-head cluster-level t rejection rate under the exact-null pool within [0.03, 0.07]",
          "calibration.pooled/tight.cluster_t_per_head.rate", "between", [0.03, 0.07]),
        c("C9", "Cluster-level calibration: family-wise rate of the frozen block sign-flip max-|t| test <= 0.07",
          "calibration.pooled/tight.cluster_signflip_familywise.rate", "<=", 0.07),
        c("C10", "Case-level over-rejection: per-head case-level t rate exceeds the cluster-level rate by >= 0.03 "
          "(applies only if the mean within-block ICC of the effect values is >= 0.15)",
          "derived.case_minus_cluster_t_rate", ">=", 0.03, icc_gate),
        c("C11", "Case-level over-rejection, family-wise: sequence-level sign flips exceed block-level sign flips by >= 0.03 "
          "(same ICC gate)", "derived.case_minus_cluster_familywise_rate", ">=", 0.03, icc_gate),
        c("C12", "Mis-specification: with the side channel routed to all layer-0 heads, the median share of the top layer-0 head "
          "in the positive layer-0 effects is <= 0.50", "conditions.distributed.layer0_top_share.median", "<=", 0.50),
        c("C13", "Mis-specification: no single layer-0 head is rank 1 in more than 50% of distributed seeds",
          "derived.distributed_max_rank1_frequency", "<=", 0.50),
        c("C14", "Contrast with the single-head mechanism: planted median top-head share of layer-0 effects >= 0.80",
          "conditions.planted.layer0_top_share.median", ">=", 0.80),
        c("C15", "Anchor: the same machinery on Gaussian clustered nulls (20 clusters of 3, rho 0.7, as in the repo benchmark) "
          "gives a case-level per-head t rejection rate within [0.17, 0.27] (repo reference 0.2195)",
          "calibration.anchor_gaussian.case_t_per_head.rate", "between", [0.17, 0.27]),
        c("C16", "Anchor: cluster-level per-head t rejection rate on the same Gaussian nulls within [0.03, 0.07] "
          "(repo reference 0.0455)", "calibration.anchor_gaussian.cluster_t_per_head.rate", "between", [0.03, 0.07]),
    ]


def evaluate_criteria(summary: Mapping[str, Any], criteria: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate each pre-specified criterion from the summary alone. ``metric`` is a path into the summary."""
    out: list[dict[str, Any]] = []
    for criterion in criteria:
        value = _lookup(summary, criterion["metric"])
        threshold = criterion["threshold"]
        gate = criterion.get("applies_if")
        applicable = True
        gate_value = None
        if gate is not None:
            gate_value = _lookup(summary, gate["metric"])
            applicable = gate_value is not None and _compare(gate_value, gate["op"], gate["threshold"])
        if value is None:
            met: bool | None = None
        elif not applicable:
            met = None
        else:
            met = _compare(value, criterion["op"], threshold)
        out.append({
            "id": criterion["id"], "description": criterion["description"], "metric": criterion["metric"],
            "op": criterion["op"], "threshold": threshold, "value": value, "applicable": applicable,
            "gate_value": gate_value, "met": met,
        })
    return out


def _lookup(summary: Mapping[str, Any], path: str) -> Any:
    node: Any = summary
    for part in path.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        else:
            return None
    return node


def _compare(value: float, op: str, threshold: Any) -> bool:
    if op == "between":
        return bool(threshold[0] <= value <= threshold[1])
    if op == ">=":
        return bool(value >= threshold)
    if op == "<=":
        return bool(value <= threshold)
    if op == ">":
        return bool(value > threshold)
    raise PlantedError(f"unknown comparison {op!r}")


def design_params(design: Mapping[str, Any]) -> Params:
    known = {f for f in Params.__dataclass_fields__}
    return Params(**{k: v for k, v in design["params"].items() if k in known})


def smoke_params(params: Params) -> Params:
    """Tiny settings for ``--smoke``: seconds, not a result."""
    return replace(
        params, length=80, margin=3, jitter=2, train_blocks=12, val_blocks=4, per_block=4, d_model=32,
        n_heads=4, n_layers=2, side_dim=8, epochs=2, batch_size=16, audit_blocks=6, audit_per_block=3, pool_blocks=12,
        bootstrap_draws=200, signflip_draws=199, calibration_replicates=10, calibration_signflips=99, n_seeds=2,
    )


def params_dict(params: Params) -> dict[str, Any]:
    return asdict(params)


# --------------------------------------------------------------------------- pool entry, design and report


def peak_memory_bytes() -> int | None:
    """Peak resident/working-set size of this process, if ``psutil`` exposes it."""
    try:
        import psutil
    except ImportError:  # pragma: no cover
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
    return None if peak is None else int(peak)


def job_entry(args: tuple[dict[str, Any], int, dict[str, Any], bool]) -> dict[str, Any]:
    """Process-pool entry point: plain-dict in, plain-dict out."""
    import time

    condition_dict, seed_index, params_dict_in, with_calibration = args
    params = Params(**params_dict_in)
    started = time.perf_counter()
    out = run_job(Condition(**condition_dict), seed_index, params, with_calibration)
    return {
        "row": out.row, "heads": out.heads, "calibration": out.calibration,
        "seconds": time.perf_counter() - started, "peak_memory_bytes": peak_memory_bytes(),
    }


def build_design(params: Params, code_hashes: Mapping[str, str], smoke: bool = False, pilot_receipt: str | None = None) -> dict[str, Any]:
    """The design file content: everything that must be fixed before the final run."""
    return {
        "schema_version": 1,
        "title": "Planted-mechanism and matched-null control for the head-attribution audit (synthetic)",
        "smoke": smoke,
        "claim_boundary": (
            "Synthetic sequences and a toy transformer. The control shows what the audit procedure does on models whose "
            "mechanism is known by construction. It says nothing about DNABERT-2, about real genomic motifs or about any "
            "biological system. The mechanism is planted in the architecture: a convolutional side channel into the keys and "
            "values of exactly one layer-0 head (or of all layer-0 heads in the mis-specification arm)."
        ),
        "params": asdict(params),
        "conditions": [asdict(c) for c in CONDITIONS],
        "motifs": {name: {"sequence": m.sequence, "decoy": m.decoy} for name, m in MOTIFS.items()},
        "seeds": {
            "master_seed": MASTER_SEED, "purposes": dict(PURPOSE), "n_seeds": params.n_seeds,
            "seed_indices": list(range(params.n_seeds)), "seed_offset": params.seed_offset,
            "stream": "numpy PCG64 SeedSequence(entropy=master_seed, spawn_key=(purpose, seed + offset, motif_index)); the "
                      "planted, null_decoy, null_noise and distributed conditions of one seed share their data streams (same "
                      "sequences, same label-noise mask) and differ only in the label rule or the routing",
            "pilot_seed_offset": 1000,
        },
        "task": {
            "alphabet": ALPHABET, "length": params.length,
            "label_rules": {
                "motif": "label = motif present XOR flip(label_noise)",
                "decoy": "label = decoy k-mer present XOR flip(label_noise) (same flips); the motif is planted at the same rate and is independent of the label",
                "noise": "label ~ Bernoulli(0.5) independent of every sequence feature",
            },
            "blocks": "each block shares a random template (sequences are copies with per-base resampling at mutation_rate) "
                      "and a block-level motif/decoy propensity sigmoid(N(0, block_presence_sd)); motif start = block base "
                      "position + uniform jitter",
        },
        "audit": {
            "edit": "transition substitution (A<->G, C<->T) at every base of the span",
            "motif_edit": "the planted motif span of a clean (motif-carrying) audit sequence",
            "sham_edit": "a span of the same length and the same substitution, uniform over the motif start range, never "
                         "overlapping the motif span or a decoy span; edits_per_sequence sham draws per sequence",
            "intervention": "edit-position denoising: the clean per-head context at the edited rows replaces the corrupted "
                            "run's head context in that layer; the decision score (logit) is read from the patched run",
            "endpoint": "(patched - corrupted) of the motif edit minus the same quantity of its sham edit, averaged within sequence",
            "statistics": "src.round3_heads.analyse_heads imported unchanged: block percentile bootstrap, CR0 studentised "
                          "t, max-|t| block sign flips across all heads, contrasts with Holm; flag = adjusted p <= 0.05",
            "selected_head": list(SELECTED_HEAD),
            "inherited_key_names": "contrast keys vs_other_143 / vs_other_11_same_layer keep their 144-head names; here they "
                                   "mean 'against all other heads' and 'against the other heads of layer 0'",
        },
        "audit_layouts": {name: dict(spec) for name, spec in AUDIT_LAYOUTS.items()},
        "calibration_arm": (
            "per trained null model, a pool of pool_blocks independent blocks is audited; each head is centred at its pool "
            "mean so the population null holds exactly; calibration_replicates audits of audit_blocks blocks drawn with "
            "replacement are tested by case-level t (sequences independent), cluster-level t (block means), and the "
            "max-|t| sign-flip test with block flips (frozen procedure) and with sequence flips"
        ),
        "criteria": default_criteria(),
        "code_sha256_lf": dict(code_hashes),
        "pilot_receipt_sha256": pilot_receipt,
        "environment_at_freeze": {"torch": torch.__version__, "numpy": np.__version__},
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}g}"


def fmt_rate(block: Mapping[str, Any] | None) -> str:
    if not block or block.get("rate") is None:
        return "n/a"
    low, high = block["wilson95"]
    return f"{block['successes']}/{block['n']} = {fmt(block['rate'])} [{fmt(low)}, {fmt(high)}]"


def render_report(summary: Mapping[str, Any], design: Mapping[str, Any], design_sha256: str) -> str:
    """Markdown report generated only from the summary and the design; interpretation is written elsewhere."""
    lines: list[str] = []
    add = lines.append
    params = design["params"]
    add("# Planted-mechanism control: results (synthetic; generated from `summary.json`)")
    add("")
    add(f"Design SHA-256 (LF-normalised): `{design_sha256}`. Seeds per condition: {params['n_seeds']} "
        f"(indices 0-{params['n_seeds'] - 1}, offset {params['seed_offset']}). Heads per model: {summary['heads_per_model']} "
        f"({params['n_layers']} layers x {params['n_heads']} heads). Audit layout: {params['audit_blocks']} blocks x "
        f"{params['audit_per_block']} sequences, {params['edits_per_sequence']} sham edits per sequence.")
    add("")
    add("Claim boundary: " + design["claim_boundary"])
    add("")
    add("## Pre-specified criteria")
    add("")
    add("| id | criterion | observed | threshold | met |")
    add("|---|---|---|---|---|")
    for item in summary["criteria"]:
        threshold = f"{item['op']} {item['threshold']}"
        gate = "" if item["applicable"] else " (gate not met: not applicable)"
        met = "not evaluable" if item["met"] is None else ("MET" if item["met"] else "NOT MET")
        add(f"| {item['id']} | {item['description']}{gate} | {fmt(item['value'])} | {threshold} | {met} |")
    add("")
    add("## Per-condition results")
    add("")
    add("Detected = planted head (0,0) has best rank 1, max-|t| adjusted p <= 0.05 and Holm p <= 0.05 for its contrast against "
        "all other heads. Intervals are Wilson 95%.")
    add("")
    add("| condition | seeds | val. accuracy (median) | (0,0) rank 1 | (0,0) adj. p <= 0.05 | detected | any head adj. p <= 0.05 | "
        "heads flagged (median) | (0,0) recovery (median) |")
    add("|---|---|---|---|---|---|---|---|---|")
    roles = {c["name"]: c["role"] for c in design["conditions"]}
    for name, c in summary["conditions"].items():
        if not c.get("n_seeds"):
            continue
        recovery = "n/a (null)" if roles.get(name) == "null" else fmt(c["selected_recovery"].get("median"))
        add(f"| {name} | {c['n_seeds']} | {fmt(c['val_accuracy']['median'])} | {fmt_rate(c['selected_rank1'])} | "
            f"{fmt_rate(c['selected_flagged'])} | {fmt_rate(c['selected_detected'])} | {fmt_rate(c['any_head_flagged'])} | "
            f"{fmt(c['n_flagged']['median'])} | {recovery} |")
    add("")
    derived = summary["derived"]
    add("## Effect-size-aware null flags")
    add("")
    add(f"Planted median effect of head (0,0): {fmt(derived.get('planted_median_selected_effect'))} logits; material threshold "
        f"(5%): {fmt(derived.get('material_threshold'))}.")
    add("")
    for name in ("null_decoy", "null_noise"):
        block = derived.get(f"{name}_material_flag")
        c = summary["conditions"].get(name, {})
        if block:
            add(f"- {name}: any head with adj. p <= 0.05 AND |effect| >= threshold: {fmt_rate(block)}; "
                f"largest |head effect| (mean over seeds) {fmt(c['max_abs_effect']['mean'])}.")
    add("")
    add("## Case-level versus cluster-level inference (exact-null pool, trained null models)")
    add("")
    add("Repo reference (`paper/round2/benchmark.json`, clustered Gaussian stress layout, 20 clusters of 3, rho 0.7): case-level paired t "
        "0.2195, cluster-level t 0.0455.")
    add("")
    add("| source (condition/layout) | models | mean ICC | design effect | mean abs. skew of block means | case t per head | "
        "cluster t per head | case sign-flip FWER | cluster sign-flip FWER |")
    add("|---|---|---|---|---|---|---|---|---|")
    for name, block in summary["calibration"].items():
        add(f"| {name} | {block['models']} | {fmt(block['mean_icc']['mean'])} | {fmt(block['design_effect']['mean'])} | "
            f"{fmt(block['mean_abs_skew']['mean'])} | "
            f"{fmt_rate(block['case_t_per_head'])} | {fmt_rate(block['cluster_t_per_head'])} | "
            f"{fmt_rate(block['case_signflip_familywise'])} | {fmt_rate(block['cluster_signflip_familywise'])} |")
    add("")
    add("Wilson intervals treat the tests as independent; heads, replicates and resamples of one pool are dependent, so they are "
        "too narrow. `summary.json` holds the per-model spread.")
    add("")
    add("## Mis-specification arm (side channel routed to every layer-0 head)")
    add("")
    add("| condition | median top-head share of layer-0 effects | median top layer-0 head recovery | layer-0 rank-1 head counts | layer-0 heads flagged (median) |")
    add("|---|---|---|---|---|")
    for name in ("planted", "distributed"):
        c = summary["conditions"].get(name)
        if not c or not c.get("n_seeds"):
            continue
        add(f"| {name} | {fmt(c['layer0_top_share']['median'])} | {fmt(c['layer0_top_recovery']['median'])} | "
            f"{json.dumps(c['layer0_rank1_head_counts'], sort_keys=True)} | {fmt(c['layer0_flagged']['median'])} |")
    add("")
    add("## Head-level means")
    add("")
    for name, table in summary["head_effects"].items():
        ranked = sorted(table.items(), key=lambda kv: -abs(kv[1]["mean_effect"]))[:6]
        cells = ", ".join(f"{head}: {fmt(v['mean_effect'])} (flag rate {fmt(v['flag_rate'])})" for head, v in ranked)
        add(f"- {name}, six largest mean |effect| (layer/head: mean effect over seeds): {cells}")
    add("")
    add("## Limitations")
    add("")
    add("- Toy transformer, synthetic data, planted architecture: not evidence about DNABERT-2 or any biology.")
    add("- The mechanism is planted by routing a convolutional side channel into one head, so detection tests the audit "
        "statistics, not the discovery of an unknown mechanism.")
    add("- The max-|t| statistic is scale free: deterministic, tiny effects can have large t. The effect-size-aware "
        "criteria report this separately.")
    add("- Within-block correlation here comes from shared templates and motif positions; its size (ICC) is reported, not tuned to match any real cohort.")
    add("")
    return "\n".join(lines)
