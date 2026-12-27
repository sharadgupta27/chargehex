"""SiteNet: a neural network that scores every candidate site in a hexagon.

The target is "at least one new device in this hexagon", which is the same as "not all sites stay
without one". The network follows that structure (multiple-instance learning):

    P(new device) = 1 - (1 - p_background) * product over sites of (1 - p_site)

Each site is described by its type, its chain, how far the chain's rollout has come and which
chargers are near. The background term covers everything that is not tied to a known site.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch import nn

from chargehex import sites as site_module
from chargehex.config import HORIZON_MONTHS, NETWORK_FEATURES, SEED, TARGET

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUARTERS = HORIZON_MONTHS // 3
BATCHES = 4  # training batches per cutoff date
MAX_COUNT = 20.0  # a few hexagons receive hundreds of devices at once


@dataclass
class Snapshot:
    """Hexagons at one cutoff date, with their sites and existing devices."""

    cutoff: pd.Timestamp
    table: pd.DataFrame  # h3 and the features, plus the target where it is known
    sites: pd.DataFrame
    devices: pd.DataFrame
    outcomes: pd.DataFrame | None  # new devices per quarter

    def subset(self, mask: np.ndarray) -> Snapshot:
        """Only the hexagons selected by a boolean mask, and what is inside them."""
        table = self.table[np.asarray(mask)].reset_index(drop=True)
        inside = set(table["h3"])
        return Snapshot(
            self.cutoff,
            table,
            self.sites[self.sites["h3"].isin(inside)],
            self.devices[self.devices["h3"].isin(inside)],
            None if self.outcomes is None else self.outcomes[np.asarray(mask)],
        )


def quarterly_counts(chargers: pd.DataFrame, cutoff: pd.Timestamp, cells) -> pd.DataFrame:
    """New devices in each quarter after the cutoff."""
    counts = {}
    for quarter in range(QUARTERS):
        start = cutoff + pd.DateOffset(months=3 * quarter)
        end = cutoff + pd.DateOffset(months=3 * (quarter + 1))
        window = chargers[chargers["date"].ge(start) & chargers["date"].lt(end)]
        counts[quarter] = window.groupby("h3").size().reindex(cells, fill_value=0)
    return pd.DataFrame(counts)


def make_snapshots(
    table: pd.DataFrame, sites: pd.DataFrame, chargers: pd.DataFrame
) -> list[Snapshot]:
    """Split a feature table into one snapshot per cutoff. Outcomes need a target column."""
    snapshots = []
    for cutoff, rows in table.groupby("cutoff"):
        rows = rows.reset_index(drop=True)
        snapshots.append(
            Snapshot(
                cutoff,
                rows,
                site_module.site_context(sites, chargers, cutoff.date()),
                site_module.device_context(chargers, cutoff.date()),
                quarterly_counts(chargers, cutoff, rows["h3"]) if TARGET in rows else None,
            )
        )
    return snapshots


class Encoder:
    """Turns snapshots into tensors. Every statistic is learned from the training snapshots."""

    def __init__(self, train: Sequence[Snapshot], features: Sequence[str] = NETWORK_FEATURES):
        self.features = list(features)
        values = np.concatenate([s.table[self.features].to_numpy("float32") for s in train])
        self.missing = np.isnan(values).any(axis=0)
        self.scaler = StandardScaler().fit(np.log1p(values))
        self.quantiles = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=SEED
        ).fit(values)
        site_rows = pd.concat([s.sites for s in train])
        self.site_scaler = StandardScaler().fit(site_rows[site_module.SITE_COLUMNS])
        self.device_scaler = StandardScaler().fit(
            pd.concat([s.devices for s in train])[site_module.DEVICE_COLUMNS]
        )
        # Number 0 is reserved for chains and kinds that did not exist in the training data.
        self.chains = {name: i + 1 for i, name in enumerate(sorted(site_rows["chain"].unique()))}
        self.kinds = {name: i + 1 for i, name in enumerate(sorted(site_rows["kind"].unique()))}

    @property
    def width(self) -> int:
        """Number of inputs per hexagon."""
        return 2 * len(self.features) + int(self.missing.sum())

    def encode(self, snapshot: Snapshot) -> dict[str, torch.Tensor]:
        """Tensors for one snapshot. Outcomes are not included."""
        values = snapshot.table[self.features].to_numpy("float32")
        # Two views of each number: its size on a log scale, and its rank among all hexagons.
        size = np.clip(self.scaler.transform(np.log1p(values)), -6, 6)
        rank = np.clip(self.quantiles.transform(values), -3, 3)
        flags = np.isnan(values)[:, self.missing]
        position = pd.Series(np.arange(len(values)), index=snapshot.table["h3"])
        sites, devices = snapshot.sites, snapshot.devices

        def floats(array) -> torch.Tensor:
            return torch.tensor(np.nan_to_num(np.asarray(array, dtype="float32")), device=DEVICE)

        def integers(array) -> torch.Tensor:
            return torch.tensor(np.asarray(array, dtype="int64"), device=DEVICE)

        return {
            "hexagons": floats(np.concatenate([size, rank, flags], axis=1)),
            "site_hexagon": integers(position.loc[sites["h3"]]),
            "site_kind": integers(sites["kind"].map(self.kinds).fillna(0)),
            "site_chain": integers(sites["chain"].map(self.chains).fillna(0)),
            "sites": floats(self.site_scaler.transform(sites[site_module.SITE_COLUMNS])),
            "device_hexagon": integers(position.loc[devices["h3"]]),
            "devices": floats(self.device_scaler.transform(devices[site_module.DEVICE_COLUMNS])),
        }


def pool(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """Sum per hexagon, divided by the square root of the count to keep the scale stable."""
    total = values.new_zeros(size, values.shape[1]).index_add_(0, index, values)
    return total / torch.bincount(index, minlength=size).clamp(min=1).sqrt()[:, None]


def any_logit(background: torch.Tensor, site: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Log-odds that at least one of the background and the hexagon's sites is positive."""
    log_none = F.logsigmoid(-background).index_add(0, index, F.logsigmoid(-site))
    log_none = log_none.clamp(max=-1e-6)
    return torch.log(-torch.expm1(log_none)) - log_none


class Dropout(nn.Module):
    """Same as nn.Dropout, whose random numbers took two thirds of the training time on a CPU."""

    def __init__(self, probability: float):
        super().__init__()
        self.keep = 1 - probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (torch.rand_like(x) < self.keep) / self.keep if self.training else x


class Block(nn.Module):
    """Residual feed-forward block."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            Dropout(dropout),
            nn.Linear(2 * width, width),
            Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class SiteNet(nn.Module):
    """See the module description. `use_sites` and `score_sites` exist for the ablation."""

    def __init__(
        self,
        inputs: int,
        chains: int,
        kinds: int,
        width: int = 64,
        dropout: float = 0.4,
        use_sites: bool = True,
        score_sites: bool = True,
    ):
        super().__init__()
        self.use_sites, self.score_sites = use_sites, use_sites and score_sites
        self.hexagon = nn.Sequential(Dropout(0.1), nn.Linear(inputs, width))
        self.blocks = nn.Sequential(Block(width, dropout), Block(width, dropout))
        # Outputs: background log-odds, one per quarter, and the log of the expected count.
        self.head = nn.Sequential(
            nn.LayerNorm(width), Dropout(dropout), nn.Linear(width, 2 + QUARTERS)
        )
        nn.init.constant_(self.head[-1].bias, -3.0)  # most hexagons are negative
        if use_sites:
            self.kind = nn.Embedding(kinds, 8)
            self.chain = nn.Embedding(chains, 12)
            self.site = nn.Sequential(
                nn.Linear(len(site_module.SITE_COLUMNS) + 20, 64), nn.GELU(), nn.Linear(64, 64)
            )
            self.site_to_hexagon = nn.Linear(64, width)
            self.device = nn.Sequential(
                nn.Linear(len(site_module.DEVICE_COLUMNS), 48), nn.GELU(), nn.Linear(48, width)
            )
        if self.score_sites:
            self.site_head = nn.Sequential(
                nn.LayerNorm(64 + width),
                Dropout(dropout),
                nn.Linear(64 + width, 64),
                nn.GELU(),
                Dropout(dropout),
                nn.Linear(64, 1),
            )
            nn.init.constant_(self.site_head[-1].bias, -3.0)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.hexagon(batch["hexagons"])
        if self.use_sites:
            where = batch["site_hexagon"]
            parts = [batch["sites"], self.kind(batch["site_kind"]), self.chain(batch["site_chain"])]
            site = self.site(torch.cat(parts, dim=1))
            x = x + pool(self.site_to_hexagon(site), where, len(x))
            x = x + pool(self.device(batch["devices"]), batch["device_hexagon"], len(x))
        x = self.blocks(x)
        out = self.head(x)
        main = out[:, 0]
        if self.score_sites:
            score = self.site_head(torch.cat([site, x[where]], dim=1))[:, 0]
            main = any_logit(main, score, where)
        return main, out[:, 1:]


def loss_function(main, extra, target, quarters) -> torch.Tensor:
    """Main loss plus helper tasks (which quarter, how many) that make overfitting harder."""
    count = quarters.sum(dim=1).clamp(max=MAX_COUNT)
    when = F.binary_cross_entropy_with_logits(extra[:, :QUARTERS], (quarters > 0).float())
    how_many = F.poisson_nll_loss(extra[:, QUARTERS].clamp(max=6), count)
    return F.binary_cross_entropy_with_logits(main, target) + 0.3 * when + 0.03 * how_many


class SiteNetEnsemble:
    """Several networks that differ only in their random seed, averaged in log-odds."""

    def __init__(
        self,
        members: int = 5,
        steps: int = 250,
        learning_rate: float = 3e-3,
        features: Sequence[str] = NETWORK_FEATURES,
        **network,
    ):
        self.members, self.steps, self.learning_rate = members, steps, learning_rate
        self.features, self.network = features, network
        self.encoder: Encoder | None = None
        self.networks: list[nn.Module] = []

    def _build(self) -> SiteNet:
        chains, kinds = len(self.encoder.chains) + 1, len(self.encoder.kinds) + 1
        return SiteNet(self.encoder.width, chains, kinds, **self.network).to(DEVICE)

    def fit(self, train: Sequence[Snapshot]) -> SiteNetEnsemble:
        """Train every member. One step uses a random quarter of the hexagons at one cutoff."""
        self.encoder = Encoder(train, self.features)
        rng = np.random.default_rng(SEED)
        parts = [
            snapshot.subset(assigned == part)
            for snapshot in train
            for assigned in [rng.integers(BATCHES, size=len(snapshot.table))]
            for part in range(BATCHES)
        ]
        data = [
            (
                self.encoder.encode(s),
                torch.tensor(s.table[TARGET].to_numpy("float32"), device=DEVICE),
                torch.tensor(s.outcomes.to_numpy("float32"), device=DEVICE),
            )
            for s in parts
        ]
        self.networks = [self._fit_one(data, SEED + i) for i in range(self.members)]
        return self

    def _fit_one(self, data: list, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        network = self._build()
        optimiser = torch.optim.AdamW(network.parameters(), self.learning_rate, weight_decay=0.05)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, self.learning_rate, total_steps=self.steps, pct_start=0.15
        )
        average = torch.optim.swa_utils.AveragedModel(
            network, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.98)
        )
        queue: list[int] = []
        network.train()
        for _ in range(self.steps):
            queue = queue or list(rng.permutation(len(data)))
            batch, target, quarters = data[queue.pop()]
            loss = loss_function(*network(batch), target, quarters)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            average.update_parameters(network)
        return average.module.eval()

    @torch.no_grad()
    def predict_proba(self, snapshot: Snapshot) -> np.ndarray:
        """Probability of a new device for each hexagon of the snapshot."""
        batch = self.encoder.encode(snapshot)
        logits = torch.stack([network(batch)[0] for network in self.networks]).mean(dim=0)
        return torch.sigmoid(logits.double()).cpu().numpy()

    def save(self, path: Path) -> None:
        """Write the weights and the fitted encoder."""
        states = [{k: v.cpu() for k, v in n.state_dict().items()} for n in self.networks]
        torch.save({"states": states, "encoder": self.encoder, "network": self.network}, path)

    @classmethod
    def load(cls, path: Path) -> SiteNetEnsemble:
        """Read a file written by `save`. Only open files you trust: it contains pickled objects."""
        content = torch.load(path, map_location=DEVICE, weights_only=False)
        ensemble = cls(members=len(content["states"]), **content["network"])
        ensemble.encoder = content["encoder"]
        for state in content["states"]:
            network = ensemble._build()
            network.load_state_dict(state)
            ensemble.networks.append(network.eval())
        return ensemble
