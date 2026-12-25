"""Six-horizon CFAD. All tensors use [batch, time] at the public interface."""

import torch
from torch import nn


def filters():
    # Five consecutive bins per resolution, aligned at the latest observation.
    rows = []
    for width in (1, 2, 4, 8):
        for offset in reversed(range(5)):
            last = 48 - offset * width
            row = torch.zeros(48)
            row[last - width : last] = 1.0 / width
            rows.append(row)
    return torch.stack(rows)


class CFAD(nn.Module):
    """Shared temporal convolution and feature distribution across four scales."""

    def __init__(
        self, space="linear", local=True, width=12, period=0, strength=0.0, direct=False
    ):
        super().__init__()
        self.space = space
        self.period = period
        self.direct = direct
        if period:
            self.recurrence = nn.Parameter(torch.full((6,), strength))
        if direct:
            self.skip = nn.Linear(48, 6, bias=False)
            nn.init.zeros_(self.skip.weight)
        self.local = local
        self.register_buffer("pool", filters())
        self.embed = nn.Linear(1, width)
        # Applying the two 3-tap convolutions to five bins yields one vector.
        self.conv1 = nn.Linear(3 * width, width)
        self.conv2 = nn.Linear(3 * width, width)
        self.gate = nn.Linear(2 * width, width)
        self.distribute = nn.Linear(2 * width, width)
        self.readout = nn.Linear(4 * (width + 5) + 2, 6)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def transform(self, x):
        if self.space == "linear":
            return x
        if self.space == "root":
            return (1 + x).sqrt() - 1
        if self.space == "log":
            return x.log1p()
        raise ValueError(self.space)

    def inverse(self, x):
        if self.space == "linear":
            return x
        if self.space == "root":
            return (1 + x.clamp_min(0)).square() - 1
        return x.expm1()

    def forward(self, history):
        if history.ndim != 2 or history.shape[1] != 48:
            raise ValueError("CFAD expects 48 past observations per sample")
        level = history[:, -4:].mean(1, keepdim=True)
        scale = history.std(1, keepdim=True, unbiased=False)
        if not self.local:
            scale = torch.ones_like(scale)
        z = (history - level) / scale.clamp_min(1e-5)
        bins = (z @ self.pool.T).reshape(-1, 4, 5)
        emb = self.embed(bins.unsqueeze(-1))
        # Explicit windows implement valid Conv1d without materializing padding.
        triples = emb.unfold(2, 3, 1).flatten(-2)
        mid = self.conv1(triples).relu()
        agg = self.conv2(mid.flatten(2)).relu()
        pair = torch.cat((agg, emb[:, :, -1]), dim=-1)
        routed = self.gate(pair).sigmoid() * self.distribute(pair)
        features = torch.cat((bins.flatten(1), routed.flatten(1), level, scale), dim=1)
        correction = scale * self.readout(features)
        if self.direct:
            correction = correction + self.skip(history - level)
        if self.period:
            # Match upcoming phases against one completed cycle, not future targets.
            stop = 48 - self.period
            past = history[:, stop : stop + 6]
            previous = history[:, stop - 4 : stop].mean(1, keepdim=True)
            correction = correction + self.recurrence * (past - previous)
        return level + correction
