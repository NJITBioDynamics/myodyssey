"""Networks: running input normalization, the policy and the critic."""

from __future__ import annotations

import math

import torch
from torch import nn


class RunningNorm(nn.Module):
    """Per-feature standardisation with statistics accumulated from data.

    Args:
        dim: number of features.
        floor: lower bound of the standard deviation.
    """

    def __init__(self, dim: int, floor: float = 1e-3):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.floor = floor

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Merge the statistics of a batch x [..., dim] (parallel Welford update), in place."""
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        mean, var = x.mean(0), x.var(0, unbiased=False)
        total = self.count + n
        delta = mean - self.mean
        self.mean += delta * n / total
        self.var.copy_((self.var * self.count + var * n + delta.pow(2) * self.count * n / total) / total)
        self.count.copy_(total)

    @property
    def std(self) -> torch.Tensor:
        return self.var.clamp(min=self.floor ** 2).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-10.0, 10.0)


def mlp(in_dim: int, hidden: int, out_dim: int, depth: int) -> nn.Sequential:
    """`depth` hidden layers of Linear, LayerNorm and SiLU, then a linear output layer."""
    layers, width = [], in_dim
    for _ in range(depth):
        layers += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        width = hidden
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class Policy(nn.Module):
    """Deterministic policy from the observation to one excitation command per muscle in (-1, 1).

    The output layer starts near zero with a bias that gives every muscle the excitation u0, which is also the
    previous action of a fresh episode. With `extra_inputs` > 0 the last that many observation entries (the terrain
    heightmap) enter the first layer through a separate bias-free linear map that starts at zero, so a network
    trained without them is extended without changing its output; they are not normalized.

    Args:
        obs_dim: observation size, extra inputs included.
        act_dim: number of muscles.
        hidden: widths of the hidden layers.
        u0: initial excitation in [0, 1].
        extra_inputs: number of trailing observation entries that bypass the normalizer.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (2048, 2048, 1024), u0: float = 0.2,
                 extra_inputs: int = 0):
        super().__init__()
        self.n_main = obs_dim - extra_inputs
        self.norm = RunningNorm(self.n_main)
        layers, width = [], self.n_main
        for h in hidden:
            layers += [nn.Linear(width, h), nn.LayerNorm(h), nn.ELU()]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, act_dim)
        nn.init.uniform_(self.head.weight, -1e-3, 1e-3)
        with torch.no_grad():
            self.head.bias.fill_(math.atanh(2 * u0 - 1))
        self.register_buffer("initial_action", torch.tanh(self.head.bias.detach().clone()), persistent=False)
        self.extra = zero_linear(extra_inputs, hidden[0]) if extra_inputs else None

    def update_norm(self, obs: torch.Tensor) -> None:
        self.norm.update(obs[..., :self.n_main])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(first_layer_with_extra(self.body, self.norm, self.extra, obs, self.n_main)))


class Critic(nn.Module):
    """State value from the observation with the clean reference: the policy's observation, or without its
    perturbation when the policy observes perturbed references (extra inputs as in Policy)."""

    def __init__(self, obs_dim: int, hidden: int = 1024, depth: int = 3, extra_inputs: int = 0):
        super().__init__()
        self.n_main = obs_dim - extra_inputs
        self.norm = RunningNorm(self.n_main)
        self.net = mlp(self.n_main, hidden, 1, depth)
        self.extra = zero_linear(extra_inputs, hidden) if extra_inputs else None

    def update_norm(self, obs: torch.Tensor) -> None:
        self.norm.update(obs[..., :self.n_main])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return first_layer_with_extra(self.net, self.norm, self.extra, obs, self.n_main).squeeze(-1)


def zero_linear(n_in: int, n_out: int) -> nn.Linear:
    layer = nn.Linear(n_in, n_out, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def first_layer_with_extra(net: nn.Sequential, norm: RunningNorm, extra: nn.Linear | None, x: torch.Tensor,
                       n_main: int) -> torch.Tensor:
    """net(norm(x)), with the trailing entries of x added to the first layer's output through `extra`."""
    if extra is None:
        return net(norm(x))
    h = net[0](norm(x[..., :n_main])) + extra(x[..., n_main:])
    for layer in net[1:]:
        h = layer(h)
    return h
