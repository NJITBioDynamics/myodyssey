"""Fit the muscle-path surrogate (tendon lengths and moment arms of every muscle) to the simulator.

    python scripts/fit_geometry.py --motions data/bones_flat/train/motions.npz --out assets/geometry.pt

Postures: half are reference poses of the training motions plus Gaussian noise of 0, 0.05, 0.15 or 0.3 rad on the
independent joints, the other half are uniform within the joint limits. For each batch the simulator computes the
tendon lengths and the tendon Jacobian, with the dependent joints on their coupling polynomials. The moment arms are
kept on the (muscle, joint) pairs that are non-zero anywhere. Writes the surrogate and a JSON file with its errors.
"""

import argparse
import json
import time

import torch

from myodyssey.body import Kinematics, MuscleGeometry, Muscles, TendonReader
from myodyssey.body.model import scene_spec
from myodyssey.env.motions import MotionLibrary
from myodyssey.env.simulator import Simulator

NOISE_LEVELS = (0.0, 0.05, 0.15, 0.3)  # rad, added to the reference poses
PATTERN_BATCHES = 6  # batches searched for (muscle, joint) pairs with a moment arm
MOMENT_ARM_THRESHOLD = 1e-5  # m


class Postures:
    """Random postures and the simulator's tendon lengths and moment arms for them."""

    def __init__(self, motions_path: str, worlds: int, device: str):
        model = scene_spec().compile()
        self.sim = Simulator(model, worlds, device)
        self.kinematics, self.muscles = Kinematics(model, device), Muscles(model, device)
        self.reader = TendonReader(model, self.kinematics, self.muscles)
        cols = self.kinematics.independent_cols
        motions = MotionLibrary(motions_path, device, self.kinematics.joint_names)
        self.reference = torch.as_tensor(motions.joint_pos, device=device)[:, cols]
        self.low, self.high = self.kinematics.q_low[cols], self.kinematics.q_high[cols]
        self.levels = torch.tensor(NOISE_LEVELS, device=device)
        self.worlds, self.device = worlds, device

    def sample(self, uniform_fraction: float, sigma: float | None = None) -> torch.Tensor:
        """One batch: noisy reference poses (noise level drawn from NOISE_LEVELS unless `sigma` is given), a share
        `uniform_fraction` replaced by uniform postures within the joint limits."""
        n, dev = self.worlds, self.device
        q = self.reference[torch.randint(len(self.reference), (n,), device=dev)]
        s = self.levels[torch.randint(len(self.levels), (n,), device=dev)] if sigma is None \
            else torch.full((n,), sigma, device=dev)
        q = q + torch.randn_like(q) * s[:, None]
        uniform = torch.rand(n, device=dev) < uniform_fraction
        q[uniform] = self.low + torch.rand(int(uniform.sum()), q.shape[1], device=dev) * (self.high - self.low)
        return torch.minimum(torch.maximum(q, self.low), self.high)

    @torch.no_grad()
    def simulate(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tendon lengths and moment arms on the independent joints at postures q."""
        self.sim.data.qpos[:, self.kinematics.qpos_adr] = self.kinematics.expand(q)
        self.sim.data.qvel[:] = 0.0
        self.sim.forward()
        return self.reader.read(self.sim.data, q)


def find_pairs(postures: Postures) -> torch.Tensor:
    """(muscle, joint) pairs [P, 2] with a moment arm somewhere in a few batches of varied postures."""
    nonzero = torch.zeros(postures.muscles.n, postures.kinematics.n_independent, dtype=torch.bool,
                          device=postures.device)
    for _ in range(PATTERN_BATCHES):
        _, jacobian = postures.simulate(postures.sample(uniform_fraction=0.5))
        nonzero |= (jacobian.abs() > MOMENT_ARM_THRESHOLD).any(0)
    return nonzero.nonzero()


def fit(postures: Postures, pairs: torch.Tensor, n_postures: float, uniform_fraction: float, steps: int,
        batch: int) -> MuscleGeometry:
    """Simulate a pool of postures and fit the surrogate to it (Adam, cosine learning-rate decay)."""
    start = time.time()
    q, lengths, arms = [], [], []
    for _ in range(int(n_postures / postures.worlds)):
        x = postures.sample(uniform_fraction)
        length, jacobian = postures.simulate(x)
        q.append(x)
        lengths.append(length)
        arms.append(jacobian[:, pairs[:, 0], pairs[:, 1]])
    q, lengths, arms = torch.cat(q), torch.cat(lengths), torch.cat(arms)
    assert torch.isfinite(lengths).all() and torch.isfinite(arms).all()
    print(f"{len(q)} postures simulated in {time.time() - start:.0f} s")

    geometry = MuscleGeometry(postures.kinematics, postures.muscles.n, pairs).to(postures.device)
    geometry.set_scales(lengths, arms)
    length_target = (lengths - geometry.length_mean) / geometry.length_std
    arm_target = (arms - geometry.arm_mean) / geometry.arm_std
    optimizer = torch.optim.Adam(geometry.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    start = time.time()
    for step in range(steps):
        idx = torch.randint(len(q), (batch,), device=postures.device)
        length, arm = geometry.forward_normalized(q[idx])
        loss = (length - length_target[idx]).pow(2).mean() + (arm - arm_target[idx]).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 5000 == 0 or step == steps - 1:
            print(f"step {step} loss {loss.item():.2e} ({time.time() - start:.0f} s)")
    return geometry


@torch.no_grad()
def errors(postures: Postures, geometry: MuscleGeometry, q: torch.Tensor) -> dict[str, float]:
    """Length and moment-arm errors (mm) and the relative error of the joint torque of random activations."""
    length, jacobian = postures.simulate(q)
    arm = geometry.gather(jacobian)
    length_fit, arm_fit = geometry(q)
    act = 0.3 * torch.rand(len(q), postures.muscles.n, device=postures.device)
    zero = torch.zeros_like(length)
    torque = geometry.joint_torque(arm, postures.muscles.force(act, length, zero))
    torque_fit = geometry.joint_torque(arm_fit, postures.muscles.force(act, length_fit, zero))
    relative = (torque_fit - torque).norm(dim=1) / torque.norm(dim=1).clamp(min=1e-6)
    return {"length_rmse_mm": 1e3 * (length_fit - length).pow(2).mean().sqrt().item(),
            "moment_arm_rmse_mm": 1e3 * (arm_fit - arm).pow(2).mean().sqrt().item(),
            "torque_relative_error_median": relative.median().item(),
            "torque_relative_error_p95": torch.quantile(relative, 0.95).item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motions", required=True, help="motion file whose reference poses seed the postures")
    parser.add_argument("--out", required=True)
    parser.add_argument("--postures", type=float, default=1.5e6)
    parser.add_argument("--uniform-fraction", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--worlds", type=int, default=4096, help="postures per simulator call")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    postures = Postures(args.motions, args.worlds, args.device)
    pairs = find_pairs(postures)
    print(f"{len(pairs)} (muscle, joint) pairs with a moment arm")
    geometry = fit(postures, pairs, args.postures, args.uniform_fraction, args.steps, args.batch)
    report = {"pairs": len(pairs), "postures": int(args.postures / args.worlds) * args.worlds, "steps": args.steps,
              "uniform_fraction": args.uniform_fraction}
    for name, kwargs in (("reference", dict(sigma=0.0, uniform_fraction=0.0)),
                         ("reference+0.05", dict(sigma=0.05, uniform_fraction=0.0)),
                         ("reference+0.15", dict(sigma=0.15, uniform_fraction=0.0)),
                         ("uniform", dict(uniform_fraction=1.0))):
        report[name] = errors(postures, geometry, postures.sample(**kwargs))
        print(name, {k: round(v, 4) for k, v in report[name].items()})
    torch.save({"pairs": pairs.cpu(), "state_dict": geometry.state_dict()}, args.out)
    with open(args.out.removesuffix(".pt") + "_fit.json", "w") as f:
        json.dump(report, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
