r"""Bound the fuel for a given accuracy with all six coordinates, from both sides.

After each hourly fix the estimate ``x`` may be corrected, ``y = x + (0, u)``, and moves
to ``A y + e``. The least of ``E|u| + a E|r|^2`` per hour, with ``r`` the position part
of ``y``, gives a floor of the fuel for each accuracy: ``rho - a eps^2``.

Floor. Let ``p`` be a process that knows the past, with a velocity part of size at most
one, and ``p_k = A' b_k + (q_k, 0)`` with ``b_k`` the conditional mean of ``p_{k+1}``.
Then every rule has ``E|u| + a E|r|^2 >= E p_{k+1} e_k - E|q_k|^2 / (4 a)`` in the mean
over time [EQ-AERO-SKFIX-001]. Here ``p`` is a Markov process whose coefficients are
trained. The conditions hold for every path by construction, whatever the training
returns: ``q`` brings the velocity part of ``b`` back to the ball, and an innovation is
shortened by a factor that is the same for ``e`` and ``-e``. Only the mean is estimated
by simulation.

Ceiling. A rule that corrects by the amount by which a linear function of ``x`` leaves
the unit ball, trained in the same way, and flown with new random numbers.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_frontier.py \
        --orbit "Earth-Moon L2 halo" --side floor --output FILE

"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import station_keeping_bounds as study
import torch
from numba import njit
from station_keeping_hours import hourly
from station_keeping_periodic_impulses import allowed

# Prices of the squared error in m/s per year and km^2.
PRICES = (0.0005, 0.002, 0.008, 0.03, 0.1, 0.3, 1.0, 3.0)
# One unit of velocity is 0.01 m/s, one of length 1 km, one of time an hour.
UNIT = 0.01


def scaled(name: str, every: int = 1) -> dict:
    """Return the steps and the roots of the innovations in the units above.

    ``every`` is the number of fixes from one chance of a correction to the next.
    """
    o = hourly(name)
    length, speed, _ = o["scale"]
    d = np.diag([length] * 3 + [speed / UNIT] * 3)
    back = np.linalg.inv(d)
    steps = d @ o["steps"] @ back
    jumps = d @ o["jumps"] @ d
    w, v = np.linalg.eigh(0.5 * (jumps + jumps.transpose(0, 2, 1)))
    roots = (v * np.sqrt(np.maximum(w, 0.0))[:, None, :]) @ v.transpose(0, 2, 1)
    error = np.trace(o["after"][:, :3, :3], axis1=1, axis2=2) * length**2
    year = study.YEAR * 24.0 / o["hours"]
    act = np.ones(len(steps), bool) if every == 1 else allowed(o, every)
    return {
        "o": o,
        "act": act,
        "steps": steps,
        "jumps": jumps,
        "roots": roots,
        "error": error,
        "year": year,
    }


@njit(cache=True)
def quadratic(
    a: np.ndarray, jumps: np.ndarray, act: np.ndarray, price: float, soft: float
) -> tuple:
    """Return the quadratic rule with cost ``|u|^2 / (2 soft)`` and its steady state.

    The parts are the value function before and after a correction, the gain, the
    covariance before a correction and the mean size of the price of velocity.
    """
    n = len(a)
    put = np.zeros((6, 6))
    for i in range(3):
        put[i, i] = price
    cost, before, after = np.eye(6), np.zeros((n, 6, 6)), np.zeros((n, 6, 6))
    gain = np.zeros((n, 3, 6))
    for _ in range(25):
        for k in range(n - 1, -1, -1):
            cost = a[k].T.copy() @ cost @ a[k] + put
            after[k] = cost
            if act[k]:
                gain[k] = np.linalg.solve(
                    cost[3:, 3:].copy() + np.eye(3) / (2 * soft), cost[3:].copy()
                )
                cost = cost - cost[:, 3:].copy() @ gain[k]
            cost = 0.5 * (cost + cost.T)
            before[k] = cost
    var, seen = np.zeros((6, 6)), np.zeros((n, 6, 6))
    for _ in range(15):
        size = 0.0
        for k in range(n):
            seen[k] = var
            size += np.trace(gain[k] @ var @ gain[k].T.copy()) / act.sum()
            y = np.eye(6)
            y[3:] -= gain[k]
            t = a[k] @ y
            var = t @ var @ t.T.copy() + jumps[k]
    return before, after, gain, seen, np.sqrt(size) / soft


def tuned(m: dict, price: float, load: float) -> dict:
    """Return the quadratic rule whose price of velocity has the given mean square."""
    low, high = 1e-4, 1e2
    for _ in range(11):
        soft = np.sqrt(low * high)
        out = quadratic(m["steps"], m["jumps"], m["act"], price, soft)
        low, high = (soft, high) if out[4] > load else (low, soft)
    return dict(zip(("before", "after", "gain", "seen"), out[:4], strict=True))


class Side(torch.nn.Module):
    """Tables for each hour and price, and a small network for the rest."""

    def __init__(
        self, count: int, n: int, shapes: dict, inputs: int, outputs: int
    ) -> None:
        """Start all corrections of the quadratic rule at zero."""
        super().__init__()
        self.tables = torch.nn.ParameterDict(
            {
                k: torch.nn.Parameter(torch.zeros(count, n, *v))
                for k, v in shapes.items()
            }
        )
        self.first = torch.nn.Parameter(torch.randn(count, inputs, 32) * 0.3)
        self.shift = torch.nn.Parameter(torch.randn(count, 1, 32) * 0.3)
        self.last = torch.nn.Parameter(torch.zeros(count, 32, outputs))

    def net(self, x: torch.Tensor) -> torch.Tensor:
        """Return the outputs of the network."""
        return torch.tanh(x @ self.first + self.shift) @ self.last


def clocks(n: int, k: int, x: torch.Tensor) -> torch.Tensor:
    """Return three waves of the time of the orbit for each ship."""
    t = 2.0 * np.pi * k / n
    w = [f(i * t) for i in (1, 2, 3) for f in (np.sin, np.cos)]
    return torch.tensor(w, dtype=x.dtype, device=x.device).expand(*x.shape[:2], 6)


class Floor:
    """The process ``p``."""

    def __init__(self, m: dict, prices: list[float], device: str) -> None:
        """Take the coefficients of the quadratic problem as the start."""
        self.n, self.device = len(m["steps"]), device
        start = [tuned(m, p, 0.55) for p in prices]
        put = lambda v: torch.tensor(np.array(v), dtype=torch.float32, device=device)  # noqa: E731
        self.back = put(np.linalg.inv(m["steps"]).transpose(0, 2, 1))
        self.fix = put(
            np.linalg.inv(-np.linalg.inv(m["steps"]).transpose(0, 2, 1)[:, 3:, :3])
        )
        self.roots = put(m["roots"])
        self.price = put(prices)[:, None]
        s = np.array([2.0 * v["before"] for v in start])
        spread = np.sqrt(
            np.einsum("lkij,lkjm,lkim->lki", s, [v["seen"] for v in start], s)
        )
        self.spread = put(spread)
        self.size = put(np.roll(s, -1, axis=1))
        # What a price of the state costs later: the conjugate of the value function.
        self.last = put([np.linalg.inv(v["before"][0]) / 4.0 for v in start])
        self.middle = put(
            [np.linalg.inv(v["before"][self.n // 2]) / 4.0 for v in start]
        )
        q = [
            2.0 * p * np.linalg.inv(2.0 * v["before"])[:, :3]
            for p, v in zip(prices, start, strict=True)
        ]
        self.pull = put(q)
        self.strong = put(
            [
                np.sqrt(
                    np.einsum(
                        "kij,kjm,kim->k",
                        2.0 * p * np.eye(6)[None, :3],
                        v["seen"],
                        2.0 * p * np.eye(6)[None, :3],
                    )
                    / 3
                )
                for p, v in zip(prices, start, strict=True)
            ]
        )
        self.side = Side(len(prices), self.n, {"m": (6, 6), "q": (3, 6)}, 12, 5).to(
            device
        )

    def start(self, ships: int) -> torch.Tensor:
        """Return the first state."""
        return torch.zeros(len(self.price), ships, 6, device=self.device)

    def step(self, k: int, a: torch.Tensor, noise: torch.Tensor) -> tuple:
        """Return the next state and the reward of one interval."""
        t, j = self.side.tables, (k + 1) % self.n
        z = a / self.spread[:, k, None]
        extra = self.side.net(torch.cat([z, clocks(self.n, k, a)], -1))
        q = a @ self.pull[:, k].transpose(1, 2)
        q = q + self.strong[:, k, None, None] * (
            z @ t["q"][:, k].transpose(1, 2) + extra[..., :3]
        )
        b = (a - torch.nn.functional.pad(q, (0, 3))) @ self.back[k].T
        size = b[..., 3:].norm(dim=-1, keepdim=True)
        move = b[..., 3:] * (torch.clamp(0.995 / (size + 1e-9), max=1.0) - 1.0)
        dq = move @ self.fix[k].T
        q = q + dq
        b = b - torch.nn.functional.pad(dq, (0, 3)) @ self.back[k].T
        e = noise @ self.roots[k]
        d = e @ self.size[:, k].transpose(1, 2)
        d = d + self.spread[:, j, None] * (
            (d / self.spread[:, j, None]) @ t["m"][:, k].transpose(1, 2)
        )
        d = d * torch.exp(extra[..., 3:4])
        v, w = b[..., 3:], d[..., 3:]
        # Near the sphere the part across it has to vanish. It is taken away along the
        # direction in which a correction changes the price of the state, S B v.
        size = v.norm(dim=-1, keepdim=True)
        ray = v / (size + 1e-6)
        way = ray @ self.size[:, k, 3:]
        way = way / ((way[..., 3:] * ray).sum(-1, keepdim=True) + 1e-6)
        keep = torch.clamp(2.0 * torch.exp(extra[..., 4:5]) * (1.0 - size), 0.0, 1.0)
        d = d - (1.0 - keep) * (w * ray).sum(-1, keepdim=True) * way
        w = d[..., 3:]
        cross, square = (
            (v * w).sum(-1, keepdim=True).abs(),
            (w * w).sum(-1, keepdim=True) + 1e-12,
        )
        room = torch.clamp(0.999 - (v * v).sum(-1, keepdim=True), min=0.0)
        # The same factor for e and -e, so the mean of the change is zero.
        c = torch.clamp(
            room / (cross + torch.sqrt(cross**2 + square * room + 1e-14)), max=1.0
        )
        reward = (c * d * e).sum(-1) - (q * q).sum(-1) / (4.0 * self.price)
        return b + c * d, reward, None

    def broken(self, a: torch.Tensor) -> float:
        """Return the largest size of the velocity part, which must stay below one."""
        return float(a[..., 3:].norm(dim=-1).max())


class Rule:
    """A rule with a threshold."""

    def __init__(self, m: dict, prices: list[float], device: str) -> None:
        """Take the value function of the quadratic problem as the start."""
        self.n, self.device = len(m["steps"]), device
        start = [tuned(m, p, 0.55) for p in prices]
        put = lambda v: torch.tensor(np.array(v), dtype=torch.float32, device=device)  # noqa: E731
        self.steps, self.roots = put(m["steps"]), put(m["roots"])
        self.act = m["act"]
        self.price = put(prices)[:, None]
        grad = np.array([2.0 * v["after"][:, 3:] for v in start])
        self.grad = put(grad)
        self.back = put(np.linalg.inv(grad[..., 3:]))
        self.spread = put(
            np.sqrt(np.einsum("lkii->lki", [v["seen"] for v in start])) + 1e-6
        )
        self.last = put([v["before"][0] for v in start])
        self.middle = put([v["before"][self.n // 2] for v in start])
        self.side = Side(len(prices), self.n, {"g": (3, 6), "h": (3, 3)}, 12, 4).to(
            device
        )

    def start(self, ships: int) -> torch.Tensor:
        """Return the first state."""
        return torch.zeros(len(self.price), ships, 6, device=self.device)

    def correction(self, k: int, x: torch.Tensor) -> torch.Tensor:
        """Return the correction at fix ``k``."""
        if not self.act[k]:
            return torch.zeros_like(x[..., 3:])
        t = self.side.tables
        z = x / self.spread[:, k, None]
        extra = self.side.net(
            torch.cat([torch.tanh(z / 3.0), clocks(self.n, k, x)], -1)
        )
        g = x @ self.grad[:, k].transpose(1, 2) + z @ t["g"][:, k].transpose(1, 2)
        g = g * torch.exp(extra[..., 3:4]) + 0.3 * extra[..., :3]
        size = torch.sqrt((g * g).sum(-1, keepdim=True) + 1e-12)
        over = g * torch.relu(1.0 - 1.0 / size)
        over = over + over @ t["h"][:, k].transpose(1, 2)
        return -over @ self.back[:, k].transpose(1, 2)

    def step(self, k: int, x: torch.Tensor, noise: torch.Tensor) -> tuple:
        """Return the next state, the cost of one interval and its two parts."""
        u = self.correction(k, x)
        fuel = torch.sqrt((u * u).sum(-1) + 1e-16)
        far = (x[..., :3] ** 2).sum(-1)
        y = x + torch.nn.functional.pad(u, (3, 0))
        return (
            y @ self.steps[k].T + noise @ self.roots[k],
            fuel + self.price * far,
            torch.stack([fuel, far]),
        )


def train(side: Floor | Rule, turns: int, ships: int, seconds: float) -> None:
    """Improve the coefficients on half a revolution at a time; states go on.

    The prices share a batch but not their fate: gradients are clipped for each, and at
    the end each gets the coefficients that did best over its last revolutions.
    """
    sign = -1.0 if isinstance(side, Floor) else 1.0
    pace, parts = 0.002, list(side.side.parameters())
    opt = torch.optim.Adam(parts, lr=pace)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, turns, eta_min=pace / 20)
    x, clock = side.start(ships), time.perf_counter()
    levels = len(side.price)
    with torch.no_grad():
        for _ in range(3):
            for k in range(side.n):
                noise = torch.randn(1, ships, 6, device=side.device)
                x = side.step(k, x, noise)[0]
    first = x.clone()
    half = side.n // 2
    mean, scale, smooth = None, None, 0.0
    best = torch.full((levels,), float("inf"), device=side.device)
    kept = [v.detach().clone() for v in parts]
    for turn in range(turns):
        hours = range(half) if turn % 2 == 0 else range(half, side.n)
        x = x.detach()
        if turn % 2 == 0:
            mean = 0.0
        total = 0.0
        for k in hours:
            noise = torch.randn(1, ships, 6, device=side.device)
            x, value, _ = side.step(k, x, noise)
            total = total + value.mean(-1)
        last = side.last if turn % 2 else side.middle
        end = torch.einsum("lsi,lij,lsj->l", x, last, x) / ships
        now = total.detach()
        if scale is None:
            scale = now.abs()
        opt.zero_grad()
        ((sign * total + end) / scale).sum().backward()
        with torch.no_grad():
            for v in parts:
                size = v.grad.flatten(1).norm(dim=1)
                v.grad *= (
                    (1.0 / (size + 1e-9))
                    .clamp(max=1.0)
                    .nan_to_num(0.0)
                    .reshape(-1, *[1] * (v.dim() - 1))
                )
                v.grad.nan_to_num_(0.0)
        opt.step()
        plan.step()
        mean = mean + now / side.n
        if turn % 2:
            smooth = mean if turn == 1 else 0.9 * smooth + 0.1 * mean
            score = sign * smooth
            good = score < best
            if turn > 20:
                best = torch.where(good, score, best)
                for v, w in zip(kept, parts, strict=True):
                    w = w.detach()
                    v[good] = w[good]
            # A price whose process runs away starts again from its best coefficients.
            lost = ~(
                x.detach().flatten(1).abs().amax(1) < 1e4 * first.flatten(1).std(1)
            )
            if lost.any():
                x = x.detach().clone()
                x[lost] = first[lost]
                with torch.no_grad():
                    for v, w in zip(kept, parts, strict=True):
                        w[lost] = v[lost]
                smooth = torch.where(lost, best * sign if turn > 20 else mean, smooth)
        if turn % 20 == 1:
            spent = round(time.perf_counter() - clock)
            print(turn, spent, [round(v, 4) for v in smooth.tolist()], flush=True)
        if time.perf_counter() - clock > seconds:
            break
    with torch.no_grad():
        for v, w in zip(kept, parts, strict=True):
            w.copy_(v)


@torch.no_grad()
def measure(side: Floor | Rule, ships: int, revs: int, seed: int) -> dict:
    """Return means and standard errors over independent ships."""
    torch.manual_seed(seed)
    x = side.start(ships)
    total, parts, largest = 0.0, 0.0, 0.0
    first = max(4, revs // 4)
    for rev in range(revs):
        for k in range(side.n):
            x, value, both = side.step(
                k, x, torch.randn(1, ships, 6, device=side.device)
            )
            if isinstance(side, Floor):
                largest = max(largest, side.broken(x)) if k % 20 == 0 else largest
            if rev >= first:
                total = total + value.double()
                parts = parts + both.double() if both is not None else 0.0
    count = (revs - first) * side.n
    total = total / count
    out = {
        "mean": total.mean(-1).tolist(),
        "error": (total.std(-1) / ships**0.5).tolist(),
        "largest_velocity_price": largest,
    }
    if both is not None:
        parts = parts / count
        out["fuel"], out["square"] = parts.mean(-1).tolist()
        out["fuel_error"], out["square_error"] = (parts.std(-1) / ships**0.5).tolist()
    return out


def main() -> None:
    """Train one side for one orbit and measure it with new random numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--orbit", default="Earth-Moon L2 halo")
    parser.add_argument("--side", choices=("floor", "rule"), required=True)
    parser.add_argument("--every", type=int, default=1, help="fixes between chances")
    parser.add_argument("--prices", type=float, nargs="*", default=list(PRICES))
    parser.add_argument("--save", type=Path, help="keep the trained coefficients")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--turns", type=int, default=400)
    parser.add_argument("--ships", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=900.0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.side == "floor" and args.every != 1:
        parser.error("the floor is built for a chance at each fix")
    torch.manual_seed(1)
    m = scaled(args.orbit, args.every)
    unit = m["year"] * UNIT
    prices = [p / unit for p in args.prices]
    side = (Floor if args.side == "floor" else Rule)(m, prices, args.device)
    before = measure(side, 512, 12, 5)
    print("before", np.multiply(before["mean"], unit).round(4).tolist(), flush=True)
    train(side, args.turns, args.ships, args.seconds)
    if args.save:
        torch.save(side.side.state_dict(), args.save)
    after = measure(side, 4000, 24, 6)
    out = {
        "orbit": args.orbit,
        "side": args.side,
        "every": args.every,
        "prices": args.prices,
        "navigation_error_km2": float(m["error"].mean()),
    }
    for key, value in after.items():
        if key.startswith("square"):
            out[key + "_km2"] = value
        elif key == "largest_velocity_price":
            out[key] = value
        else:
            out[key + "_m_s_year"] = np.multiply(value, unit).tolist()
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
