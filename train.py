"""Train and evaluate adapted block-size policies on the same finite-horizon workload fragments."""

import os

for x in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
]:
    os.environ[x] = "1"
import copy
from pathlib import Path
import numpy as np
import json
import sys
import time

import torch as t
import torch.nn as nn
import torch.nn.functional as f
from simulator import F, SEEDS, Replay, H

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
G = 0.99
E = 40
M = 24
B = 128
T = t.from_numpy


def mlp(k, m):
    return nn.Sequential(
        nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, m)
    )


VALUE_METHODS = ("AC", "DDQN")
POLICY_METHODS = ("PPO", "RPPO")
LEARNED = VALUE_METHODS + POLICY_METHODS
RULES = ("Score", "Global", "Down")
FIXED = tuple(f"F{i}" for i in range(10, 201, 10))


def windows(method):
    """These baselines consume the same eight-dimensional observation."""
    if method not in LEARNED + RULES + FIXED:
        raise ValueError(f"Unknown baseline: {method!r}")
    return ()


class Value(nn.Module):
    """Q-network for DDQN, or critic and actor for discrete Actor–Critic."""

    def __init__(self, m):
        super().__init__()
        if m not in VALUE_METHODS:
            raise ValueError(f"Expected one of {VALUE_METHODS}, got {m!r}")
        self.val = mlp(8, 3)
        self.policy = mlp(8, 3) if m == "AC" else None

    def forward(self, x):
        return self.val(x), None


class Policy(nn.Module):
    """Categorical PPO with either a feedforward or GRU core."""

    def __init__(self, m):
        super().__init__()
        if m not in POLICY_METHODS:
            raise ValueError(f"Expected one of {POLICY_METHODS}, got {m!r}")
        self.enc = nn.Sequential(nn.Linear(8, 64), nn.Tanh())
        self.core = (
            nn.GRU(64, 64, batch_first=True)
            if m == "RPPO"
            else nn.Sequential(nn.Linear(64, 64), nn.Tanh())
        )
        self.policy = nn.Linear(64, 3)
        self.v = nn.Linear(64, 1)

    def forward(self, x, h=None):
        z = self.enc(x)
        if isinstance(self.core, nn.GRU):
            z, h = self.core(z, h)
        else:
            z = self.core(z)
        return self.policy(z), self.v(z).squeeze(-1), h


def update(opt, loss, net):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()


class Memory:
    """Uniform replay for DDQN, 50/50 uniform and prioritized replay for AC."""

    def __init__(self, d, method):
        self.rows = np.empty((10000, 2 * d + 3), F)
        self.priority = np.ones(10000, F)
        self.idx = 0
        self.size = 0
        self.d = d
        self.method = method

    def push(self, x, a, r, y, term):
        j = (np.arange(len(a)) + self.idx) % len(self.rows)
        self.rows[j] = np.c_[x, a, r, term, y]
        self.priority[j] = self.priority.max()
        self.size = min(len(self.rows), self.size + len(a))
        self.idx = (self.idx + len(a)) % len(self.rows)

    def sample(self, rng, frac):
        if self.method == "DDQN":
            p = np.full(self.size, 1 / self.size)
        else:
            p = self.priority[: self.size] ** 0.6
            p = p / p.sum()
            p = 0.5 * p + 0.5 / self.size
        j = np.searchsorted(np.cumsum(p, dtype=np.float64), rng.random(B)).clip(
            0, self.size - 1
        )
        w = (self.size * p[j]) ** (-0.4 - 0.6 * frac)
        w = w / w.max()
        v = T(self.rows[j])
        d = self.d
        return (
            j,
            T(w.astype(F)),
            v[:, :d],
            v[:, d].long(),
            v[:, d + 1],
            v[:, d + 2],
            v[:, d + 3 :],
        )


def run_value(env, net, target, opt, mem, s, method, epoch, rng):
    rews = []
    for step in range(H):
        frac = ((epoch - 1) * H + step) / (E * H)
        with t.no_grad():
            if method == "AC":
                a = t.multinomial(net.policy(T(s)).softmax(1), 1).squeeze(1).numpy()
            else:
                q, _ = net(T(s))
                a = q.argmax(1).numpy()
                a = np.where(
                    rng.random(M) < max(0.05, 1 - 1.5 * frac), rng.integers(0, 3, M), a
                )
        y, r = env.step(a, 0.5)
        mem.push(s, a, r, y, np.full(M, step == H - 1))
        rews.append(r)
        s = y
        if mem.size < 512:
            continue
        j, w, x, ac, rr, done, nx = mem.sample(rng, frac)
        with t.no_grad():
            future = target(nx)[0]
            if method == "AC":
                nv = (target.policy(nx).softmax(1) * future).sum(1)
            else:
                nv = future.gather(1, net(nx)[0].argmax(1, keepdim=True)).squeeze(1)
            bell = rr + G * (1 - done) * nv
        q = net(x)[0]
        pred = q.gather(1, ac[:, None]).squeeze(1)
        if method == "AC":
            mem.priority[j] = (pred.detach() - bell).abs().numpy() + 1e-4
        loss = (w * f.smooth_l1_loss(pred, bell, reduction="none")).mean()
        if method == "AC":
            lp = net.policy(x).log_softmax(1)
            loss = loss - (lp.exp() * (q.detach() - 0.01 * lp)).sum(1).mean()
        update(opt, loss, net)
        if ((epoch - 1) * H + step + 1) % 100 == 0:
            target.load_state_dict(net.state_dict())
    return np.mean(np.array(rews).sum(0))


def run_ppo(env, net, opt, s, rng):
    h = None
    rows = []
    with t.no_grad():
        for j in range(H):
            x = T(s)[:, None, :]
            logits, v, h = net(x, h)
            lp = logits[:, 0].log_softmax(1)
            a = t.multinomial(lp.exp(), 1)
            s, r = env.step(a[:, 0].numpy())
            rows.append((x[:, 0], a[:, 0], v[:, 0], lp.gather(1, a)[:, 0], T(r)))
        x, a, v, lp, r = [t.stack(k, 1) for k in zip(*rows)]
        adv = t.zeros_like(r)
        carry = 0
        vn = 0
        for j in range(H - 1, -1, -1):
            carry = r[:, j] + G * vn - v[:, j] + G * 0.95 * carry
            adv[:, j] = carry
            vn = v[:, j]
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(4):
        for k in t.randperm(M).split(6):
            out, val, _ = net(x[k])
            log = out.log_softmax(2)
            ratio = (log.gather(2, a[k, :, None])[:, :, 0] - lp[k]).exp()
            pg = -t.minimum(adv[k] * ratio, adv[k] * ratio.clamp(0.8, 1.2)).mean()
            ent = -(log.exp() * log).sum(2).mean()
            update(opt, pg + 0.5 * f.mse_loss(val, ret[k]) - 0.01 * ent, net)
    return float(r.sum(1).mean())


@t.no_grad()
def rollout(env, m, net, cases, horizon):
    """Act causally and return load, selected block size, latency and TPS."""
    history = windows(m)
    fix = int(m[1:]) if m in FIXED else None
    s = env.reset(cases, history, fix)
    h = None
    frames = []
    for _ in range(horizon):
        if fix:
            a = np.ones(len(s), int)
        elif m == "Score":
            a = env.score()
        elif m == "Down":
            a = np.zeros(len(s), int)
        elif m == "Global":
            pp = (env.perf[env.n, env.fcidx[env.t]] * env.wei[:, None, :, :]).sum(2)
            sc = (pp - pp.min(1, keepdims=True)) / np.maximum(
                np.ptp(pp, axis=1)[:, None, :], 1e-7
            )
            aim = (sc[:, :, 1] - sc[:, :, 0]).argmax(1)
            a = np.sign(aim - env.b) + 1
        elif m == "AC":
            a = net.policy(T(s)).argmax(1).numpy()
        elif m in POLICY_METHODS:
            out, _, h = net(T(s)[:, None, :], h)
            a = out[:, 0].argmax(1).numpy()
        else:
            a = net(T(s))[0].argmax(1).numpy()
        s, _ = env.step(a)
        frames.append(
            np.column_stack([env.rate[env.t], (env.b + 1) * 10, env.obs]).astype(F)
        )
    return np.stack(frames, 1)


def evaluate(env, m, net, split):
    return rollout(env, m, net, env.cases(split), H)


def fit_policy(env, m, seed, starts, validate):
    """Train from one seed and restore the highest scoring validation checkpoint."""
    if m not in LEARNED:
        raise ValueError(f"Expected one of {LEARNED}, got {m!r}")
    t.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start_rng = np.random.default_rng(seed + 987)
    log = []
    best = -np.inf
    chosen = 0
    pol = m in POLICY_METHODS
    net = Policy(m) if pol else Value(m)
    if not pol:
        target = copy.deepcopy(net)
        mem = Memory(8, m)
    opt = t.optim.Adam(net.parameters(), lr=0.001 if not pol else 0.0008)
    for epoch in range(1, E + 1):
        s = env.reset(starts(start_rng), windows(m))
        ret = (
            run_ppo(env, net, opt, s, rng)
            if pol
            else run_value(env, net, target, opt, mem, s, m, epoch, rng)
        )
        rec = dict(epoch=epoch, reward=float(ret))
        if epoch % 4 == 0:
            rec.update(validate(net))
            obj = rec["score"]
            if obj > best:
                best = obj
                chosen = epoch
                state = copy.deepcopy(net.state_dict())
        log.append(rec)
    net.load_state_dict(state)
    return net, chosen, best, log


def train(m, seed):
    tic = time.time()
    env = Replay()
    log = []
    net = None
    chosen = 0
    if m in LEARNED:

        def validate(model):
            v = evaluate(env, m, model, "valid")
            lat = float(np.mean(v[:, :, 2]))
            thr = float(np.mean(v[:, :, 3]))
            return dict(lat=lat, tps=thr, score=0.5 * (thr / 200 - lat))

        starts = lambda rng: env.cases("train", rng, M)
        net, chosen, _, log = fit_policy(env, m, seed, starts, validate)
        t.save(net.state_dict(), "models/%s_%d.pt" % (m, seed))
    outputs = {
        name: evaluate(env, m, net, name)
        for name in ["test", "unseen", "burst", "pulse"]
    }
    np.savez_compressed("traces/%s_%d.npz" % (m, seed), **outputs)
    Path("logs/%s_%d.json" % (m, seed)).write_text(
        json.dumps(dict(chosen=chosen, history=log), indent=1)
    )
    print(
        m,
        seed,
        chosen,
        outputs["test"][:, :, 2:].mean((0, 1)),
        round(time.time() - tic, 2),
        flush=True,
    )


if __name__ == "__main__":
    for folder in ("models", "logs", "traces"):
        Path(folder).mkdir(exist_ok=True)
    methods = sys.argv[1].split(",") if len(sys.argv) > 1 else LEARNED
    for m in methods:
        windows(m)
        seeds = list(map(int, sys.argv[2:])) or (SEEDS if m in LEARNED else [0])
        for seed in seeds:
            train(m, seed)
