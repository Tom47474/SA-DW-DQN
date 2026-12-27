"""Task adaptations for the single-action feedback comparison. CPU only."""

import copy
import hashlib
import json
import sys
import time
import urllib.request

import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F

from design import SEEDS, B, cache, out, sa, schedule, training

LEARN = ["RLChain", "ROBB", "MR.Q", "BTR", "MINTO-DQN", "PQN", "MeDQN"]
D = 59
G = 0.93


def mrq():
    # Pin *file content* too; do not vendor third-party code.
    path = B / "upstream"
    path.mkdir(exist_ok=True)
    for f, h in zip(
        ["models", "MRQ", "buffer", "utils"],
        [
            "c42ff5d2b9a3210477a49d412584008da5fa58d1ed2089e3abb4fc49980b0c5a",
            "15a7f171b7b81619933428f5ebe596f70f961c92912b5008a32d90c4ec316534",
            "dd526acf596272cc2c6864804991866ae4a5d3cff325727015eca58b00e61804",
            "880dd68e374abde98a56c674974006278fd089c126c679b36e2b7a80717ab655",
        ],
    ):
        p = path / (f + ".py")
        if not p.exists():
            buf = urllib.request.urlopen(
                "https://raw.githubusercontent.com/facebookresearch/MRQ/073adcd6b30f84694c241e00bd684db50242a215/MRQ/"
                + p.name,
                timeout=40,
            ).read()
            assert hashlib.sha256(buf).hexdigest() == h
            p.write_bytes(buf)
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    sys.path.insert(0, str(path))
    import MRQ

    return MRQ.Agent(
        (D,),
        3,
        1.0,
        False,
        True,
        t.device("cpu"),
        hp=dict(
            discount=G,
            buffer_size=50000,
            batch_size=128,
            buffer_size_before_training=512,
            target_update_freq=80,
            zs_dim=64,
            zsa_dim=64,
            za_dim=32,
            enc_hdim=64,
            value_hdim=64,
            policy_hdim=64,
        ),
    )


class Noisy(nn.Linear):
    def __init__(self, d, n):
        super().__init__(d, n)
        self.sigma = nn.Parameter(t.full((n, d), 0.04))

    def forward(self, x):
        return F.linear(
            x,
            self.weight
            + (self.sigma * t.randn_like(self.weight) if self.training else 0),
            self.bias,
        )


class Agent(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m == "MR.Q":
            self.a = mrq()
            self.a.replay_buffer.priority.zero_()  # torch.empty can contain NaNs even on masked rows.
            self.enc = self.a.encoder
            self.pol = self.a.policy
        elif m == "ROBB":
            self.r = nn.LSTM(D, 64, batch_first=True)
            self.h = nn.Linear(64, 4)
        elif m == "BTR":
            self.enc = nn.Sequential(
                nn.Linear(D, 64),
                nn.ReLU(),
                nn.utils.parametrizations.spectral_norm(nn.Linear(64, 64)),
                nn.ReLU(),
            )
            self.tau = nn.Linear(32, 64)
            self.head = nn.Sequential(Noisy(64, 64), nn.ReLU(), Noisy(64, 4))
        else:
            self.net = nn.Sequential(
                nn.Linear(D, 64),
                nn.LayerNorm(64) if m == "PQN" else nn.Identity(),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.LayerNorm(64) if m == "PQN" else nn.Identity(),
                nn.ReLU(),
                nn.Linear(64, 3),
            )

    def quant(self, x):
        u = (
            t.rand(len(x), 8, 1)
            if self.training
            else ((t.arange(8) + 0.5) / 8)[None, :, None]
        )
        z = self.tau(t.cos(u * np.pi * t.arange(1, 33))).relu()
        h = self.head(self.enc(x)[:, None] * z)
        return h[:, :, 3:] + h[:, :, :3] - h[:, :, :3].mean(-1, keepdim=True), u

    def forward(self, x):
        if self.m == "MR.Q":
            return self.pol.policy(self.enc.zs(x))
        if self.m == "BTR":
            return self.quant(x)[0].mean(1)
        if self.m == "ROBB":
            return self.h(self.r(x)[0])
        return self.net(x)

    def act(self, x, h=None):
        if self.m == "ROBB":
            y, h = self.r(x[:, None], h)
            return self.h(y[:, 0]), h
        return self(x), None


def features(x, b):
    # Same 15 history variables and 40 predictions as SA. Explicitly expose
    # current position and the three reachable immediate scores to every agent.
    z = x[:, 15:].reshape(-1, 20, 2)
    u = 5 * (z[:, :, 1] - z[:, :, 0])
    return np.column_stack((x, b / 19, u[np.arange(len(b))[:, None], sa.NB[b]])).astype(
        "f"
    )


def prep(s):
    x, q, a = cache(s)
    return x.numpy().reshape(-1, s[2], 55)[a].transpose(1, 0, 2).copy()


@t.no_grad()
def rollout(net, s, X):
    net.eval()
    e, (i, n, b), H = s
    action = []
    h = None
    for k in range(H):
        q, h = net.act(t.from_numpy(features(X[k], b)), h)
        b = sa.NB[b, q[:, :3].argmax(1).numpy()]
        action.append(b)
    return np.stack(action, 1)


def quality(s, b):
    e, (i, n, _), H = s
    y = e.y[i[:, None] + np.arange(H), n[:, None], b]
    return 0.5 * (y[:, :, 1] / 200 - y[:, :, 0]).mean(dtype=float)


def learn(m, seed):
    t.manual_seed(seed)
    np.random.seed(seed)
    e, v = training(seed)
    vc = [prep(s) for s in v]
    start, n, initial = schedule(e, seed)
    idx = start[:, None] + np.arange(-1, 48)
    x = sa.policy_state(e, idx.ravel(), n.repeat(49), sa.chosen)[0].reshape(960, 49, 55)
    net = Agent(m)
    target = copy.deepcopy(net).eval() if m != "MR.Q" else None
    opt = t.optim.Adam(net.parameters(), lr=0.0006)
    states = t.empty(46080, D)
    nxt = t.empty_like(states)
    acts = t.empty(46080, dtype=t.long)
    rew = t.empty(46080)
    prior = t.ones(46080)
    best = -1e9
    log = []
    tic = time.monotonic()
    for epoch in range(40):
        net.train()
        jj = np.arange(24) + 24 * epoch
        b = initial[jj]
        h = None
        I = t.arange(epoch * 1152, (epoch + 1) * 1152).view(24, 48)
        old = []
        val = []
        with t.no_grad():
            for k in range(48):
                i = I[:, k]
                states[i] = t.from_numpy(features(x[jj, k], b))
                q, h = net.act(states[i], h)
                if m == "ROBB":
                    p = t.distributions.Categorical(logits=q[:, :3])
                    a = p.sample()
                    old.append(p.log_prob(a))
                    val.append(q[:, 3])
                elif m == "MR.Q":
                    a = (q + (-t.empty_like(q).exponential_().log())).argmax(1)
                else:
                    eps = max(0.04, 1 - epoch / 28)
                    a = t.where(t.rand(24) < eps, t.randint(3, (24,)), q.argmax(1))
                acts[i] = a
                b = sa.NB[b, a.numpy()]
                y = e.y[start[jj] + k, n[jj], b]
                rew[i] = t.from_numpy(5 * (y[:, 1] / 200 - y[:, 0]))
                nxt[i] = t.from_numpy(features(x[jj, k + 1], b))
        end = (epoch + 1) * 1152
        if m == "MR.Q":
            for i in range(end - 1152, end):
                net.a.replay_buffer.add(
                    states[i].numpy(),
                    int(acts[i]),
                    nxt[i].numpy(),
                    float(rew[i]),
                    i % 48 == 47,
                    False,
                )
        if m in ["ROBB", "PQN"]:
            with t.no_grad():
                value = t.stack(val, 1) if m == "ROBB" else net(states[I]).amax(2)
                ret = t.zeros_like(value)
                ret[:, -1] = rew[I[:, -1]]
                for k in reversed(range(47)):
                    lam = 0.95 if m == "ROBB" else 0.65
                    ret[:, k] = rew[I[:, k]] + G * (
                        (1 - lam) * value[:, k + 1] + lam * ret[:, k + 1]
                    )
                adv = ret - value
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            if m == "ROBB":
                lp = t.stack(old, 1)
            batches = [j for _ in range(4) for j in t.randperm(24).split(2)]
        for z in range(48):
            step = epoch * 48 + z + 1
            if m == "MR.Q":
                net.a.train()
                continue
            if m in ["ROBB", "PQN"]:
                j = batches[z]
                ix = I[j]
                q = net(states[ix])
                if m == "ROBB":
                    p = t.distributions.Categorical(logits=q[:, :, :3])
                    ratio = (p.log_prob(acts[ix]) - lp[j]).exp()
                    loss = (
                        -t.minimum(
                            adv[j] * ratio, adv[j] * ratio.clamp(0.8, 1.2)
                        ).mean()
                        + 0.5 * (q[:, :, 3] - ret[j]).square().mean()
                        - 0.01 * p.entropy().mean()
                    )
                else:
                    loss = (
                        (q.gather(2, acts[ix][:, :, None]).squeeze(-1) - ret[j])
                        .square()
                        .mean()
                    )
            else:
                low = max(0, end - 3456) if m == "MeDQN" else 0
                ix = t.randint(low, end, (128,))
                r = t.arange(128)
                if m == "BTR":
                    prob = prior[:end] ** 0.5
                    ix = t.multinomial(prob, 128, replacement=True)
                    steps = (48 - ix % 48).clamp(max=3)
                    ix2 = ix + steps - 1
                    with t.no_grad():
                        nxt_a = net(nxt[ix2]).argmax(1)
                        target_q = target.quant(nxt[ix2])[0][r, :, nxt_a]
                        gain = sum(
                            (G**j) * rew[(ix + j).clamp(max=end - 1)] * (steps > j)
                            for j in range(3)
                        )
                        y = (
                            gain[:, None]
                            + ((G**steps) * (ix2 % 48 != 47))[:, None] * target_q
                        )
                    estimates, taus = net.quant(states[ix])
                    d = y[:, None, :] - estimates[r, :, acts[ix]][:, :, None]
                    prior[ix] = d.detach().abs().mean((1, 2)) + 0.001
                    w = prob[ix] ** (-0.4)
                    loss = (
                        (taus - (d < 0).float()).abs()
                        * F.smooth_l1_loss(d, t.zeros_like(d), reduction="none")
                        * (w / w.max())[:, None, None]
                    ).mean()
                else:
                    with t.no_grad():
                        u = target(nxt[ix])
                        o = net(nxt[ix])
                        if m == "RLChain":
                            boot = u[r, o.argmax(1)]
                        elif m == "MINTO-DQN":
                            boot = t.minimum(u, o).amax(1)
                        else:
                            boot = u.amax(1)
                        y = rew[ix] + G * (ix % 48 != 47) * boot
                    loss = (net(states[ix])[r, acts[ix]] - y).square().mean()
                    if m == "MeDQN":
                        aux = states[t.randint(low, end, (128,))]
                        loss = (
                            loss
                            + (1 - 0.9 * step / 1920)
                            * (net(aux) - target(aux).detach()).square().mean()
                        )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if step % 80 == 0:
                target.load_state_dict(net.state_dict())
        if epoch % 4 == 3:
            scores = [quality(s, rollout(net, s, c)) for s, c in zip(v, vc)]
            score = float(np.mean(scores))
            log.append([step, *scores, score])
            if score > best:
                best = score
                pick = step
                t.save(net.state_dict(), out / "fit" / f"{m}_{seed}.pt")
    (out / "fit" / f"{m}_{seed}.json").write_text(
        json.dumps(dict(step=pick, checks=log, wall_s=time.monotonic() - tic))
    )
    print(m, seed, pick, best, time.monotonic() - tic, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        learn(sys.argv[1], seed)
