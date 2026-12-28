"""Minimal PPO (clipped surrogate, GAE) implemented in NumPy with manual backprop."""
import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_scale=1.0):
        self.W, self.b = [], []
        for i, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            g = np.sqrt(2) if i < len(sizes) - 2 else out_scale
            q, _ = np.linalg.qr(rng.standard_normal((max(a, c), min(a, c))))
            w = (q if a >= c else q.T)[:a, :c] * g
            self.W.append(w.astype(np.float64)); self.b.append(np.zeros(c))

    def params(self):
        return self.W + self.b

    def forward(self, x):
        hs = [x]
        for i in range(len(self.W)):
            x = x @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                x = np.tanh(x)
            hs.append(x)
        return x, hs

    def backward(self, hs, gout):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        g = gout
        for i in reversed(range(len(self.W))):
            gW[i] = hs[i].T @ g; gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (1 - hs[i] ** 2)
        return gW + gb


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr = params, lr
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads, max_norm=0.5):
        gn = np.sqrt(sum((g ** 2).sum() for g in grads))
        s = min(1.0, max_norm / (gn + 1e-8))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * s
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            mh = m / (1 - 0.9 ** self.t); vh = v / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class RunningNorm:
    def __init__(self, d):
        self.mean, self.var, self.n = np.zeros(d), np.ones(d), 1e-4

    def update(self, x):
        bm, bv, bn = x.mean(0), x.var(0), len(x)
        d = bm - self.mean; tot = self.n + bn
        self.mean = self.mean + d * bn / tot
        self.var = (self.var * self.n + bv * bn + d ** 2 * self.n * bn / tot) / tot
        self.n = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10)


class PPO:
    def __init__(self, obs_dim, act_dim, seed, lr=3e-4, hidden=64):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.pi = MLP([obs_dim, hidden, hidden, act_dim], rng, out_scale=0.01)
        self.vf = MLP([obs_dim, hidden, hidden, 1], rng, out_scale=1.0)
        self.logstd = np.full(act_dim, -0.5)
        self.opt_pi = Adam(self.pi.params() + [self.logstd], lr)
        self.opt_vf = Adam(self.vf.params(), lr * 3)
        self.norm = RunningNorm(obs_dim)

    def act(self, obs, deterministic=False):
        o = self.norm(obs)
        mu, _ = self.pi.forward(o)
        if deterministic:
            return mu, None, None
        a = mu + np.exp(self.logstd) * self.rng.standard_normal(mu.shape)
        logp = self._logp(a, mu)
        v, _ = self.vf.forward(o)
        return a, logp, v[:, 0]

    def value(self, obs):
        v, _ = self.vf.forward(self.norm(obs)); return v[:, 0]

    def _logp(self, a, mu):
        s = np.exp(self.logstd)
        return (-0.5 * ((a - mu) / s) ** 2 - self.logstd - 0.5 * np.log(2 * np.pi)).sum(1)

    def update(self, obs, act, logp_old, adv, ret, epochs=10, mb=1024, clip=0.2,
               ent_coef=0.0, vf_coef=0.5):
        o_all = self.norm(obs)
        N = len(obs)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = []
        for _ in range(epochs):
            perm = self.rng.permutation(N)
            for st in range(0, N, mb):
                ix = perm[st:st + mb]; o = o_all[ix]; a = act[ix]; A = adv[ix]
                mu, hp = self.pi.forward(o)
                s = np.exp(self.logstd)
                z = (a - mu) / s
                logp = (-0.5 * z ** 2 - self.logstd - 0.5 * np.log(2 * np.pi)).sum(1)
                ratio = np.exp(logp - logp_old[ix])
                unclipped = ratio * A
                clipped = np.clip(ratio, 1 - clip, 1 + clip) * A
                use = (unclipped <= clipped).astype(float)  # gradient flows where min is unclipped
                n = len(ix)
                dL_dlogp = -(use * ratio * A) / n
                g_mu = dL_dlogp[:, None] * (z / s)
                g_logstd = (dL_dlogp[:, None] * (z ** 2 - 1)).sum(0) - ent_coef
                v, hv = self.vf.forward(o)
                g_v = (vf_coef * 2 * (v[:, 0] - ret[ix]) / n)[:, None]
                self.opt_pi.step(self.pi.backward(hp, g_mu) + [g_logstd])
                self.opt_vf.step(self.vf.backward(hv, g_v), max_norm=5.0)
                stats.append(np.mean(np.abs(ratio - 1) > clip))
        np.clip(self.logstd, -2.5, 0.5, out=self.logstd)
        return float(np.mean(stats))
