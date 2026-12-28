"""Train one (mode, seed) with PPO; log learning curve; save policy."""
import sys, json, time, pickle
import numpy as np
import env as E
from ppo import PPO

GAMMA, LAM = 0.99, 0.95


def safe(mode):
    return mode.replace("=", "").replace(",", "_")


def evaluate(agent, mode, n=500, seed=12345, dist="train"):
    ev = E.GraspEnv(n, mode, seed=seed, dist=dist)
    obs = ev.reset()
    for _ in range(E.EP_STEPS):
        a, _, _ = agent.act(obs, deterministic=True)
        _, info = ev.step(a)
        obs = ev.obs()
    return info


def train(mode, seed, total_steps=600_000, n_envs=32, horizon=150, out="runs", lr=3e-4, tag=""):
    ev = E.GraspEnv(n_envs, mode, seed=seed)
    agent = PPO(E.GraspEnv.OBS_DIM, ev.act_dim, seed, lr=lr)
    obs = ev.reset()
    steps, curve, t0 = 0, [], time.time()
    ep_succ = []
    while steps < total_steps:
        O, A, LP, V, R, D = [], [], [], [], [], []
        agent.norm.update(obs)
        for _ in range(horizon):
            a, lp, v = agent.act(obs)
            r, info = ev.step(a)
            O.append(obs); A.append(a); LP.append(lp); V.append(v); R.append(r)
            D.append(info["done"].astype(float))
            if info["done"].any():
                ep_succ += list(info["success"][info["done"]])
                idx = np.where(info["done"])[0]
                ev.reset(idx)
            obs = ev.obs()
            agent.norm.update(obs)
        last_v = agent.value(obs)
        O, A, LP, V, R, D = map(np.array, (O, A, LP, V, R, D))
        adv = np.zeros_like(R); gae = 0
        for t in reversed(range(horizon)):
            nv = last_v if t == horizon - 1 else V[t + 1]
            delta = R[t] + GAMMA * nv * (1 - D[t]) - V[t]
            gae = delta + GAMMA * LAM * (1 - D[t]) * gae
            adv[t] = gae
        ret = adv + V
        f = lambda x: x.reshape(-1, *x.shape[2:])
        agent.update(f(O), f(A), f(LP), f(adv), f(ret))
        steps += horizon * n_envs
        if len(curve) == 0 or steps - curve[-1]["steps"] >= 30_000 or steps >= total_steps:
            info = evaluate(agent, mode, n=200, seed=999)
            curve.append(dict(steps=steps, episodes=steps // E.EP_STEPS,
                              success=float(info["success"].mean()),
                              peak=float(info["peak"].mean()),
                              viol=float(info["viol"].mean()),
                              train_succ=float(np.mean(ep_succ[-200:])) if ep_succ else 0.0))
            print(mode, seed, curve[-1], f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(agent, open(f"{out}/{safe(mode)}{tag}_s{seed}.pkl", "wb"))
    json.dump(curve, open(f"{out}/{safe(mode)}{tag}_s{seed}_curve.json", "w"))
    return agent


if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600_000
    lr = float(sys.argv[4]) if len(sys.argv) > 4 else 3e-4
    out = sys.argv[5] if len(sys.argv) > 5 else "runs"
    train(mode, seed, steps, lr=lr, out=out, tag=f"_lr{lr:g}")
