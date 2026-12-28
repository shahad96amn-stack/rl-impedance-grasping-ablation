"""Revision evaluation: factorial cells x 10 seeds x 6 distributions, scripted baseline,
simulation-parameter sensitivity, and test-time gain-smoothing intervention."""
import json, pickle, sys
import numpy as np
import env as E
from scripted import run_scripted
from train import safe

DISTS = ["train", "size", "mass", "friction", "fragile", "noise"]
N = 1000
TEST = 777
K = int(open("results2/best_k.txt").read())
CELLS = {
    "stiff_noclamp": "g=fix3000,c=0", "stiff_clamp": "g=fix3000,c=1",
    "fixed_noclamp": f"g=fix{K},c=0", "fixed_clamp": f"g=fix{K},c=1",
    "var_noclamp": "g=var,c=0", "var_clamp": "g=var,c=1",
    "fixed_clamp_dummy": f"g=fix{K},c=1,d=2", "var_clamp_rate": "g=var,c=1,r=0.05",
}
SIM = {"nominal": {}, "KC_750": {"KC": 750.0}, "KC_3000": {"KC": 3000.0},
       "CC_4": {"CC": 4.0}, "CC_16": {"CC": 16.0}, "MF_0.05": {"MF": 0.05}, "MF_0.2": {"MF": 0.2},
       "dt_1ms": {"DT": 0.001, "SUB": 20}}
DEFAULT = {k: getattr(E, k) for k in ["KC", "CC", "MF", "DT", "SUB"]}


def set_sim(p):
    for k, v in DEFAULT.items(): setattr(E, k, v)
    for k, v in p.items(): setattr(E, k, v)


def summ(info, extra=None):
    s, v = info["success"], info["viol"]
    out = dict(success=float(s.mean()), safe_success=float((s & ~v).mean()), viol=float(v.mean()),
               broken=float(info["broken"].mean()), peak_mean=float(info["peak"].mean()),
               peak_p95=float(np.percentile(info["peak"], 95)))
    if extra: out.update(extra)
    return out


def run_policy(ag, mode, dist, seed, smooth=1.0, rate=None, chatter=False):
    ev = E.GraspEnv(N, mode, seed=seed, dist=dist); o = ev.reset()
    if smooth != 1.0: ev.smooth = smooth
    if rate is not None: ev.rate = rate
    ch = np.zeros(N); cnt = np.zeros(N)
    for _ in range(E.EP_STEPS):
        a, _, _ = ag.act(o, deterministic=True)
        prev = ev.logk[:, 1].copy() if ev.variable else None
        _, info = ev.step(a); o = ev.obs()
        if ev.variable and chatter:
            held = ev.zo > 0.005
            ch += np.abs(ev.logk[:, 1] - prev) * held; cnt += held
    extra = None
    if chatter and ev.variable:
        c = ch / np.maximum(cnt, 1); ok = cnt > 10
        extra = dict(jaw_switch=float(c[ok].mean()) if ok.any() else None)
    return summ(info, extra)


def load(cell, sd, lr="0.0003", d="runsB"):
    return pickle.load(open(f"{d}/{safe(CELLS[cell])}_lr{lr}_s{sd}.pkl", "rb"))


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "main":
        res = {}
        for cell in CELLS:
            res[cell] = {}
            for sd in range(10):
                ag = load(cell, sd)
                res[cell][sd] = {d: run_policy(ag, CELLS[cell], d, TEST + sd, chatter=(d == "train")) for d in DISTS}
            print(cell, np.mean([res[cell][s]["train"]["safe_success"] for s in range(10)]), flush=True)
        T = json.load(open("results/scripted_tuning.json"))["best"]
        res["scripted"] = {sd: {d: summ(run_scripted(N, T["k"], T["sq"], seed=TEST + sd, dist=d)) for d in DISTS}
                           for sd in range(10)}
        json.dump(res, open("results2/eval_main.json", "w"), indent=1)
    elif part == "lr":
        res = {}
        for cell in list(CELLS)[:6]:
            res[cell] = {sd: run_policy(load(cell, sd, "0.001", "runsC"), CELLS[cell], "train", TEST + sd) for sd in range(5)}
        json.dump(res, open("results2/eval_lr.json", "w"), indent=1)
    elif part == "sens":
        T = json.load(open("results/scripted_tuning.json"))["best"]
        res = {}
        for name, p in SIM.items():
            set_sim(p); res[name] = {}
            for cell in ["stiff_clamp", "fixed_clamp", "var_clamp", "var_noclamp", "stiff_noclamp"]:
                res[name][cell] = {sd: run_policy(load(cell, sd), CELLS[cell], "train", TEST + sd) for sd in range(10)}
            res[name]["scripted"] = {sd: summ(run_scripted(N, T["k"], T["sq"], seed=TEST + sd)) for sd in range(10)}
            print(name, flush=True)
        set_sim({})
        json.dump(res, open("results2/eval_sens.json", "w"), indent=1)
    elif part == "smooth":
        res = {}
        for tag, kw in [("none", {}), ("lp0.5", {"smooth": 0.5}), ("lp0.25", {"smooth": 0.25}),
                        ("lp0.1", {"smooth": 0.1}), ("rate0.05", {"rate": 0.05})]:
            res[tag] = {sd: run_policy(load("var_clamp", sd), CELLS["var_clamp"], "train", TEST + sd, chatter=True, **kw)
                        for sd in range(10)}
            print(tag, np.mean([res[tag][s]["viol"] for s in range(10)]), flush=True)
        json.dump(res, open("results2/eval_smooth.json", "w"), indent=1)
