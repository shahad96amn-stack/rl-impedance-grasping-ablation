"""First force-limit violation per episode: contact type, phase, onset (nominal test set)."""
import json, pickle, numpy as np, env as E
from train import safe
K = int(open("results2/best_k.txt").read())
CELLS = {"stiff_clamp": "g=fix3000,c=1", "fixed_clamp": f"g=fix{K},c=1", "var_clamp": "g=var,c=1",
         "var_noclamp": "g=var,c=0", "var_clamp_rate": "g=var,c=1,r=0.05", "stiff_noclamp": "g=fix3000,c=0"}
out = {}
for c, m in CELLS.items():
    agg = np.zeros(4); lifted = 0; tot = 0; ts = []
    for sd in range(10):
        ag = pickle.load(open(f"runsB/{safe(m)}_lr0.0003_s{sd}.pkl", "rb"))
        ev = E.GraspEnv(1000, m, seed=777 + sd); o = ev.reset()
        ev.vsrc = np.zeros(1000, int); ev.vt = np.zeros(1000, int); ev.vlift = np.zeros(1000, bool)
        for _ in range(E.EP_STEPS):
            a, _, _ = ag.act(o, deterministic=True); ev.step(a); o = ev.obs()
        for k in range(1, 4): agg[k] += (ev.vsrc == k).sum()
        v = ev.vsrc > 0; tot += v.sum(); lifted += (ev.vlift & v).sum(); ts += list(ev.vt[v] * E.T_CTRL)
    out[c] = dict(n_viol=int(tot), finger=float(agg[1] / max(tot, 1)), top=float(agg[2] / max(tot, 1)),
                  table=float(agg[3] / max(tot, 1)), lifted=float(lifted / max(tot, 1)), onset=float(np.median(ts)) if ts else None)
    print(c, out[c], flush=True)
json.dump(out, open("results2/viol_source.json", "w"), indent=1)
