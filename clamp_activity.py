"""Share of nominal test episodes in which the commanded actuator force (arm |F| or jaw |f_a|) exceeded F_safe
at least once, before any clamping (10 seeds x 1,000 episodes per condition)."""
import json, pickle, numpy as np, env as E
from train import safe
K = int(open("results2/best_k.txt").read())
out = {}
for c, m in {"fixed_noclamp": f"g=fix{K},c=0", "fixed_clamp": f"g=fix{K},c=1", "stiff_noclamp": "g=fix3000,c=0",
             "var_noclamp": "g=var,c=0", "var_clamp": "g=var,c=1"}.items():
    r = []
    for sd in range(10):
        ag = pickle.load(open(f"runsB/{safe(m)}_lr0.0003_s{sd}.pkl", "rb"))
        ev = E.GraspEnv(1000, m, seed=777 + sd); o = ev.reset(); ev.cmd_over = np.zeros(1000, bool)
        for _ in range(E.EP_STEPS):
            a, _, _ = ag.act(o, deterministic=True); ev.step(a); o = ev.obs()
        r.append(float(ev.cmd_over.mean()))
    out[c] = dict(per_seed=r, mean=float(np.mean(r))); print(c, round(np.mean(r) * 100, 1), flush=True)
json.dump(out, open("results2/clamp_activity.json", "w"), indent=1)
