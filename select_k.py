"""Stage A selection: fixed compliant stiffness K for the clamped fixed-impedance learner.
Evaluates each tuning-seed policy (seeds 100-102) on 1,000 tuning episodes (seed 5000, disjoint
from test seeds) and selects the K with the highest mean safe success."""
import json, pickle, numpy as np, env as E
from train import safe
res = {}
for k in [200, 400, 800, 1500]:
    m = f"g=fix{k},c=1"; vals = []
    for sd in [100, 101, 102]:
        ag = pickle.load(open(f"runsA/{safe(m)}_lr0.0003_s{sd}.pkl", "rb"))
        ev = E.GraspEnv(1000, m, seed=5000 + sd); o = ev.reset()
        for _ in range(E.EP_STEPS):
            a, _, _ = ag.act(o, deterministic=True); _, info = ev.step(a); o = ev.obs()
        vals.append(dict(success=float(info["success"].mean()), safe=float((info["success"] & ~info["viol"]).mean()),
                         viol=float(info["viol"].mean())))
    res[k] = dict(per_seed=vals, safe_mean=float(np.mean([v["safe"] for v in vals])),
                  success_mean=float(np.mean([v["success"] for v in vals])), viol_mean=float(np.mean([v["viol"] for v in vals])))
    print(k, res[k]["safe_mean"], res[k]["success_mean"], res[k]["viol_mean"], flush=True)
best = max(res, key=lambda k: (res[k]["safe_mean"], res[k]["success_mean"]))
json.dump(dict(grid=res, best_k=best), open("results2/k_tuning.json", "w"), indent=1)
open("results2/best_k.txt", "w").write(str(best)); print("best", best)
