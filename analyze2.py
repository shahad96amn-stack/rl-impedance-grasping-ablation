"""Statistics and figures for the revised factorial study."""
import json, glob, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train import safe

R = json.load(open("results2/eval_main.json"))
K = int(open("results2/best_k.txt").read())
DISTS = ["train", "size", "mass", "friction", "fragile", "noise"]
DN = {"train": "Nominal (IID)", "size": "Wider", "mass": "Heavier", "friction": "Low friction",
      "fragile": "Fragile", "noise": "High noise"}
NM = {"stiff_noclamp": "Stiff", "stiff_clamp": "Stiff+C", "fixed_noclamp": "Fixed", "fixed_clamp": "Fixed+C",
      "var_noclamp": "Var", "var_clamp": "Var+C", "fixed_clamp_dummy": "Fixed+C+2D", "var_clamp_rate": "Var+C+RL",
      "scripted": "Scripted"}
CELLS = [c for c in NM if c != "scripted"]
COL = {"stiff": "#d9534f", "fixed": "#2a9d55", "var": "#2a6fdb"}
os.makedirs("figs2", exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
rng = np.random.default_rng(0)


def sv(cell, d, k):
    return np.array([R[cell][str(s)][d][k] for s in range(10)])


def ci95(x):
    x = np.asarray(x, float)
    return 0.0 if len(x) < 2 or x.std() == 0 else stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def iqm(x):
    x = np.sort(x); n = len(x); return float(x[int(n * .25):int(np.ceil(n * .75))].mean())


def compare(a, b):
    t = stats.ttest_ind(a, b, equal_var=False); u = stats.mannwhitneyu(a, b, alternative="two-sided")
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
    return dict(diff=float(a.mean() - b.mean()), welch_p=float(t.pvalue), mwu_p=float(u.pvalue),
                d=float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan"),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, ps[j] * (m - i))); adj[j] = run
    return adj


out = {"K": K, "table": {}, "anova": {}, "contrasts": {}}
for c in CELLS + ["scripted"]:
    out["table"][c] = {d: {k: dict(mean=float(sv(c, d, k).mean()), sd=float(sv(c, d, k).std(ddof=1)),
                                   iqm=iqm(sv(c, d, k)), ci=float(ci95(sv(c, d, k))), min=float(sv(c, d, k).min()))
                           for k in ["success", "safe_success", "viol", "broken", "peak_mean", "peak_p95"]}
                       for d in DISTS}
    if c in ("var_clamp", "var_noclamp", "var_clamp_rate"):
        js = [R[c][str(s)]["train"].get("jaw_switch") for s in range(10)]
        out["table"][c]["train"]["jaw_switch"] = float(np.mean([j for j in js if j is not None]))

# two-way ANOVA (balanced 3x2, n=10): gain type x clamp
for k in ["safe_success", "viol", "success"]:
    Y = np.array([[sv(f"{g}_{c}", "train", k) for c in ["noclamp", "clamp"]] for g in ["stiff", "fixed", "var"]])
    a, b, n = 3, 2, 10
    gm = Y.mean(); ma = Y.mean(axis=(1, 2)); mb = Y.mean(axis=(0, 2)); mab = Y.mean(axis=2)
    ssa = b * n * ((ma - gm) ** 2).sum(); ssb = a * n * ((mb - gm) ** 2).sum()
    ssab = n * ((mab - ma[:, None] - mb[None, :] + gm) ** 2).sum(); sse = ((Y - mab[:, :, None]) ** 2).sum()
    dfe = a * b * (n - 1)
    res = {}
    for name, ss, df in [("gain_type", ssa, a - 1), ("clamp", ssb, b - 1), ("interaction", ssab, (a - 1) * (b - 1))]:
        F = (ss / df) / (sse / dfe)
        res[name] = dict(F=float(F), df=[df, dfe], p=float(stats.f.sf(F, df, dfe)), eta2_partial=float(ss / (ss + sse)))
    out["anova"][k] = res

# planned single-factor contrasts (primary family: nominal safe success)
PLAN = [("compliance|clamp", "fixed_clamp", "stiff_clamp"), ("compliance|noclamp", "fixed_noclamp", "stiff_noclamp"),
        ("modulation|clamp", "var_clamp", "fixed_clamp"), ("modulation|noclamp", "var_noclamp", "fixed_noclamp"),
        ("clamp|stiff", "stiff_clamp", "stiff_noclamp"), ("clamp|fixed", "fixed_clamp", "fixed_noclamp"),
        ("clamp|var", "var_clamp", "var_noclamp"), ("dimensionality", "fixed_clamp_dummy", "fixed_clamp"),
        ("rate_limit", "var_clamp_rate", "var_clamp")]
for d in DISTS:
    for k in ["safe_success", "viol", "success", "peak_mean"]:
        cs = {nm: compare(sv(x, d, k), sv(y, d, k)) for nm, x, y in PLAN}
        adj = holm([cs[nm]["welch_p"] for nm, _, _ in PLAN])
        for (nm, _, _), p in zip(PLAN, adj): cs[nm]["holm_p"] = float(p)
        out["contrasts"][f"{d}|{k}"] = cs
# scripted vs best learned (fixed_clamp) and vs var_clamp
out["scripted_cmp"] = {f"{d}|{o}": compare(sv("scripted", d, "safe_success"), sv(o, d, "safe_success"))
                       for d in DISTS for o in ["fixed_clamp", "var_clamp"]}
sp = [out["scripted_cmp"][k]["welch_p"] for k in out["scripted_cmp"]]
for k, p in zip(list(out["scripted_cmp"]), holm(sp)): out["scripted_cmp"][k]["holm_p"] = float(p)

# learning curves and reliability
curves = {}
for c in CELLS:
    m = {"stiff_noclamp": "g=fix3000,c=0", "stiff_clamp": "g=fix3000,c=1", "fixed_noclamp": f"g=fix{K},c=0",
         "fixed_clamp": f"g=fix{K},c=1", "var_noclamp": "g=var,c=0", "var_clamp": "g=var,c=1",
         "fixed_clamp_dummy": f"g=fix{K},c=1,d=2", "var_clamp_rate": "g=var,c=1,r=0.05"}[c]
    cs = [json.load(open(f)) for f in sorted(glob.glob(f"runsB/{safe(m)}_lr0.0003_s*_curve.json"))]
    L = min(len(x) for x in cs); steps = np.array([cs[0][i]["steps"] for i in range(L)])
    S = np.array([[x[i]["success"] * (1 - x[i]["viol"]) for i in range(L)] for x in cs])
    curves[c] = (steps, S)
out["failed_seeds"] = {c: int((sv(c, "train", "success") < 0.2).sum()) for c in CELLS}

# extra experiments if present
for name in ["eval_lr", "eval_sens", "eval_smooth"]:
    p = f"results2/{name}.json"
    if os.path.exists(p): out[name] = json.load(open(p))
json.dump(out, open("results2/stats2.json", "w"), indent=1)

# paired tests for test-time interventions (same 10 trained Var+C policies), Holm over the four interventions
if os.path.exists("results2/eval_smooth.json"):
    SMt = json.load(open("results2/eval_smooth.json")); tt = {}
    for k in ["viol", "safe_success"]:
        base = np.array([SMt["none"][str(s)][k] for s in range(10)]); res = {}
        for t in ["lp0.5", "lp0.25", "lp0.1", "rate0.05"]:
            x = np.array([SMt[t][str(s)][k] for s in range(10)])
            res[t] = dict(diff=float((x - base).mean()), paired_t_p=float(stats.ttest_rel(x, base).pvalue),
                          wilcoxon_p=float(stats.wilcoxon(x, base).pvalue),
                          n_improved=int(((x - base) * (1 if k == "safe_success" else -1) > 0).sum()))
        adj = holm([res[t]["paired_t_p"] for t in res])
        for t, p in zip(res, adj): res[t]["holm_p"] = float(p)
        tt[k] = res
    out["smooth_tests"] = tt
if os.path.exists("results2/clamp_activity.json"): out["clamp_activity"] = json.load(open("results2/clamp_activity.json"))
json.dump(out, open("results2/stats2.json", "w"), indent=1)

# ---------------- figures
# Fig: factorial interaction (safe success, violations)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for j, (k, lab) in enumerate([("safe_success", "Safe success (%)"), ("viol", "Episodes with violation (%)")]):
    for g, off in [("stiff", -0.06), ("fixed", 0), ("var", 0.06)]:
        mu = [sv(f"{g}_{c}", "train", k).mean() * 100 for c in ["noclamp", "clamp"]]
        er = [ci95(sv(f"{g}_{c}", "train", k)) * 100 for c in ["noclamp", "clamp"]]
        lab_g = {"stiff": "Stiff (3000 N/m)", "fixed": f"Fixed compliant ({K} N/m)", "var": "Policy-varied"}[g]
        ax[j].errorbar(np.array([0, 1]) + off, mu, yerr=er, color=COL[g], marker="o", capsize=3, lw=1.6, label=lab_g)
        for ci, c in enumerate(["noclamp", "clamp"]):
            v = sv(f"{g}_{c}", "train", k) * 100
            ax[j].scatter(np.full(10, ci + off) + rng.uniform(-.02, .02, 10), v, s=6, color=COL[g], alpha=.35)
    ax[j].set_xticks([0, 1]); ax[j].set_xticklabels(["Clamp off", "Clamp on"]); ax[j].set_xlim(-.3, 1.3)
    ax[j].set_ylabel(lab); ax[j].set_ylim(-3, 103); ax[j].grid(alpha=.25, lw=.5)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, .9)); fig.savefig("figs2/fig_factorial.png"); plt.close()

# Fig: learning curves
fig, ax = plt.subplots(figsize=(7.0, 2.6))
sty = {"stiff_noclamp": ("stiff", "--"), "stiff_clamp": ("stiff", "-"), "fixed_noclamp": ("fixed", "--"),
       "fixed_clamp": ("fixed", "-"), "var_noclamp": ("var", "--"), "var_clamp": ("var", "-")}
for c, (g, ls) in sty.items():
    st_, S = curves[c]; mu = S.mean(0); e = np.array([ci95(S[:, i]) for i in range(S.shape[1])])
    ax.plot(st_ / 1e6, mu * 100, color=COL[g], ls=ls, lw=1.5, label=NM[c])
    ax.fill_between(st_ / 1e6, (mu - e) * 100, (mu + e) * 100, color=COL[g], alpha=.1, lw=0)
ax.set_xlabel("Environment steps (millions)"); ax.set_ylabel("Safe success (%)"); ax.set_ylim(-2, 102)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left"); ax.grid(alpha=.25, lw=.5)
fig.tight_layout(); fig.savefig("figs2/fig_learning.png"); plt.close()

# Fig: shifts (clamped cells + scripted)
show = ["stiff_clamp", "fixed_clamp", "var_clamp", "scripted"]
cc = {"stiff_clamp": COL["stiff"], "fixed_clamp": COL["fixed"], "var_clamp": COL["var"], "scripted": "#6c757d"}
fig, ax = plt.subplots(figsize=(7.0, 2.6)); w = .2
for i, c in enumerate(show):
    mu = [sv(c, d, "safe_success").mean() * 100 for d in DISTS]; e = [ci95(sv(c, d, "safe_success")) * 100 for d in DISTS]
    ax.bar(np.arange(6) + (i - 1.5) * w, mu, w, yerr=e, color=cc[c], label=NM[c], error_kw=dict(lw=.7, capsize=1.5))
ax.set_xticks(range(6)); ax.set_xticklabels([DN[d] for d in DISTS]); ax.set_ylabel("Safe success (%)")
ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, 1.16))
fig.tight_layout(); fig.savefig("figs2/fig_shifts.png"); plt.close()

# Fig: tuning (stage A K sweep + scripted grid)
KT = json.load(open("results2/k_tuning.json")); TT = json.load(open("results/scripted_tuning.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
ks = sorted(int(k) for k in KT["grid"])
for key, lab, col in [("safe", "Safe success", COL["fixed"]), ("success", "Success", "#555"), ("viol", "Violation", COL["stiff"])]:
    vals = np.array([[s[key] for s in KT["grid"][str(k)]["per_seed"]] for k in ks]) * 100
    ax[0].plot(ks, vals.mean(1), marker="o", color=col, label=lab)
    for i, k in enumerate(ks): ax[0].scatter([k] * vals.shape[1], vals[i], s=6, color=col, alpha=.4)
ax[0].set_xscale("log"); ax[0].minorticks_off(); ax[0].set_xticks(ks); ax[0].set_xticklabels(ks); ax[0].set_xlabel("Fixed stiffness K (N/m)")
ax[0].set_ylabel("%"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) Fixed-impedance learner", fontsize=8.5)
kk = sorted({g["k"] for g in TT["grid"]}); sq = sorted({g["sq"] for g in TT["grid"]})
Z = np.array([[next(g["safe_success"] for g in TT["grid"] if g["k"] == a and g["sq"] == b) for b in sq] for a in kk])
im = ax[1].imshow(Z * 100, cmap="Greens", vmin=0, vmax=100, aspect="auto", origin="lower")
for a in range(len(kk)):
    for b in range(len(sq)):
        ax[1].text(b, a, f"{Z[a, b]*100:.0f}", ha="center", va="center", fontsize=6.5, color="w" if Z[a, b] > .6 else "k")
ax[1].set_xticks(range(len(sq))); ax[1].set_xticklabels([f"{s*1000:g}" for s in sq]); ax[1].set_yticks(range(len(kk)))
ax[1].set_yticklabels(kk); ax[1].set_xlabel("Squeeze offset δ (mm)"); ax[1].set_ylabel("K (N/m)")
ax[1].set_title("(b) Scripted controller, safe success (%)", fontsize=8.5)
fig.tight_layout(); fig.savefig("figs2/fig_tuning.png"); plt.close()

if "eval_sens" in out:
    E_ = out["eval_sens"]; names = list(E_)
    lbl = {"nominal": "Nominal", "KC_750": "$k_c$ ×0.5", "KC_3000": "$k_c$ ×2", "CC_4": "$c_c$ ×0.5", "CC_16": "$c_c$ ×2",
           "MF_0.05": "Jaw mass ×0.5", "MF_0.2": "Jaw mass ×2", "dt_1ms": "Δt = 1 ms"}
    cols = {"stiff_clamp": COL["stiff"], "fixed_clamp": COL["fixed"], "var_clamp": COL["var"], "scripted": "#6c757d"}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for j, k in enumerate(["safe_success", "viol"]):
        for i, c in enumerate(cols):
            mu = [np.mean([E_[n][c][str(s)][k] for s in range(10)]) * 100 for n in names]
            ax[j].plot(range(len(names)), mu, marker="o", ms=3.5, color=cols[c], label=NM[c], lw=1.2)
        ax[j].set_xticks(range(len(names))); ax[j].set_xticklabels([lbl[n] for n in names], rotation=40, ha="right", fontsize=7)
        ax[j].set_ylabel({"safe_success": "Safe success (%)", "viol": "Violation (%)"}[k]); ax[j].set_ylim(-3, 103)
        ax[j].grid(alpha=.25, lw=.5)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("figs2/fig_sensitivity.png"); plt.close()

if "eval_smooth" in out:
    S_ = out["eval_smooth"]; tags = ["none", "lp0.5", "lp0.25", "lp0.1", "rate0.05"]
    lab = {"none": "None", "lp0.5": "LP α=0.5", "lp0.25": "LP α=0.25", "lp0.1": "LP α=0.1", "rate0.05": "Rate ≤0.05"}
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for j, (k, yl) in enumerate([("jaw_switch", "Jaw-stiffness switching\n(decades/step, held)"), ("viol", "Violation (%)"),
                                 ("safe_success", "Safe success (%)")]):
        sc_ = 1 if k == "jaw_switch" else 100
        v = [[S_[t][str(s)][k] * sc_ for s in range(10)] for t in tags]
        ax[j].bar(range(len(tags)), [np.mean(x) for x in v], yerr=[ci95(x) for x in v], color=COL["var"], alpha=.8, capsize=2)
        for i, x in enumerate(v): ax[j].scatter(i + rng.uniform(-.15, .15, 10), x, s=5, color="k", alpha=.5)
        ax[j].set_xticks(range(len(tags))); ax[j].set_xticklabels([lab[t] for t in tags], rotation=40, ha="right", fontsize=7)
        ax[j].set_ylabel(yl, fontsize=8)
    fig.tight_layout(); fig.savefig("figs2/fig_intervention.png"); plt.close()
print("ok")
