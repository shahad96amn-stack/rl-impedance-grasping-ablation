"""Architecture diagram and gain-profile trace of a trained VIC-RL policy."""
import json, pickle, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import env as E

os.makedirs("figs2", exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "savefig.dpi": 300})

# ---------------- architecture
fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.axis("off"); ax.set_xlim(0, 132); ax.set_ylim(0, 46)
BW, BH, Y = 18, 13, 16
xs = [1, 29, 57, 85, 113]
labels = [("PPO policy", "$\\pi_\\theta(a\\,|\\,s)$\n50 Hz"),
          ("Target filter", "rate-limited\n$p^*$, $a^*$"),
          ("Impedance law", "Eq. (2)\n$D=2\\sqrt{KM}$"),
          ("Force clamp", "Eq. (3)\n$\\|F\\|\\leq F_{safe}$"),
          ("Plant", "gripper + object\n500 Hz")]
cols = ["#dce8fb", "#eef3fb", "#eef3fb", "#fde3e1", "#f2f2f2"]
for x, (t1, t2), c in zip(xs, labels, cols):
    ax.add_patch(FancyBboxPatch((x, Y), BW, BH, boxstyle="round,pad=0.3,rounding_size=1.5", fc=c, ec="#333", lw=.9))
    ax.text(x + BW / 2, Y + BH * 0.74, t1, ha="center", va="center", fontsize=7.6, weight="bold")
    ax.text(x + BW / 2, Y + BH * 0.33, t2, ha="center", va="center", fontsize=6.9, linespacing=1.3)
mid = Y + BH / 2
edge_lbl = ["$\\Delta p^*, a^*$", "$p^*, a^*$", "$F, f_a$", "$F, f_a$"]
for i in range(4):
    x1, x2 = xs[i] + BW + 1.2, xs[i + 1] - 1.2
    ax.annotate("", (x2, mid), (x1, mid), arrowprops=dict(arrowstyle="-|>", lw=1, color="#333"))
    ax.text((x1 + x2) / 2, mid + 1.4, edge_lbl[i], ha="center", va="bottom", fontsize=6.6)
# stiffness path (above)
ax.annotate("", (xs[2] + BW / 2, Y + BH + 0.6), (xs[0] + BW / 2, Y + BH + 0.6),
            arrowprops=dict(arrowstyle="-|>", lw=1, color="#2a6fdb", connectionstyle="arc3,rad=-0.25"))
ax.text((xs[0] + xs[2]) / 2 + BW / 2, 41.5, "stiffness scales $\\kappa_p,\\kappa_a \\rightarrow K_p, K_a \\in [100, 3000]$ N/m (VIC only)",
        ha="center", va="top", fontsize=6.8, color="#2a6fdb")
# feedback (below)
fy = 6
ax.plot([xs[4] + BW / 2, xs[4] + BW / 2], [Y - 0.6, fy], color="#333", lw=1)
ax.plot([xs[4] + BW / 2, xs[0] + BW / 2], [fy, fy], color="#333", lw=1)
ax.annotate("", (xs[0] + BW / 2, Y - 0.6), (xs[0] + BW / 2, fy), arrowprops=dict(arrowstyle="-|>", lw=1, color="#333"))
ax.text((xs[0] + xs[4]) / 2 + BW / 2, fy - 1.2, "observation $s$: poses, aperture, finger forces, slip, load",
        ha="center", va="top", fontsize=6.8)
ax.annotate("", (xs[2] + BW / 2, Y - 0.6), (xs[2] + BW / 2, fy), arrowprops=dict(arrowstyle="-|>", lw=.8, color="#777"))
ax.text(xs[2] + BW / 2 + 1, fy + 3.2, "$p, \\dot p, a, \\dot a$", fontsize=6.6, color="#555")
fig.tight_layout(); fig.savefig("figs2/fig_arch.png"); plt.close()

# ---------------- gain trace
from train import safe as _safe
ag = pickle.load(open(f"runsB/{_safe('g=var,c=1')}_lr0.0003_s0.pkl", "rb"))
ev = E.GraspEnv(1, "g=var,c=1", seed=4242); obs = ev.reset()
log = {k: [] for k in ["kp", "ka", "z", "zo", "Fn", "a"]}
for t in range(E.EP_STEPS):
    a, _, _ = ag.act(obs, deterministic=True)
    kp, ka, _ = ev._gains(np.clip(a, -1, 1), commit=False)
    ev.step(a); obs = ev.obs()
    for k, v in zip(log, [kp[0], ka[0], ev.z[0], ev.zo[0], ev.Fn[0], ev.a[0]]): log[k].append(v)
tt = np.arange(E.EP_STEPS) * E.T_CTRL
fig, ax = plt.subplots(3, 1, figsize=(3.5, 3.6), sharex=True)
ax[0].plot(tt, log["kp"], color="#2a6fdb", label="$K_p$ (arm)"); ax[0].plot(tt, log["ka"], color="#e08a2b", label="$K_a$ (jaw)")
ax[0].set_yscale("log"); ax[0].set_ylabel("Stiffness\n(N/m)"); ax[0].legend(frameon=False, fontsize=7, ncol=2)
ax[1].plot(tt, np.array(log["z"]) * 100, color="#333", label="palm height"); ax[1].plot(tt, np.array(log["zo"]) * 100, color="#2a9d55", label="object lift")
ax[1].set_ylabel("Height\n(cm)"); ax[1].legend(frameon=False, fontsize=7)
ax[2].plot(tt, log["Fn"], color="#d9534f"); ax[2].axhline(E.F_SAFE, ls="--", lw=.8, color="k")
ax[2].set_ylabel("Grip force\n(N)"); ax[2].set_xlabel("Time (s)")
for a_ in ax: a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig("figs2/fig_trace.png"); plt.close()
print("done")
