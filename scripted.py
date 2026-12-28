"""Baseline B: scripted grasp with fixed Cartesian impedance (no learning).
Phases: approach above estimate -> descend -> close (aperture target below
estimated half-width by `squeeze`) -> lift. Uses the same noisy estimates."""
import numpy as np
import env as E


def run_scripted(n, k, squeeze, seed=0, dist="train", clamp=True):
    ev = E.GraspEnv(n, "pos", seed=seed, dist=dist)
    ev.reset()
    for t in range(E.EP_STEPS):
        gx, gz = ev._grasp_target()
        ph1 = t < 40; ph2 = (t >= 40) & (t < 70); ph3 = (t >= 70) & (t < 90)
        tx = gx
        tz = np.where(ph1, gz + 0.03, np.where(ph2 | ph3, gz, gz + 0.12))
        open_a = np.minimum(ev.b_est / 2 + 0.015, E.A_MAX)
        ta = np.where(ph1 | ph2, open_a, np.clip(ev.b_est / 2 - squeeze, 0, None))
        # rate-limit like the policy interface
        ev.tx = np.clip(tx, ev.tx - 0.01, ev.tx + 0.01)
        ev.tz = np.clip(tz, ev.tz - 0.01, ev.tz + 0.01)
        ev.ta = ta
        ev.physics(np.full(n, k), np.full(n, k), clamp)
        ev.t += 1
        ev.hold = np.where(ev.zo > 0.06, ev.hold + 1, 0)
    success = (ev.hold >= 25) & ~ev.broken
    return dict(success=success, broken=ev.broken, peak=ev.peak_all,
                peak_obj=ev.peak_obj, viol=ev.peak_all > E.F_SAFE)


if __name__ == "__main__":
    for k in [200, 400, 800, 1500, 3000]:
        for sq in [0.002, 0.005, 0.01, 0.02]:
            r = run_scripted(500, k, sq)
            print(f"K={k:5d} sq={sq:.3f} succ={r['success'].mean():.3f} "
                  f"broken={r['broken'].mean():.3f} viol={r['viol'].mean():.3f} "
                  f"peak={r['peak'].mean():.2f}")
