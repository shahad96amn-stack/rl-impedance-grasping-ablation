"""Planar parallel-jaw grasp-and-lift simulator (vectorized, NumPy).

Vertical x-z plane. A gripper body (mass MG) carries two coupled fingers whose
half-aperture `a` is actuated. The rigid box object (width b, height H, mass m,
finger friction mu, fragility limit F_break) rests on a table at z=0.
Contacts are penalty spring-dampers; finger-object friction is resolved
implicitly (static/kinetic Coulomb with limit mu*(N_L+N_R)).

Controller modes
----------------
'hybrid'     : policy -> target displacement, target aperture, stiffness scales
               (variable impedance) ; actuator force clamped to F_SAFE.
'hybrid_noclamp' : as hybrid without the clamp (ablation).
'fixedimp_rl': policy -> target displacement, target aperture ; fixed mid gains ;
               clamp on (ablation: learning motion only).
'pos'        : policy -> target displacement, target aperture ; stiff PD
               position control, no clamp, actuator saturation only (Baseline A).
Scripted fixed-impedance controllers (Baseline B) use the same low-level path.
"""
import numpy as np

G = 9.81
DT = 0.002          # physics step [s]
SUB = 10            # physics steps per control step -> 50 Hz control
T_CTRL = SUB * DT
EP_STEPS = 150      # 3.0 s episodes
MG = 1.0            # gripper body mass [kg]
MF = 0.1            # effective finger (jaw) mass [kg]
LF = 0.06           # finger length [m]
WF = 0.01           # finger thickness [m]
H = 0.05            # object height [m]
A_MAX = 0.06        # max half-aperture [m]
KC, CC = 1500.0, 8.0    # finger/object contact stiffness, damping
KT, CT = 5000.0, 40.0   # fingertip/table contact
MU_TABLE = 0.5
F_SAFE = 15.0       # actuator/contact safety limit [N]
F_ACT_MAX = 100.0   # physical actuator saturation [N]
LIFT_Z = 0.08       # success height of object bottom [m]
Z0 = 0.16           # initial palm height
W_FORCE = 0.1       # reward weight per newton above F_SAFE

K_POS = 3000.0      # stiff position control gains
K_MIN, K_MAX = 100.0, 3000.0   # variable-impedance range (arm); aperture same
K_MID = 800.0       # fixed gain for fixedimp_rl ablation


def sample_objects(rng, n, dist="train"):
    d = dict(
        train=dict(b=(0.04, 0.08), m=(0.1, 0.6), mu=(0.5, 1.0), fb=(12.0, 30.0), xo=0.03, sp=0.004, sb=0.002),
        size=dict(b=(0.08, 0.10), m=(0.1, 0.6), mu=(0.5, 1.0), fb=(12.0, 30.0), xo=0.03, sp=0.004, sb=0.002),
        mass=dict(b=(0.04, 0.08), m=(0.6, 0.9), mu=(0.5, 1.0), fb=(12.0, 30.0), xo=0.03, sp=0.004, sb=0.002),
        friction=dict(b=(0.04, 0.08), m=(0.1, 0.6), mu=(0.3, 0.5), fb=(12.0, 30.0), xo=0.03, sp=0.004, sb=0.002),
        fragile=dict(b=(0.04, 0.08), m=(0.1, 0.6), mu=(0.5, 1.0), fb=(6.0, 12.0), xo=0.03, sp=0.004, sb=0.002),
        noise=dict(b=(0.04, 0.08), m=(0.1, 0.6), mu=(0.5, 1.0), fb=(12.0, 30.0), xo=0.03, sp=0.010, sb=0.005),
    )[dist]
    u = lambda r: rng.uniform(r[0], r[1], n)
    return dict(b=u(d["b"]), m=u(d["m"]), mu=u(d["mu"]), fb=u(d["fb"]),
                xo=rng.uniform(-d["xo"], d["xo"], n),
                ex=rng.normal(0, d["sp"], n), eb=rng.normal(0, d["sb"], n))


class GraspEnv:
    OBS_DIM = 16

    # legacy names -> factor configuration
    ALIASES = {"hybrid": "g=var,c=1", "hybrid_noclamp": "g=var,c=0",
               "fixedimp_rl": "g=fix800,c=1", "pos": "g=fix3000,c=0"}

    def __init__(self, n, mode, seed=0, dist="train"):
        self.n, self.mode, self.dist = n, mode, dist
        self.rng = np.random.default_rng(seed)
        cfg = dict(kv.split("=") for kv in self.ALIASES.get(mode, mode).split(","))
        g = cfg["g"]
        self.variable = g == "var"
        self.k_fixed = None if self.variable else float(g[3:])
        self.clamp = cfg.get("c", "1") == "1"
        self.dummy = int(cfg.get("d", 0))            # extra, ignored action dims (dimensionality control)
        self.rate = float(cfg.get("r", 0))           # max |d log10 K| per control step (0 = unlimited)
        self.smooth = 1.0                            # test-time low-pass on log10 K (1 = off)
        self.act_dim = (5 if self.variable else 3) + self.dummy

    # ------------------------------------------------------------------ reset
    def reset(self, idx=None):
        if idx is None:
            idx = np.arange(self.n)
            n = self.n
            z = lambda: np.zeros(n)
            self.x, self.z, self.vx, self.vz = z(), z(), z(), z()
            self.a, self.va = z(), z()
            self.xo, self.zo, self.vxo, self.vzo = z(), z(), z(), z()
            self.b, self.m, self.mu, self.fb = z(), z(), z(), z()
            self.bx_est, self.b_est = z(), z()
            self.t = np.zeros(n, int)
            self.peak_obj, self.peak_all = z(), z()
            self.hold = np.zeros(n, int)
            self.got_contact = np.zeros(n, bool)
            self.broken = np.zeros(n, bool)
            self.tx, self.tz, self.ta = z(), z(), z()
            self.Fn, self.Fload, self.slip = z(), z(), z()
            self.prev_dist, self.prev_lift = z(), z()
        k = len(idx)
        o = sample_objects(self.rng, k, self.dist)
        self.b[idx], self.m[idx], self.mu[idx], self.fb[idx] = o["b"], o["m"], o["mu"], o["fb"]
        self.xo[idx] = o["xo"]; self.zo[idx] = 0; self.vxo[idx] = 0; self.vzo[idx] = 0
        self.bx_est[idx] = o["xo"] + o["ex"]; self.b_est[idx] = o["b"] + o["eb"]
        self.x[idx] = self.rng.uniform(-0.02, 0.02, k); self.z[idx] = Z0
        self.vx[idx] = 0; self.vz[idx] = 0; self.a[idx] = A_MAX; self.va[idx] = 0
        self.tx[idx] = self.x[idx]; self.tz[idx] = self.z[idx]; self.ta[idx] = A_MAX
        self.t[idx] = 0; self.peak_obj[idx] = 0; self.peak_all[idx] = 0
        self.hold[idx] = 0; self.broken[idx] = False; self.got_contact[idx] = False
        self.Fn[idx] = 0; self.Fload[idx] = 0; self.slip[idx] = 0
        self.prev_dist[idx] = self._dist()[idx]; self.prev_lift[idx] = 0
        if not hasattr(self, "logk"):
            self.logk = np.full((self.n, 2), 0.5 * (np.log10(K_MIN) + np.log10(K_MAX)))
        self.logk[idx] = 0.5 * (np.log10(K_MIN) + np.log10(K_MAX))
        return self.obs()

    def _grasp_target(self):
        return self.bx_est, LF + 0.012   # palm height putting fingertips 12 mm above table

    def _dist(self):
        gx, gz = self._grasp_target()
        return np.sqrt((self.x - gx) ** 2 + (self.z - gz) ** 2)

    def obs(self):
        gx, gz = self._grasp_target()
        return np.stack([
            (self.x - gx) * 20, (self.z - gz) * 10, self.vx, self.vz,
            self.a * 20, self.va, (self.a - self.b_est / 2) * 50, self.b_est * 20,
            self.Fn / 10, self.Fload / 5, np.clip(self.slip, -1, 1),
            (self.zo) * 10, self.vzo, (self.xo - self.x) * 20 * (self.zo > 0.002),
            self.t / EP_STEPS, (self.Fn > 0.5).astype(float)], 1)

    # ------------------------------------------------------------- low level
    def _gains(self, act, commit=True):
        n = self.n
        if self.variable:
            s = np.clip(act[:, 3:5], -1, 1)
            lk = np.log10(K_MIN) + (s + 1) / 2 * (np.log10(K_MAX) - np.log10(K_MIN))
            if self.rate > 0:
                lk = np.clip(lk, self.logk - self.rate, self.logk + self.rate)
            if self.smooth < 1.0:
                lk = self.logk + self.smooth * (lk - self.logk)
            if commit:
                self.logk = lk
            k = 10 ** lk
            return k[:, 0], k[:, 1], self.clamp
        return np.full(n, self.k_fixed), np.full(n, self.k_fixed), self.clamp

    def set_targets(self, act):
        act = np.clip(act, -1, 1)
        self.tx = np.clip(self.tx + 0.01 * act[:, 0], self.x - 0.03, self.x + 0.03)
        self.tz = np.clip(self.tz + 0.01 * act[:, 1], -0.02, 0.25)
        self.tz = np.clip(self.tz, self.z - 0.03, self.z + 0.03)
        self.ta = (act[:, 2] + 1) / 2 * A_MAX

    def physics(self, kp, ka, clamp, f_lim=F_SAFE):
        dp = 2 * np.sqrt(kp * MG)          # critically damped
        da = 2 * np.sqrt(ka * MF)
        lim = f_lim if clamp else F_ACT_MAX
        for _ in range(SUB):
            # impedance law (Eq. 1) with gravity compensation of the gripper
            fx = kp * (self.tx - self.x) - dp * self.vx
            fz = kp * (self.tz - self.z) - dp * self.vz
            fa = ka * (self.ta - self.a) - da * self.va       # opening force
            fm = np.sqrt(fx ** 2 + fz ** 2) + 1e-9
            if hasattr(self, "cmd_over"):
                self.cmd_over |= (fm > F_SAFE) | (np.abs(fa) > F_SAFE)
            sc = np.minimum(1.0, lim / fm)                      # Eq. 2 clamp
            fx, fz = fx * sc, fz * sc
            fa = np.clip(fa, -lim, F_ACT_MAX if not clamp else lim)

            # contacts --------------------------------------------------
            tip = self.z - LF
            top = self.zo + H
            vert_ov = np.clip(top - tip, 0, None) * (tip > self.zo - 0.005)
            oL, oR = self.xo - self.b / 2, self.xo + self.b / 2
            lf_in, rf_in = self.x - self.a, self.x + self.a     # inner faces
            # left finger occupies [lf_in-WF, lf_in]; right [rf_in, rf_in+WF]
            hovL = np.minimum(lf_in, oR) - np.maximum(lf_in - WF, oL)
            hovR = np.minimum(rf_in + WF, oR) - np.maximum(rf_in, oL)
            dL = lf_in - oL; dR = oR - rf_in
            touchL = (hovL > 0) & (vert_ov > 0)
            touchR = (hovR > 0) & (vert_ov > 0)
            sideL = touchL & (dL <= vert_ov + 1e-9) & (dL > 0)
            sideR = touchR & (dR <= vert_ov + 1e-9) & (dR > 0)
            topL = touchL & ~sideL
            topR = touchR & ~sideR
            rvx = self.vx - self.vxo
            NL = np.where(sideL, np.clip(KC * dL + CC * (rvx - self.va), 0, None), 0)
            NR = np.where(sideR, np.clip(KC * dR - CC * (rvx + self.va), 0, None), 0)
            rvz = self.vz - self.vzo
            NT = (topL | topR) * np.clip(KC * vert_ov - CC * rvz, 0, None) * (topL.astype(float) + topR)
            # fingertip / table
            pen_t = np.clip(-tip, 0, None)
            NTab = np.where(pen_t > 0, np.clip(KT * pen_t - CT * self.vz, 0, None), 0) * 2

            # object horizontal
            fxo = NL - NR
            on_tab = self.zo <= 1e-6
            nt = np.where(on_tab, self.m * G + NT, 0.0)
            stuck = on_tab & (np.abs(fxo) <= MU_TABLE * nt) & (np.abs(self.vxo) < 1e-3)
            fxo = np.where(on_tab & ~stuck, fxo - MU_TABLE * nt * np.sign(self.vxo + 1e-12 * fxo), fxo)
            self.vxo = np.where(stuck, 0.0, self.vxo + DT * fxo / self.m)
            self.xo = self.xo + DT * self.vxo

            # friction between fingers and object (implicit)
            Ns = NL + NR
            two = (NL > 0) & (NR > 0)
            fmax = self.mu * Ns * two
            vgz_next = self.vz + DT * (fz + (-NTab + NT)) / MG
            f_req = self.m * ((vgz_next - self.vzo) / DT + G) + NT
            fr = np.clip(f_req, -fmax, fmax)
            az = (fr - NT) / self.m - G
            vzo = self.vzo + DT * az
            lifted = ~on_tab | (vzo > 0)
            self.vzo = np.where(lifted, vzo, 0.0)
            self.zo = self.zo + DT * self.vzo
            neg = self.zo < 0
            self.zo = np.where(neg, 0.0, self.zo); self.vzo = np.where(neg, 0.0, self.vzo)
            fr_eff = np.where(lifted | neg, fr, np.minimum(fr, self.m * G + NT))

            # gripper body + jaw
            self.vx += DT * (fx + NR - NL) / MG
            self.vz += DT * (fz + NTab - NT - fr_eff) / MG
            self.x += DT * self.vx; self.z += DT * self.vz
            self.va += DT * (fa + NL + NR) / MF
            self.a += DT * self.va
            hit = self.a < 0.0
            self.a = np.clip(self.a, 0.0, A_MAX)
            self.va = np.where(hit | (self.a >= A_MAX), 0.0, self.va)

            fobj = np.maximum(np.maximum(NL, NR), NT)
            self.peak_obj = np.maximum(self.peak_obj, fobj)
            self.peak_all = np.maximum(self.peak_all, np.maximum(fobj, NTab / 2))
            self.broken |= fobj > self.fb
            if hasattr(self, "vsrc"):
                src = np.where(np.maximum(NL, NR) > F_SAFE, 1, np.where(NT > F_SAFE, 2, np.where(NTab / 2 > F_SAFE, 3, 0)))
                new = (self.vsrc == 0) & (src > 0)
                self.vsrc = np.where(new, src, self.vsrc)
                self.vt = np.where(new, self.t, self.vt)
                self.vlift = np.where(new, self.zo > 0.005, self.vlift)
        self.Fn = 0.5 * (NL + NR)
        self.Fload = fr_eff
        self.slip = (self.vzo - self.vz) * 10 * two

    # ---------------------------------------------------------------- step
    def step(self, act):
        self.set_targets(act)
        kp, ka, clamp = self._gains(act)
        pk_before = self.peak_all.copy()
        self.physics(kp, ka, clamp)
        self.t += 1
        lifted = self.zo > 0.06
        self.hold = np.where(lifted, self.hold + 1, 0)
        # reward ------------------------------------------------------
        d = self._dist()
        lift = np.clip(self.zo, 0, LIFT_Z + 0.02)
        two = (self.Fn > 0.5)
        # approach shaping only before first two-finger contact (prevents drop/re-approach exploitation)
        r = 20.0 * (self.prev_dist - d) * ~self.got_contact
        r += 50.0 * (lift - self.prev_lift)
        first = two & (d < 0.02) & ~self.got_contact
        self.got_contact |= first
        r += 1.0 * first                                 # one-time contact bonus
        over = np.clip(self.peak_all - np.maximum(pk_before, F_SAFE), 0, None)
        r -= W_FORCE * over                              # newly exceeded force above F_safe [N]
        self.prev_dist, self.prev_lift = d, lift
        done = self.t >= EP_STEPS
        success = done & (self.hold >= 25) & ~self.broken
        r += 10.0 * success - 2.0 * (done & self.broken)
        info = dict(done=done, success=success, broken=self.broken.copy(),
                    peak=self.peak_all.copy(), peak_obj=self.peak_obj.copy(),
                    viol=self.peak_all > F_SAFE)
        return r, info
