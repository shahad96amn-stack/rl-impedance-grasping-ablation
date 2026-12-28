# Impedance control, learned gains and force limits in RL grasping — code and data

Code, simulation environment, per-seed results and trained policies for the manuscript
*"Impedance Control, Learned Gains and Force Limits in Reinforcement Learning for Safe Robotic Grasping:
A Controlled Ablation Study"*. Every table and figure in the manuscript can be regenerated from this repository.

Only NumPy, SciPy and Matplotlib are needed (no physics engine or deep-learning framework).

```
pip install -r requirements.txt      # numpy, scipy, matplotlib (versions used: see file)
```

## Contents

| Path | What it is |
|---|---|
| `env.py` | Planar parallel-jaw grasp-and-lift simulator (vectorized NumPy): contacts, friction, fragility, impedance law, force clamp, reward. Controller conditions are set by a string, e.g. `g=fix400,c=1` (fixed 400 N/m, clamp on), `g=var,c=0` (policy-varied gains, no clamp), `d=2` (two ignored action dims), `r=0.05` (stiffness-rate limit). |
| `ppo.py` | PPO with GAE, MLP and Adam written in NumPy (manual backprop). |
| `train.py` | `python3 train.py <condition> <seed> <steps> <lr> <outdir>` trains one policy and writes `*.pkl` and a learning curve `*_curve.json`. |
| `scripted.py` | Scripted fixed-impedance baseline. |
| `select_k.py` | Stage A: selects the fixed compliant stiffness K* on tuning seeds 100–102. |
| `pipeline.sh` | Runs everything: Stage A (K sweep), Stage B (3×2 factorial + 2 controls, seeds 0–9, lr 3e-4), Stage C (factorial at lr 1e-3, seeds 0–4). Completed runs are skipped on restart. |
| `eval2.py` | Evaluation: `main` (all conditions × 10 seeds × 6 distributions + scripted), `lr`, `sens` (7 simulator perturbations), `smooth` (test-time stiffness filters). |
| `viol_src2.py` | Contact type, phase and onset of the first force-limit violation (Table 7). |
| `clamp_activity.py` | Share of episodes in which the commanded actuator force exceeded 15 N before clamping (Section 3.1). |
| `analyze2.py` | Two-way ANOVA, planned contrasts (Welch, Mann–Whitney, Cohen's d, bootstrap CI, Holm) and Figs 2–7. |
| `figs_extra.py` | Fig 1 (control loop) and Fig 8 (episode trace). |
| `results/scripted_tuning.json` | Scripted controller tuning grid (30 settings). |
| `results2/` | All per-seed evaluation results (`eval_main.json`, `eval_lr.json`, `eval_sens.json`, `eval_smooth.json`), K tuning (`k_tuning.json`), statistics (`stats2.json`) and violation sources. |
| `runs/A`, `runs/B`, `runs/C` | Learning curves (`*_curve.json`) and training logs for every run (A: K tuning, B: factorial + controls, C: learning-rate replication). |
| `policies/policies_partNN.zip` | All 122 trained policies (`*.pkl`), split into parts; unzipping all parts in the repository root creates `runsA/`, `runsB/` and `runsC/` as expected by the evaluation scripts. |
| `figures/` | The figures as used in the manuscript. |

## Reproducing the results

```
bash pipeline.sh                 # ~3.5 h on 2 CPU cores (122 training runs of 2M steps)
python3 eval2.py main            # nominal + held-out shifts
python3 eval2.py lr
python3 eval2.py sens
python3 eval2.py smooth
python3 viol_src2.py
python3 clamp_activity.py
python3 analyze2.py              # statistics -> results2/stats2.json, figures -> figs2/
python3 figs_extra.py
```

Seeds: training 0–9, tuning 100–102, tuning-evaluation stream 5100–5102, learning curves 999, test 777–786.
To use the included policies instead of retraining, unzip every `policies/policies_partNN.zip` in the repository root (this creates `runsA/`, `runsB/`, `runsC/`) and skip `pipeline.sh`.

## Licence

MIT (see `LICENSE`).
