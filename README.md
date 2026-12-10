# Hoops — Self-Play & Generalization in 1v1 Half-Court Basketball

Course project studying self-play and generalization in a custom PettingZoo
`ParallelEnv` for 1v1 half-court basketball (NumPy, CPU). Separate categorical
PPO policies for offense and defense are compared across training regimes:
fixed scripted opponent, plain self-play, uniform opponent pool, and PFSP.
The environment, scripted policies, BC + PPO agents, the four training
regimes, round-robin and generalization evaluation, and plots are implemented
and tested.

## Environment

`HoopsEnv` (`hoops/env.py`) is a PettingZoo `ParallelEnv`; one
episode is one possession, `dt = 0.2 s`, 24 s shot clock.

| | |
|---|---|
| Agents | `offense_0`, `defense_0` (`team_size` parameter adds more) |
| Offense actions `Discrete(18)` | `0-8` move (stay + 8 dirs), `9-17` shoot: 3 release angles x 3 power levels |
| Defense actions `Discrete(11)` | `0-8` move, `9` contest (raises release noise, plants defender), `10` steal (within 1 m; failure = off balance) |
| Observation `Box(28,)` | own-index flag, both players' pos/vel, contest/recover timers, ball pos/vel, ball status one-hot, holder, shot clock, hoop vector/dist, in-three flag, nearest-defender distance (layout: `ObsLayout`) |
| Shots | `shot_model="physics"`: projectile with gravity, make if it descends through the rim radius; noise grows with distance and defensive pressure. `"probabilistic"`: closed-form make probability (fallback) |
| Rebounds | misses bounce off the rim as a loose ball; first player to reach it gets it (rim contact resets the clock to 14 s) |
| Episode end | make, steal, defensive rebound, shot-clock violation (hard cap 360 steps = truncation) |
| Reward | offense +2/+3 per make, defense the negative (zero sum); optional `open_shot_shaping` |

Baseline numbers (1000 possessions): scripted offense vs scripted defense
about 1.1 points per possession in both shot models; random offense vs
scripted defense about 0.5; ~20k env steps/s on a laptop CPU.

```python
from hoops.env import HoopsEnv
from hoops.env import SingleSideEnv
from hoops.scripted import ScriptedOffense, ScriptedDefense

env = HoopsEnv(config={"shot_model": "physics"})
obs, infos = env.reset(seed=0)
off, de = ScriptedOffense(), ScriptedDefense()
while env.agents:
    obs, rew, term, trunc, infos = env.step(
        {"offense_0": off.act(obs["offense_0"]), "defense_0": de.act(obs["defense_0"])})
print(env.outcome, env.points, env.shots)

# Single-agent Gymnasium view for PPO: learn offense vs a frozen defense.
gym_env = SingleSideEnv(HoopsEnv(), "offense", ScriptedDefense())
```

Shot calibration: `hoops.render.calibration_table()` gives
best-option make rates by distance (open / guarded / contested).

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional checks:

```bash
pytest tests/ -q
python scripts/train.py --help
python scripts/evaluate.py --help
```

## Training

Every learner uses one method: behavior cloning on scripted demos, then PPO
with an auxiliary demo loss. Regimes differ only
in the opponent: `scripted`, `self_play`, `uniform_pool`, `pfsp`. The demo-loss
weight is 0.1 for the first 3M learner steps, then annealed linearly to 0 by
4.5M (`ppo.auxiliary_*` in `configs/default.yaml`), so policies can leave the
scripted behavior.

```bash
# Full grid: 3 seeds x (scripted offense, scripted defense, self-play, uniform pool, PFSP)
# (default 1M steps per learner; the final runs use 6M)
caffeinate -i .venv/bin/python scripts/train.py --grid --jobs 8 --total-timesteps 6000000

# One run
.venv/bin/python scripts/train.py --regime pfsp --seed 0 [--total-timesteps N] [--resume]
```

Re-running the grid is always safe: finished runs are skipped, interrupted runs
continue from their last `train_state.pt` (saved every ~200k steps), and a
larger `--total-timesteps` extends finished runs in place. Each run writes to
`runs/<regime>[_<side>]/seed<N>/` (`eval.jsonl` learning curve of points per
possession vs the scripted opponent, `offense.pt` / `defense.pt`, pool
snapshots, `summary.json`); job output goes to `runs/logs/`.

## Evaluation

```bash
.venv/bin/python scripts/evaluate.py --run-dir runs --jobs 8   # ~1 min
```

Round robin: every offense (scripted bot + each run's final `offense.pt`) plays
every defense for 400 possessions. Regime scores average a policy's PPP over
trained opponents from *other* runs (partners that trained together are
excluded) and, separately, against the scripted bot. Writes to
`runs/eval/`: `regime_summary.csv`, `regime_matrix.csv`, `cells.csv`,
`behavior_{offense,defense}.csv` (PPP, FG%, 3PA rate, shot distance, shot
timing, steal rate, contest/steal action rates), `round_robin.json`, and plots
(`learning_curves.png`, `ppp_heatmap.png`, `regime_bars.png`,
`shot_charts.png`, `shot_timing.png`). `--plots-only` re-plots from the JSON.

Generalization (`scripts/evaluate.py --generalization`, ~5 min) re-runs the round robin
under conditions never seen in training: the probabilistic shot model and the
four fixed archetype matchups (`profiles: shooter/rim_protector`, etc.; profiles
are not in the observation). Results per condition go to `runs/eval_gen/<condition>/`,
with the comparison in `runs/eval_gen/generalization.{csv,png}`. Any env key can
also be overridden for a single evaluation with `evaluate.py --env-set KEY=VALUE`.

## Directory layout

```
hoops/
  env.py           Court constants, player profiles, HoopsEnv, SingleSideEnv wrapper
  render.py        Court/frame/shot-chart drawing, shot calibration
  scripted.py      Scripted offense / defense, random policy
  agents.py        Behavior cloning + categorical PPO with demo loss
  training.py      Regimes (scripted, self-play, uniform pool, PFSP), OpponentPool,
                   logging / checkpoint / seeding helpers
  evaluation.py    Possession metrics, round robin, plots
configs/
  default.yaml     Hyperparameters and seeds
scripts/
  train.py         One run, or the full grid with --grid
  evaluate.py      Round robin, or --generalization for unseen conditions
  render_episode.py  GIF of any matchup (scripted, random, or trained policies)
tests/
  test_env.py      API, physics, calibration, PPP and throughput
  test_training.py Agents, regimes, resume, evaluation
```
