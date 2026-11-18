# Hoops — Self-Play & Generalization in 1v1 Half-Court Basketball

Course project studying self-play and generalization in a custom PettingZoo
`ParallelEnv` for 1v1 half-court basketball (NumPy, CPU). Separate categorical
PPO policies for offense and defense are compared across training regimes:
fixed scripted opponent, plain self-play, uniform opponent pool, and PFSP.
This repository currently ships **structure only** (signatures, docstrings,
constants, and stubs); implementations are left as `NotImplementedError`.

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

## Directory layout

```
hoops/
  env/           Court constants, player profiles, HoopsEnv, rendering
  policies/      Scripted offense / defense
  wrappers/      SingleSideEnv (one learner side + frozen opponent)
  agents/        Categorical PPO + behavior cloning stubs
  training/      Regimes (scripted, self-play, uniform pool, PFSP) + OpponentPool
  eval/          Round-robin, metrics, plots
  utils/         Logging, checkpoints, seeding
configs/         default.yaml hyperparameters and seeds
scripts/         train.py / evaluate.py CLI entry points
notebooks/       Env checks, baseline training, results (headers only)
tests/           API and calibration test stubs (pytest.skip)
```
