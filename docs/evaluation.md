# Evaluation Notes

The copied evaluation summary compares fixed learned policies against a decision-time planner in three environment modes.

Historical summary from the original public-safe eval text:

| Mode | PPO | DQN | TreeQuest-style AB-MCTS |
|---|---:|---:|---:|
| Normal | 711.8 +/- 38.6 | 214.8 +/- 24.9 | 927.0 +/- 44.1 |
| Whirlpool | 498.8 +/- 91.7 | 116.9 +/- 26.1 | 719.9 +/- 125.8 |
| Current | -4.6 +/- 5.1 | 6.3 +/- 9.0 | 589.4 +/- 31.8 |

Those values were produced with global sensing and a planner that directly
uses the simulator and environment state, so they are retained only as
historical output and are not evidence of a fair planner-versus-RL comparison.
Before publishing a replacement, define a common sensing protocol, retrain the
policies if that protocol changes, and report compute and model access.

The regeneration command is:

```bash
uv run --extra eval python scripts/eval_treequest.py \
  --episodes 20 --steps 10000 --workers 8
```

For a quick dependency and checkpoint smoke test:

```bash
uv run --extra eval python scripts/eval_treequest.py \
  --episodes 1 --steps 200 --workers 1 --save-trajectories 0 \
  --out-dir /tmp/sakanaenv_eval_smoke
```

Interpretation:

- PPO and DQN use saved training checkpoints from `assets/weights/`.
- PPO uses the saved VecNormalize observation statistics.
- DQN uses the same 16-action discretization table used during training.
- The planner spends compute at decision time over short action sequences.
- Planner proposals and surrogate rollouts use a known environment model;
  PPO and DQN are model-free checkpoint policies.
- Scores are cumulative per-fish environment reward over the shared competitive rollout.

Caveats:

- This is not equal-compute RL benchmarking.
- This is not equal-model-access benchmarking and should not be described as a
  head-to-head algorithm ranking.
- Algorithms occupy fixed fish indices in one competitive rollout. Food ties
  are resolved toward the lowest fish index, so score also contains role,
  interaction, and tie-priority effects. A fair comparison needs role rotation
  or separate matched rollouts.
- This is not a trained multi-agent PPO baseline.
- The planner includes heuristic proposal structure; do not describe it as pure random search.
- At most, the historical table suggests that the planner's score was less
  affected by those perturbations in this setup. The confounds above prevent
  attributing that difference to decision-time adaptation.
- The full run is expensive because the planner spends compute at every decision step. Use the smoke test for dependency checks; use the full command only when regenerating the reported table.
