# Recovered ORIGINAL project files for Appendix B

Source: Traffic_Light_RL.zip uploaded by the author on 2026-12-05.
Every included .py, .csv, .pt, and .npz is copied BYTE-FOR-BYTE, unchanged, from that ZIP.
This is a curated, reproducibility-oriented selection, not a new implementation.

Open this archive at the project root and keep all relative paths unchanged.
Dependencies: Python, numpy, pandas, matplotlib, PyTorch (and any extra packages required by individual scripts).

## Appendix B mapping

B.1 Traffic Environment: traffic_env.py; test_env.py; plot_mdp_validation2.py
B.2 Baseline Controllers: baselines.py; test_baselines.py
B.3 DQN Implementation and Training: dqn_agent.py; train.py; test_dqn_agent.py
B.4 Evaluation and Policy Analysis:
  evaluate.py, evaluate_multiseed.py
  analysis_rl/analyze_training_stability.py
  analysis_rl/analyze_q_values.py
  analysis_rl/plot_qvalue_clean.py
  analysis_rl/analyze_feature_sensitivity.py
  analysis_rl/analyze_decision_behavior.py
B.5 Sensor-Failure Implementation:
  queue_estimator.py; adaptive_queue_estimator.py; ew_sensor_estimator.py
  bidirectional_estimator.py; train_synthetic_ew_ridge.py
  evaluate_synthetic_sensor_failures.py; compare_synthetic_controllers.py

## Execution/reproduction order (from project root)

  python test_env.py
  python test_baselines.py
  python test_dqn_agent.py
  # The included three pretrained checkpoints avoid retraining.
  python evaluate_multiseed.py
  python analysis_rl/analyze_training_stability.py
  python analysis_rl/analyze_q_values.py
  python analysis_rl/plot_qvalue_clean.py
  python analysis_rl/analyze_feature_sensitivity.py
  python analysis_rl/analyze_decision_behavior.py
  # The included pre-trained Ridge .npz files avoid retraining estimators.
  python evaluate_synthetic_sensor_failures.py
  python compare_synthetic_controllers.py

Running analysis scripts can overwrite included CSV results and images. Copy the directory before re-running.
Some analysis scripts require the upstream CSVs in analysis_rl/results.

## IMPORTANT: two distinct baseline configurations in ORIGINAL code

  baselines.py, evaluate.py, evaluate_multiseed.py:
  - Fixed-Time: 6 green steps (30 s)
  - Queue-Based: threshold 3 vehicles
  - results/multiseed_evaluation.csv: Queue-Based mean 16,738.575 vehicle-s;
    DQN mean 13,887.483 vehicle-s (600 records).

  compare_synthetic_controllers.py:
  - Fixed-Time: 8 green steps (40 s)
  - Queue-Based: threshold 2 vehicles
  - Normal mean: Fixed-Time 36,419.625, Queue-Based 17,391.675,
    Hybrid DQN 13,887.483 vehicle-s.

The latest manuscript reports 36,420 / 17,392 / 13,887 yet describes the
6-step/3-vehicle baseline configuration. This must be reconciled BEFORE
submission: the reported numbers correspond to the 8-step/2-vehicle code.
No experiments or numbers were changed here.

There is also a smaller training-schedule mismatch: train.py uses
  epsilon = max(0.05, 1.0 - 0.95 * episode / max(1, num_episodes - 1))
so for 300 episodes the denominator is 299, not 300 as in the PDF.

All files here are copied as provided; no execution or regeneration of final
experimental outputs is claimed. Existing CSVs and pretrained model weights
are included as supplied, not independently validated from scratch.

## Reconstructing complete project

Use the original /mnt/data/Traffic_Light_RL.zip as your full archive.
This curated ZIP excludes Sathorn, exploratory/ablation experiments, images,
and unrelated outputs for Appendix B focus.
