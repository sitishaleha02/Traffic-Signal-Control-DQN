# Traffic-Signal-Control-DQN
Deep Q-Network for adaptive traffic signal control with policy analysis and sensor-failure experiments.

## Reproducing the Experiments
This repository contains the Python implementation of the synthetic traffic signal control experiments described in the accompanying research paper.

### 1. Requirements
Python 3 with the following libraries:
- NumPy
- pandas
- Matplotlib
- PyTorch

Install the dependencies:
    pip install numpy pandas matplotlib torch
    
Run all commands from the repository root directory.

### 2. Environment and Controller Validation
    python test_env.py
    python test_baselines.py
    python test_dqn_agent.py

These scripts validate the traffic environment,
baseline controllers, and DQN implementation.

### 3. DQN Training
Three independently trained models use seeds 42, 43, and 44, with 300 training episodes per model.

    python train.py --episodes 300 --seed 42
    python train.py --episodes 300 --seed 43
    python train.py --episodes 300 --seed 44

Pretrained model checkpoints are included in the checkpoints/ directory, so retraining is optional. Retraining will overwrite the corresponding checkpoints.

### 4. Controller Performance Comparison
To reproduce the main controller comparison and supplementary sensor-failure results:

    python compare_synthetic_controllers.py

The reported comparison uses:
- Fixed-Time green duration: 8 steps (40 seconds)
- Queue-Based threshold: 2 vehicles
- Minimum green duration: 3 steps (15 seconds)
- Evaluation seeds: 1000-1049
- Four synthetic traffic scenarios

Note: The older evaluate.py and evaluate_multiseed.py scripts use a different baseline configuration (30 seconds and threshold 3). 

### 5. DQN Policy Analysis
Run these scripts to reproduce the four policy analyses:

    python analysis_rl/analyze_training_stability.py
    python analysis_rl/analyze_q_values.py
    python analysis_rl/analyze_feature_sensitivity.py
    python analysis_rl/analyze_decision_behavior.py

The Q-value analysis must run before the feature sensitivity and decision-behavior analyses.

These analyses examine training-seed stability, Q-value preferences, state-feature sensitivity, and signal-switching behavior.

### 6. Supplementary Sensor-Failure Experiments
    python evaluate_synthetic_sensor_failures.py

The required pretrained Ridge estimators are included in checkpoints/.

### 7. Experimental Results
The repository includes saved experimental outputs in results/ and analysis_rl/results/.
Re-running scripts may overwrite existing results. Make a copy of these directories before reproduction.
All experiments reported in the paper use the synthetic traffic environment, not the Sathorn dataset provided.


## Acknowledgments
ChatGPT (OpenAI) was used as an AI-assisted tool during the development of this project, including discussions of reinforcement learning concepts, code implementation and debugging, experimental analysis, and documentation. The project author was responsible for reviewing and validating the implementation, conducting experiments, interpreting the results, and preparing the final research paper.
