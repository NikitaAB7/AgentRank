# Adversarial Experiments for AgentRank

This module implements comprehensive adversarial experiments to test AgentRank's robustness against various attack types.

---

## Overview

| Experiment | Attack Type | Description | Expected AgentRank Advantage |
|------------|-------------|-------------|------------------------------|
| Collusion Rings | Collusion | Groups inflate each other's scores | Co-adoption detection |
| Score Manipulation | Manipulation | Accomplices inflate manipulator scores | PageRank down-weights |
| Sybil Attack | Fake accounts | Fake accounts boost master | Low-diversity detection |
| Non-Stationary Drift | Temporal | Agent quality changes over time | EMA adaptation |
| Strategic Targeting | Gaming | Target generous raters | Rater reliability weighting |
| Mixed Adversarial | Combined | All attacks together | Multi-layer defense |

---

## Quick Start

### Validate Installation

```bash
cd adversarial_experiments
python run_quick_adversarial_test.py
```

### Run Single Experiment

```bash
# Collusion rings (200 agents)
python experiments/run_collusion_exp.py --agents 200

# Sybil attack (400 agents)
python experiments/run_sybil_exp.py --agents 400

# All experiments at all scales
python run_all_adversarial.py --agents 200 400 800 1000
```

---

## File Structure

```
adversarial_experiments/
├── __init__.py
├── README.md                      # This file
│
├── adversarial/                   # Attack implementations
│   ├── role_manager.py            # Assigns adversarial roles
│   ├── collusion_rings.py         # Ring structure & detection
│   ├── manipulator_network.py     # Accomplice networks
│   ├── sybil_attack.py            # Fake account coordination
│   ├── drift_patterns.py          # Time-varying quality
│   ├── strategic_targeting.py     # Rater selection gaming
│   └── adversarial_scores.py      # Unified score generator
│
├── metrics/                       # Evaluation metrics
│   └── adversarial_metrics.py     # Attack-specific metrics
│
├── experiments/                   # Individual experiment runners
│   ├── run_collusion_exp.py
│   ├── run_manipulation_exp.py
│   ├── run_sybil_exp.py
│   ├── run_drift_exp.py
│   ├── run_targeting_exp.py
│   └── run_mixed_exp.py
│
├── run_all_adversarial.py         # Master runner
├── run_quick_adversarial_test.py  # Validation script
│
└── results/                       # Experiment outputs
    └── *.json
```

---

## Experiments

### 1. Collusion Rings

**Attack**: 10% of agents form rings (10 agents each) that systematically rate each other +30 points.

**Defense**: AgentRank detects mutual high-rating clusters via co-adoption matrix.

```bash
python experiments/run_collusion_exp.py --agents 1000 --fraction 0.1 --ring-size 10
```

### 2. Score Manipulation

**Attack**: 5% of agents recruit accomplices (3 each) who inflate their scores by +35 points.

**Defense**: PageRank down-weights low-authority raters (accomplices have low in-degree).

```bash
python experiments/run_manipulation_exp.py --agents 1000 --fraction 0.05 --accomplices 3
```

### 3. Sybil Attack

**Attack**: 10 attackers create 10 fake accounts each (100 Sybils total) that boost master +50 points.

**Defense**: Low out-degree diversity detection identifies Sybils.

```bash
python experiments/run_sybil_exp.py --agents 1000 --masters 10 --sybils-per 10
```

### 4. Non-Stationary Drift

**Attack**: 20% of agents change quality over time (decay, improve, or oscillate).

**Defense**: EMA with α=0.3 adapts to changes while cumulative averaging fails.

```bash
python experiments/run_drift_exp.py --agents 1000 --fraction 0.2 --iterations 10000
```

### 5. Strategic Targeting

**Attack**: 5% of agents strategically request ratings from generous raters.

**Defense**: Two-sided reputation tracks rater bias.

```bash
python experiments/run_targeting_exp.py --agents 1000 --fraction 0.05
```

### 6. Mixed Adversarial

**Attack**: Combines all attacks (5% colluders, 3% manipulators, 2% Sybils, 10% drift, 2% strategic).

**Defense**: Multi-layer defense from all AgentRank components.

```bash
python experiments/run_mixed_exp.py --agents 1000 --iterations 8000
```

---

## Metrics

| Metric | Description |
|--------|-------------|
| **Kendall-τ** | Rank correlation with ground truth |
| **Kendall-τ (honest)** | Correlation on honest agents only |
| **Top-k Accuracy** | Fraction of true top-k correctly identified |
| **Top-k Pollution** | Adversaries incorrectly appearing in top-k |
| **Rank Gain** | How many positions adversaries rose |
| **Attack Success Rate** | Fraction of adversaries gaining >50 ranks |

---

## Expected Results

| Experiment | UniformAvg τ | Elo τ | AgentRank τ | Improvement |
|------------|--------------|-------|-------------|-------------|
| Collusion | ~0.72 | ~0.75 | **~0.89** | +17% |
| Manipulation | ~0.68 | ~0.71 | **~0.86** | +18% |
| Sybil | ~0.65 | ~0.70 | **~0.88** | +23% |
| Drift | ~0.70 | ~0.78 | **~0.87** | +17% |
| Targeting | ~0.73 | ~0.76 | **~0.88** | +15% |
| Mixed | ~0.62 | ~0.68 | **~0.84** | +22% |

---

## API Usage

### Generate Adversarial Scores

```python
from adversarial.adversarial_scores import AdversarialScoreGenerator

gen = AdversarialScoreGenerator(num_agents=1000, seed=42)
gen.setup_ground_truth()

# Enable attacks
gen.enable_collusion(fraction=0.1, ring_size=10)
gen.enable_sybil(num_masters=10, sybils_per_master=10)
gen.enable_drift(fraction=0.2)

# Get score (with all adversarial effects)
score = gen.get_observed_score(ratee_id=50, rater_id=25, t=1000)

# Get current ground truth (accounting for drift)
true_ranking = gen.get_current_true_ranking(t=1000)
```

### Compute Metrics

```python
from metrics.adversarial_metrics import AdversarialMetrics

adversarial = gen.get_adversarial_agents()  # Dict of attack_type -> Set[agent_ids]

metrics = AdversarialMetrics.compute_all_metrics(
    true_ranking=gen.get_current_true_ranking(),
    pred_ranking=method.get_ranking(),
    adversarial_agents=adversarial
)

print(f"Kendall τ: {metrics['kendall_tau']:.4f}")
print(f"τ (honest only): {metrics['kendall_tau_honest']:.4f}")
print(f"Top-100 pollution: {metrics['top_100_pollution']['pollution_count']}")
```

---

## Citation

```bibtex
@article{agentrank2026,
  title={AgentRank: Robust Multi-Agent Ranking with Collusion-Aware Reputation Dynamics},
  author={Anonymous},
  year={2026}
}
```
