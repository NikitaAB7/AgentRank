# Baseline Experiments: Scalability Suite

Scalability experiments comparing AgentRank against ranking baselines (200–1000 agents). Corresponds to **Appendix Experiment 3** in the paper.

## Quick Start

```bash
# Run full scalability suite
python run_scalability_suite.py

# Results saved to results/scalability_results.json
```

## Experimental Setup

| Parameter | Values |
|-----------|--------|
| Agents | 200, 400, 800, 1000 |
| Mallows φ | 0.1 (low noise), 0.3 (medium), 0.6 (high) |
| Iterations | 2000 per configuration |
| Seeds | 3 per configuration |

## Baselines

- **UniformAveraging** - Simple score averaging
- **OnlineElo** - Standard Elo rating with K=32
- **Copeland** - Pairwise tournament scores
- **AgentRank** - Our method (score + win-rate + PageRank fusion)

## Key Results (Paper Table A.3)

**Mean Kendall τ across φ ∈ {0.1, 0.3, 0.6}:**

| Agents | UniformAvg | AgentRank | OnlineElo | Copeland |
|--------|------------|-----------|-----------|----------|
| 200    | 0.962      | 0.913     | 0.900     | 0.869    |
| 400    | 0.944      | 0.910     | 0.861     | 0.809    |
| 800    | 0.918      | 0.896     | 0.819     | 0.767    |
| 1000   | 0.906      | 0.888     | 0.805     | 0.746    |

## Directory Structure

```
baseline_experiments/
├── baselines/          # 10+ ranking method implementations
├── synthetic/          # Mallows & Plackett-Luce data generators
├── metrics/            # Kendall tau, GRE/AGRE, top-k accuracy
├── tournament/         # α-Rank & BTL experiments
└── results/
    └── scalability_results.json
```
