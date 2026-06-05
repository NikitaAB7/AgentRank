# AgentRank: Robust Multi-Agent Ranking with Collusion-Aware Reputation Dynamics

Code repository for the NeurIPS 2025 paper. AgentRank combines direct score aggregation (85%), opponent-adjusted win-rates (12%), and PageRank smoothing (3%) to achieve robust agent ranking under adversarial manipulation.

## 📚 Documentation

- **[STRUCTURE.md](STRUCTURE.md)** - Complete experiment→file mapping and data flow
- **[EXPERIMENTS.md](EXPERIMENTS.md)** - Quick reference for running experiments
- **[baseline_experiments/README.md](baseline_experiments/README.md)** - Scalability suite details

## Repository Structure

```
AgentRank/
├── evaluation/              # Core AgentRank algorithm
│   ├── agentrank_v2.py     # Main implementation
│   └── pagerank_baseline.py
├── experiments/             # Main paper experiments (Exp 1-6)
│   ├── run_agentrank_v2_comparison.py         # Exp 1: Custom benchmark
│   ├── run_comprehensive_v2_experiments.py    # Exp 2,3,5: Adversarial
│   ├── run_convergence_simulation.py          # Exp 4: Convergence
│   ├── run_llm_panel_experiment.py            # Exp 6: LLM panel + Sybil
│   ├── run_chatbot_arena.py                   # App Exp 11: Arena data
│   ├── run_chatbot_arena_adversarial.py       # App Exp 12: Arena + attacks
│   ├── run_mt_bench.py                        # App Exp 13: MT-Bench
│   ├── run_natural_robustness.py              # App Exp 1: Behavioral change
│   └── run_peer_rating_adversarial.py         # App Exp 2,4,9: Peer rating
├── baseline_experiments/    # Scalability suite (App Exp 3)
│   ├── run_scalability_suite.py
│   ├── baselines/          # 10+ baseline methods
│   ├── synthetic/          # Mallows, Plackett-Luce models
│   ├── metrics/            # Kendall tau, GRE, AGRE, top-k
│   └── results/
│       └── scalability_results.json          # App Exp 3 output
├── results/                # Experiment outputs (organized)
│   ├── main_experiments/
│   │   └── results_10tasks_5sybil.txt        # Exp 6 output
│   ├── appendix_experiments/
│   └── plots/
│       └── convergence_plot.png              # Exp 4 plot
├── tests/                  # Test scripts
│   ├── test_agentrank_showcase.py
│   └── test_paper_experiments.py
├── environment/            # Interaction logging
├── agents/                 # Agent definitions
├── benchmark_per_request.py # Runtime benchmarks (App Exp 8)
├── neurips.tex            # Paper LaTeX source
├── STRUCTURE.md           # Detailed experiment→file mapping
└── README.md              # This file
```

**See [STRUCTURE.md](STRUCTURE.md) for complete experiment-to-file mapping.**

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set API keys (for LLM experiments only)
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export GROQ_API_KEY="..."
```

## Main Experiments

### Experiment 6: LLM Panel with Sybil Attack (Table 6)

```bash
python experiments/run_llm_panel_experiment.py --real-apis --tasks 10
```

### Scalability Suite (Appendix Exp 3, Table A.3)

```bash
python baseline_experiments/run_scalability_suite.py
```

Results saved to `baseline_experiments/results/scalability_results.json`

### Runtime Benchmarks (Appendix Exp 8, Table A.8)

```bash
python benchmark_per_request.py
```

## Key Results

- **Perfect accuracy** (τ=1.0) on 8-agent custom benchmark (Exp 1)
- **7-17 point advantage** over baselines under collusion/deflation attacks (Exp 2)
- **4× faster convergence** vs UniformAveraging (Exp 4)
- **Operational envelope**: ≤30% adversarial agents (Exp 5)
- **Sybil resistance**: keeps attacked agent at rank 5 vs rank 4 for baselines (Exp 6)

## Hyperparameters

Default configuration (used across all experiments):
- **Weights**: α₁=0.85 (direct), α₂=0.12 (win-rate), α₃=0.03 (PageRank)
- **PageRank damping**: d=0.85
- **Two-sided mixing**: λ=0.6
- **Opponent strength**: enabled
- **Confidence weighting**: enabled

## Citation

```bibtex
@inproceedings{agentrank2025,
  title={AgentRank: Robust Multi-Agent Ranking with Collusion-Aware Reputation Dynamics},
  author={Anonymous},
  booktitle={NeurIPS},
  year={2025}
}
```
