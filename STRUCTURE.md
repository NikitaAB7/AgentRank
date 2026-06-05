# Repository Structure and Experiment Mapping

This document provides a complete mapping between paper experiments and code/output files.

## Directory Organization

```
AgentRank/
├── evaluation/                   # Core algorithm implementation
│   ├── agentrank_v2.py          # Main AgentRank algorithm
│   └── pagerank_baseline.py     # PageRank component
│
├── experiments/                  # Paper experiment scripts
│   ├── run_agentrank_v2_comparison.py         # Exp 1: 8-agent custom benchmark
│   ├── run_comprehensive_v2_experiments.py    # Exp 2,3,5: Adversarial tests
│   ├── run_convergence_simulation.py          # Exp 4: Convergence analysis
│   ├── run_llm_panel_experiment.py            # Exp 6: LLM panel + Sybil attack
│   ├── run_natural_robustness.py              # App Exp 1: Behavioral change
│   ├── run_peer_rating_adversarial.py         # App Exp 2,4,9: Peer rating
│   ├── run_chatbot_arena.py                   # App Exp 11: Arena validation
│   ├── run_chatbot_arena_adversarial.py       # App Exp 12: Arena + attacks
│   ├── run_arena_adversarial.py               # App Exp 12: Arena attacks (alt)
│   └── run_mt_bench.py                        # App Exp 13: MT-Bench validation
│
├── baseline_experiments/         # Scalability experiments
│   ├── run_scalability_suite.py # App Exp 3: Large-scale tests
│   ├── baselines/               # 10+ baseline implementations
│   ├── synthetic/               # Mallows & Plackett-Luce generators
│   ├── metrics/                 # Kendall tau, GRE/AGRE, top-k
│   ├── tournament/              # α-Rank & BTL experiments
│   └── results/
│       └── scalability_results.json   # App Exp 3 output
│
├── results/                      # Experiment outputs (organized)
│   ├── main_experiments/
│   │   └── results_10tasks_5sybil.txt   # Exp 6: LLM panel results
│   ├── appendix_experiments/
│   │   └── (future outputs)
│   └── plots/
│       └── convergence_plot.png   # Exp 4: Convergence visualization
│
├── environment/                  # Interaction logging infrastructure
├── agents/                       # Agent implementations
├── tests/                        # Test and validation scripts
│   ├── test_agentrank_showcase.py
│   └── test_paper_experiments.py
│
├── benchmark_per_request.py      # App Exp 8: Runtime benchmarks
├── neurips.tex                   # Paper LaTeX source
├── README.md                     # Main documentation
└── requirements.txt              # Python dependencies
```

---

## Experiment → File Mapping

### Main Paper Experiments (Section 6)

| Exp | Description | Code | Output | Paper Table/Figure |
|-----|-------------|------|--------|-------------------|
| **1** | 8-agent custom benchmark | `experiments/run_agentrank_v2_comparison.py` | Console output | Table 1, Fig 4 |
| **2** | Adversarial robustness (collusion/deflation) | `experiments/run_comprehensive_v2_experiments.py` | Console output | Table 2, Fig 5 |
| **3** | Component ablation study | `experiments/run_comprehensive_v2_experiments.py` | Console output | Table 3, Fig 6 |
| **4** | Statistical validity & convergence | `experiments/run_convergence_simulation.py` | `results/plots/convergence_plot.png` | Table 4, Fig 7 |
| **5** | Adversarial threshold scaling | `experiments/run_comprehensive_v2_experiments.py` | Console output | Table 5, Fig 8 |
| **6** | LLM panel + Sybil attack | `experiments/run_llm_panel_experiment.py` | `results/main_experiments/results_10tasks_5sybil.txt` | Table 6, Fig 9 |

### Appendix Experiments

| Exp | Description | Code | Output | Paper Section |
|-----|-------------|------|--------|---------------|
| **A.1** | Reputation dynamics (behavioral change) | `experiments/run_natural_robustness.py` | Console output | §A.1 |
| **A.2** | Two-sided mutual rating | `experiments/run_peer_rating_adversarial.py` | Console output | §A.2 |
| **A.3** | Large-scale scalability (200-1000 agents) | `baseline_experiments/run_scalability_suite.py` | `baseline_experiments/results/scalability_results.json` | §A.3, Table A.3 |
| **A.4** | Sybil attack resistance | `experiments/run_peer_rating_adversarial.py` | Console output | §A.4 |
| **A.5** | Full convergence analysis | `experiments/run_convergence_simulation.py` | Console output | §A.5 |
| **A.6** | Weight sensitivity (±10%) | `experiments/run_comprehensive_v2_experiments.py` | Console output | §A.6 |
| **A.7** | Full adversarial threshold | `experiments/run_comprehensive_v2_experiments.py` | Console output | §A.7 |
| **A.8** | Computational efficiency | `benchmark_per_request.py` | Console output | §A.8, Table A.8 |
| **A.9** | Peer-rating with rater identity | `experiments/run_peer_rating_adversarial.py` | Console output | §A.9 |
| **A.10** | Comprehensive adversarial scenarios | `experiments/run_comprehensive_v2_experiments.py` | Console output | §A.10 |
| **A.11** | Chatbot Arena validation | `experiments/run_chatbot_arena.py` | Console output | §A.11 |
| **A.12** | Chatbot Arena + adversarial injection | `experiments/run_chatbot_arena_adversarial.py` | Console output | §A.12 |
| **A.13** | MT-Bench human judgments | `experiments/run_mt_bench.py` | Console output | §A.13 |

---

## Running Experiments

### Experiment 6: LLM Panel (Main Result File)

```bash
# Set API keys
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export GROQ_API_KEY="..."

# Run experiment
python experiments/run_llm_panel_experiment.py --real-apis --tasks 10

# Output saved to: results/main_experiments/results_10tasks_5sybil.txt
```

### Appendix Exp 3: Scalability Suite

```bash
cd baseline_experiments
python run_scalability_suite.py

# Output: results/scalability_results.json
```

### Appendix Exp 8: Runtime Benchmarks

```bash
python benchmark_per_request.py

# Console output with timing measurements
```

---

## Output File Formats

### JSON Results (scalability_results.json)

Structure:
```json
{
  "config_001": {
    "config": {
      "num_agents": 200,
      "mallows_phi": 0.1,
      "num_tasks": 50,
      "max_iterations": 2000
    },
    "methods": {
      "agentrank": {"final_tau": 0.913, "convergence": [...]},
      "uniform_avg": {"final_tau": 0.962, "convergence": [...]},
      "online_elo": {"final_tau": 0.900, "convergence": [...]},
      "copeland": {"final_tau": 0.869, "convergence": [...]}
    }
  }
}
```

### Text Results (results_10tasks_5sybil.txt)

Contains:
- Experiment configuration (15 personas, 10 tasks, 3 judges)
- Clean setting performance (Kendall τ, Spearman ρ, Top-3 accuracy)
- Sybil attack results (5 fake raters, target rank, Δτ degradation)
- Comparison across 5 methods: SimpleAvg, TrimmedMean, Median, IterFilter, AgentRank

---

## Data Flow: Experiment → Paper

1. **Run experiment script** → generates console output or file
2. **Extract metrics** (Kendall τ, runtime, etc.) manually or via script
3. **Insert into LaTeX tables** in `neurips.tex`
4. **Compile paper** → PDF with results

### Key Metrics Computed

- **Kendall τ**: Rank correlation with ground truth (primary metric)
- **Spearman ρ**: Monotonic correlation (secondary)
- **Top-k accuracy**: Fraction of true top-k agents identified
- **Adversary rank**: Final rank of malicious agents (higher = better containment)
- **Runtime**: Milliseconds per agent or per request

---

## Reproducibility Notes

### Random Seeds
- Default seed: 42 (deterministic experiments)
- Stochastic experiments: 10 independent seeds
- Reported: mean ± 95% CI via bootstrap

### Hyperparameters (AgentRank)
All experiments use default configuration unless noted:
- Weights: α = (0.85, 0.12, 0.03)
- PageRank damping: d = 0.85
- Two-sided mixing: λ = 0.6
- Opponent strength weighting: enabled
- Confidence weighting: enabled

### API Requirements
Only **Experiment 6** requires LLM APIs:
- Groq (Llama-3.3-70B): primary judge
- OpenAI (GPT-4): secondary judge
- Anthropic (Claude): tertiary judge

All other experiments use synthetic data.

---

## Future Outputs

When running additional experiments, save outputs to:
- `results/appendix_experiments/` for appendix experiments
- `results/main_experiments/` for main paper experiments
- `results/plots/` for any generated visualizations

Naming convention: `{experiment_name}_{config}.{ext}`
- Example: `convergence_500agents_phi0.3.png`
- Example: `adversarial_threshold_results.json`
