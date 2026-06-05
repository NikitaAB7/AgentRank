# Quick Experiment Reference

Fast reference for running paper experiments and locating outputs.

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# For LLM experiments (Exp 6 only), set API keys:
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GROQ_API_KEY="gsk_..."
```

---

## Main Experiments (Section 6)

### Experiment 1: Custom 8-Agent Benchmark
```bash
python experiments/run_agentrank_v2_comparison.py
```
**Output:** Console (Table 1, τ=1.0)

### Experiment 2: Adversarial Robustness
```bash
python experiments/run_comprehensive_v2_experiments.py --mode adversarial
```
**Output:** Console (Table 2, collusion/deflation results)

### Experiment 3: Component Ablation
```bash
python experiments/run_comprehensive_v2_experiments.py --mode ablation
```
**Output:** Console (Table 3, component contributions)

### Experiment 4: Convergence Analysis
```bash
python experiments/run_convergence_simulation.py
```
**Output:** `results/plots/convergence_plot.png` (Figure 7)

### Experiment 5: Adversarial Threshold
```bash
python experiments/run_comprehensive_v2_experiments.py --mode threshold
```
**Output:** Console (Table 5, operational limits)

### Experiment 6: LLM Panel + Sybil Attack ⭐
```bash
python experiments/run_llm_panel_experiment.py --real-apis --tasks 10
```
**Output:** `results/main_experiments/results_10tasks_5sybil.txt` (Table 6)
**Time:** ~15-20 minutes with API rate limits

---

## Appendix Experiments

### App Exp 3: Scalability Suite ⭐
```bash
cd baseline_experiments
python run_scalability_suite.py
```
**Output:** `results/scalability_results.json` (Table A.3)
**Time:** ~30-60 minutes (48 configurations)

### App Exp 8: Runtime Benchmarks
```bash
python benchmark_per_request.py
```
**Output:** Console (Table A.8, timing measurements)
**Time:** ~2-5 minutes

### App Exp 11-13: Real LLM Data
```bash
# Chatbot Arena
python experiments/run_chatbot_arena.py

# Arena + Adversarial
python experiments/run_chatbot_arena_adversarial.py

# MT-Bench
python experiments/run_mt_bench.py
```
**Output:** Console (Tables A.11-A.13)
**Note:** Requires downloading HuggingFace datasets

---

## Output Locations

| Experiment | Output Location | Type |
|-----------|-----------------|------|
| Exp 6 (LLM Panel) | `results/main_experiments/results_10tasks_5sybil.txt` | Text |
| App Exp 3 (Scalability) | `baseline_experiments/results/scalability_results.json` | JSON |
| Exp 4 (Convergence) | `results/plots/convergence_plot.png` | Image |
| All others | Console output | Terminal |

---

## Common Issues

### API Rate Limits (Exp 6)
If you see Groq rate limit errors:
```bash
# Reduce task count or use mock mode
python experiments/run_llm_panel_experiment.py --tasks 5
# Or run without real APIs (simulated)
python experiments/run_llm_panel_experiment.py --tasks 10
```

### Memory Issues (Large Scale)
For 1000+ agent experiments, increase Python heap:
```bash
python -Xmx4g baseline_experiments/run_scalability_suite.py
```

### Missing Dependencies
```bash
# For Chatbot Arena experiments
pip install datasets

# For Google Gemini API
pip install google-generativeai
```

---

## Parallel Execution

Run multiple experiments in parallel (different terminals):
```bash
# Terminal 1: Main experiments
python experiments/run_comprehensive_v2_experiments.py

# Terminal 2: Scalability
cd baseline_experiments && python run_scalability_suite.py

# Terminal 3: Benchmarks
python benchmark_per_request.py
```

---

## Validation

Run quick tests to verify setup:
```bash
# Test core algorithm
python tests/test_agentrank_showcase.py

# Test paper experiments
python tests/test_paper_experiments.py
```

---

## Reproducing Paper Tables

| Table | Command | Extract Metric |
|-------|---------|----------------|
| Table 1 | `run_agentrank_v2_comparison.py` | Kendall τ |
| Table 2 | `run_comprehensive_v2_experiments.py --mode adversarial` | τ, Adversary Rank |
| Table 3 | `run_comprehensive_v2_experiments.py --mode ablation` | τ per configuration |
| Table 6 | `run_llm_panel_experiment.py --real-apis --tasks 10` | Target Rank, Δτ |
| Table A.3 | `run_scalability_suite.py` | Mean τ from JSON |
| Table A.8 | `benchmark_per_request.py` | Runtime (ms) |
