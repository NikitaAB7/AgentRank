# Repository Organization Summary

## ✅ Completed Reorganization

The repository has been restructured for logical organization based on paper experiments and outputs.

### Changes Made

1. **Created organized results structure:**
   - `results/main_experiments/` - Main paper experiment outputs
   - `results/appendix_experiments/` - Appendix experiment outputs
   - `results/plots/` - Generated visualizations

2. **Moved files to logical locations:**
   - `results_10tasks_5sybil.txt` → `results/main_experiments/`
   - `convergence_plot.png` → `results/plots/`
   - Test files → `tests/`

3. **Removed unrelated files:**
   - `reconstructed_ct_bones_mask.nii.gz` (medical imaging file, unrelated)

4. **Created documentation:**
   - `STRUCTURE.md` - Detailed experiment mapping
   - `EXPERIMENTS.md` - Quick reference guide
   - `.gitignore` - Proper version control
   - Updated `README.md` with new structure

---

## Directory Structure

```
AgentRank/
│
├── 📂 Core Implementation
│   ├── evaluation/           # AgentRank algorithm
│   ├── environment/          # Interaction logging
│   └── agents/              # Agent definitions
│
├── 📂 Experiments (Paper Code)
│   ├── experiments/          # Main experiments (Exp 1-6)
│   └── baseline_experiments/ # Scalability suite (App Exp 3)
│
├── 📂 Results (Outputs)
│   └── results/
│       ├── main_experiments/       # Exp 6 output
│       ├── appendix_experiments/   # Future outputs
│       └── plots/                  # Visualizations
│
├── 📂 Supporting Files
│   ├── tests/               # Test scripts
│   ├── benchmark_per_request.py # Runtime benchmarks
│   └── neurips.tex         # Paper source
│
└── 📄 Documentation
    ├── README.md           # Main documentation
    ├── STRUCTURE.md        # Experiment→file mapping
    ├── EXPERIMENTS.md      # Quick reference
    └── requirements.txt    # Dependencies
```

---

## Key Output Files

### Existing Results

1. **`results/main_experiments/results_10tasks_5sybil.txt`**
   - Experiment 6: LLM Panel + Sybil Attack
   - Paper Table 6 data
   - 15 personas, 10 tasks, 3 judges + 5 Sybil raters

2. **`baseline_experiments/results/scalability_results.json`**
   - Appendix Experiment 3: Large-scale scalability
   - Paper Table A.3 data
   - 200-1000 agents, 3 noise levels (φ=0.1,0.3,0.6)

3. **`results/plots/convergence_plot.png`**
   - Experiment 4: Convergence analysis
   - Paper Figure 7 visualization

### Future Outputs (from running other experiments)

- Console outputs from `run_comprehensive_v2_experiments.py` → Exp 2,3,5
- Console outputs from `run_chatbot_arena*.py` → App Exp 11,12
- Console outputs from `run_mt_bench.py` → App Exp 13
- Console outputs from `benchmark_per_request.py` → App Exp 8

---

## Experiment→Output Mapping

| Paper Ref | Experiment | Code File | Output Location |
|-----------|------------|-----------|-----------------|
| **Table 1** | 8-agent benchmark | `run_agentrank_v2_comparison.py` | Console |
| **Table 2** | Adversarial robustness | `run_comprehensive_v2_experiments.py` | Console |
| **Table 3** | Component ablation | `run_comprehensive_v2_experiments.py` | Console |
| **Table 4** | Statistical validity | `run_convergence_simulation.py` | Console |
| **Table 5** | Adversarial threshold | `run_comprehensive_v2_experiments.py` | Console |
| **Table 6** | LLM Panel + Sybil | `run_llm_panel_experiment.py` | `results/main_experiments/results_10tasks_5sybil.txt` |
| **Figure 7** | Convergence plot | `run_convergence_simulation.py` | `results/plots/convergence_plot.png` |
| **Table A.3** | Scalability | `run_scalability_suite.py` | `baseline_experiments/results/scalability_results.json` |
| **Table A.8** | Runtime benchmarks | `benchmark_per_request.py` | Console |
| **Tables A.11-A.13** | LLM datasets | `run_chatbot_arena*.py`, `run_mt_bench.py` | Console |

---

## File Categories

### 🔵 Core Algorithm (evaluation/)
- `agentrank_v2.py` - Main implementation
- `pagerank_baseline.py` - PageRank component

### 🟢 Experiment Scripts (experiments/)
- 10 Python files mapping to paper experiments
- Each script is self-contained and runnable

### 🟡 Baseline Methods (baseline_experiments/baselines/)
- UniformAveraging, OnlineElo, Copeland, α-Rank, etc.
- 10+ comparison methods

### 🔴 Results (results/)
- Organized by experiment type (main/appendix)
- Structured output locations

### 🟣 Documentation
- 4 markdown files covering structure, usage, and experiments
- LaTeX paper source

---

## Best Practices Going Forward

### Running New Experiments

1. **Run experiment script** from project root
2. **Save outputs** to appropriate `results/` subdirectory:
   - Main experiments → `results/main_experiments/`
   - Appendix experiments → `results/appendix_experiments/`
   - Plots → `results/plots/`

3. **Naming convention:**
   ```
   {experiment_id}_{configuration}_{timestamp}.{ext}
   
   Examples:
   - exp2_collusion_20agents.txt
   - exp4_convergence_seed42.png
   - app_exp3_scalability_1000agents.json
   ```

### Adding New Experiments

1. Create script in `experiments/` or `baseline_experiments/`
2. Document in `STRUCTURE.md` and `EXPERIMENTS.md`
3. Save outputs to `results/` with clear naming
4. Update README if major addition

---

## Quick Commands

```bash
# View experiment mapping
cat STRUCTURE.md

# Quick reference
cat EXPERIMENTS.md

# Run main LLM experiment
python experiments/run_llm_panel_experiment.py --real-apis --tasks 10

# Run scalability suite
cd baseline_experiments && python run_scalability_suite.py

# Run benchmarks
python benchmark_per_request.py
```

---

## Git Status

Reorganized files are ready for commit:
```bash
git add .
git commit -m "Reorganize repository structure for logical experiment organization"
```

New structure ensures:
- ✅ Clear experiment→file mapping
- ✅ Organized output storage
- ✅ Comprehensive documentation
- ✅ Easy reproducibility
