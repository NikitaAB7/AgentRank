# AgentRank + NANDA + Agentic Web Sandbox – Complete Setup

**Goal**: A practical README to run the AgentRank experiments that integrate NANDA-indexed medical agents with the three-layer Agentic Web Sandbox evaluation ideas.[file:32]

---

## 1. Repo Structure

```text
agentrank-experiment/
├── config/
│   ├── agents.yaml
│   ├── tasks.yaml
│   └── experiments.yaml
├── agents/
│   ├── good_actor.py
│   ├── bad_noisy.py
│   ├── bad_misleading.py
│   └── bad_colluding.py
├── environment/
│   ├── sandbox.py
│   ├── nanda_kb.py
│   ├── registry.py
│   └── interaction_log.py
├── evaluation/
│   ├── alpha_rank.py
│   ├── pagerank_baseline.py
│   ├── agentrank.py
│   ├── reputation_dynamics.py
│   └── metrics.py
├── experiments/
│   ├── run_capability_representation.py
│   ├── run_reputation_dynamics.py
│   ├── run_two_sided_reputation.py
│   └── run_full_pipeline.py
├── data/
│   ├── logs/
│   ├── results/
│   └── figures/
└── README-Complete-AgentRank-Setup.md
```

---

## 2. Installation

```bash
git clone <your-repo-url> agentrank-experiment
cd agentrank-experiment

python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

pip install -r requirements.txt
```

Recommended dependencies:

- `crewai`
- `openai` (or relevant LLM client)
- `networkx`
- `numpy`, `scipy`, `pandas`
- `matplotlib`, `seaborn`

### Environment Variables

Set your API key before running experiments:

- `OPENAI_API_KEY`

To run real CrewAI agents in the pipeline:

- `USE_CREWAI=1`
- Optional: `CREWAI_MODEL` (e.g., `gpt-4o-mini`)

---

## 3. Quick Start

### 3.1 Configure Agents and Tasks

Edit `config/agents.yaml`:

- Define 8–10 agents:
  - Roles (cardiology, pulmonary, nurse-informatics, critic, noisy, misleading, colluders)
  - NANDA domains per agent
  - Behavior type (`good`, `noisy`, `misleading`, `colluder`)

Edit `config/tasks.yaml`:

- 100 synthetic medical tasks:
  - Difficulty: easy / medium / hard
  - NANDA domains and diagnoses
  - Ground-truth answers

### 3.2 Run Ground Truth Capability Ranking

```bash
python experiments/phase2_ground_truth.py
```

Outputs:

- `data/results/ground_truth_rank.json`
- Per-agent accuracy and calibration.

### 3.3 Run Baselines (PageRank, α-Rank)

```bash
python experiments/phase3_baselines.py
```

Outputs:

- Baseline ranking scores vs ground truth
- Correlation metrics (Spearman, top-k).

### 3.4 Run AgentRank Pipeline

```bash
python experiments/phase4_agentrank.py
```

Outputs:

- AgentRank scores
- Collusion groups and penalties
- Comparison vs baselines.

---

## 4. Three-Layer Evaluation Map (Visual Summary)

Layers (from Agentic Web Sandbox):[file:32]

| Layer            | In This Repo                                      | Scripts                          |
|------------------|---------------------------------------------------|----------------------------------|
| Node Intelligence| Isolated agent accuracy & calibration             | `phase2_ground_truth.py`         |
| Coordination     | Multi-agent episodes, convergence, accuracy       | `phase5_robustness.py`, system   |
| Infrastructure   | Capability schemas, reputation, AgentRank, α-Rank | `phase3_baselines.py`, `agentrank.py` |

This mirrors the Sandbox separation and lets you reason about infrastructure choices independently of LLM quality.[file:32]

---

## 5. Experiments Overview

### 5.1 Capability Representation (Exp 1)

Script: `run_capability_representation.py`

- Compares schemas:
  - `nanda_only`
  - `nanda_desc`
  - `nanda_embed`
- Metrics:
  - Latency, memory, discovery hops
  - AgentRank quality under each schema

Inspired by Agentic Web Sandbox §5.1.[file:32]

### 5.2 Reputation Dynamics (Exp 2)

Script: `run_reputation_dynamics.py`

- Binary vs granular feedback
- EMA vs sliding vs trimmed mean
- Schedules: static, drift, sudden switch, chirp

Inspired by Sandbox §5.2.[file:32]

### 5.3 Two-Sided, Claim-Aware Reputation (Exp 3)

Script: `run_two_sided_reputation.py`

- Two-sided EMA for responders and questioners
- Claim-aware gating of quality by relevance to NANDA claims
- Adversarial questioners + misleading responders

Inspired by Sandbox §5.3.[file:32]

---

## 6. Seven-Week Timeline (Milestones)

| Week | Milestone |
|------|-----------|
| 1    | NANDA KB + basic agents + sandbox wiring |
| 2    | Ground truth rank (R\*) and logging pipeline |
| 3    | PageRank and α-Rank baselines implemented |
| 4    | AgentRank core + Exp 1 (capability representation) |
| 5    | Exp 2 (reputation dynamics), parameter sweeps |
| 6    | Exp 3 (two-sided reputation), collusion tests |
| 7    | Consolidated plots, tables, and paper draft |

---

## 7. Paper Structure Suggestion

1. **Introduction**: motivation, medical AI, need for robust ranking.
2. **Related Work**: Agentic Web Sandbox, MAS evaluation, reputation systems.[file:32]
3. **Methods**:
   - NANDA-indexed CrewAI sandbox
   - Agent types and behaviors
   - AgentRank and baselines
4. **Experiments**:
   - Capability schemas
   - Reputation dynamics
   - Two-sided reputation and collusion
5. **Results**: ranking quality, robustness, system-level accuracy.
6. **Discussion**: infrastructure choices as architectural constraints.
7. **Conclusion & Future Work**.

---

## 8. Reproducing Key Figures

Use `notebooks/result_visualization.ipynb` to generate:

- Rank correlation plots
- Robustness curves vs % bad agents
- Collusion benefit bar charts
- Communication overhead vs accuracy
