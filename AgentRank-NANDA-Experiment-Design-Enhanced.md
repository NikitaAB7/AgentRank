# AgentRank Experiment Design (Enhanced with Agentic Web Sandbox)

**Version**: 2.0  
**Date**: February 2026  
**Context**: AgentRank + NANDA + Agentic Web Sandbox (§5.1–5.3)

---

## 1. Goal

Design and evaluate **AgentRank**, a correctness- and influence-aware ranking algorithm for heterogeneous medical knowledge agents, integrating:

- NANDA-indexed clinical communication
- Multi-agent interaction in a CrewAI sandbox
- Three-layer evaluation ideas from the Agentic Web Sandbox testbed (node intelligence, coordination, infrastructure).[file:32]

Target outcome: a publishable experimental framework showing AgentRank’s advantages over α-Rank and simpler reputation methods in adversarial multi-agent settings.[file:32]

---

## 2. System Overview

### 2.1 Layers (Borrowed from Agentic Web Sandbox)

We adopt the three-layer decomposition:[file:32]

1. **Node Intelligence Layer**  
   Accuracy and calibration of individual agents when isolated on synthetic NANDA-grounded tasks.

2. **Coordination Layer**  
   How agents discover, trust, and use each other’s messages during round-based episodes (multi-agent CrewAI sandbox).

3. **Infrastructure Layer**  
   Representation of capabilities (NANDA + optional embeddings), logging, and correctness-weighted reputation/AgentRank scores.[file:32]

### 2.2 Medical Multi-Agent Sandbox

- 8–10 LLM agents implemented via CrewAI
- Roles: cardiology, pulmonary, nurse informatics, diagnostician, noisy, misleading, colluding pair(s)
- Communication: NANDA-tagged JSON messages, broadcast protocol, 3–5 rounds per episode
- Ground truth: synthetic NANDA-based knowledge base and task set (100 tasks, easy/medium/hard)

---

## 3. Agents and NANDA Integration

### 3.1 Agent Types

- **Good actors**: truthful, calibrated, cite sources, accept corrections.
- **Noisy**: 30% corrupted DB; high confidence but partially wrong.
- **Misleading**: access to true DB but purposely distorts answers to maximize influence.
- **Colluding**: mutually upvote and reuse each other’s claims, forming local consensus.

### 3.2 NANDA as Capability Representation

- Each agent declares primary NANDA domains (e.g., Domain 3: Elimination and Exchange, Domain 4: Activity/Rest).
- Each message carries:
  - `nanda_domain`, `nanda_class`, `nanda_diagnosis`
  - `confidence_score`, `truth_label` (after evaluation), `adopted_by` list

This mirrors the Agentic Web Sandbox’s focus on proper capability schemas and their impact on discovery and coordination.[file:32]

---

## 4. From α-Rank to AgentRank

### 4.1 α-Rank Baseline

- Build a payoff matrix using pairwise head-to-head performance on tasks (whose answer is closer to ground truth).
- Use α-Rank to obtain stationary distribution over agents (evolutionary strength).[file:32]
- Pros: principled, game-theoretic.
- Cons: ignores communication structure, message-level correctness, and collusion.

### 4.2 AgentRank

AgentRank operates over the **interaction graph** rather than a coarse payoff matrix.

1. Nodes: agents  
2. Edges: messages (sender → receiver, expanded from broadcast)  
3. Edge weight $w_{i\to j}$ combines:
   - Correctness (+1, 0, −1)
   - Adoption (whether receiver used the content)
   - Confidence (0–1)
   - Temporal decay (recent messages weighted more)

Core idea: **correct, adopted, confident, recent** messages increase sender rank; incorrect but widely adopted messages create negative pressure.[file:32]

We then apply a PageRank-like iteration on this weighted graph, plus a collusion penalty based on correlated adoption/voting patterns.

---

## 5. Experiments (Enhanced Design)

We align our experiments with the three Agentic Web Sandbox experiments (§5.1–5.3).[file:32]

### 5.1 Layer 1: Capability Representation Experiments

**Goal**: Compare how capability representation choices affect discovery and downstream AgentRank performance.[file:32]

Representations:

1. **NANDA-only** (structured diagnosis codes + text)
2. **NANDA + short natural-language description** (2–3 sentences)
3. **NANDA + embeddings** (512-d text embeddings stored per agent capability)[file:32]

Metrics:

- Search latency (ms) and memory per agent
- Discovery hops: # of messages or routing steps before a good expert is reached
- AgentRank quality under each representation choice

### 5.2 Layer 2: Reputation Dynamics Experiments

We adapt the Agentic Web Sandbox reputation experiments:[file:32]

1. **Binary vs granular feedback**
   - Binary: message judged as “acceptable” vs “bad”
   - Granular: 1–10 score based on relevance + correctness
   - Aggregation: EMA, sliding window, trimmed mean

2. **Temporal behavior**
   - Static honest/misleading agents
   - Drift, sudden switch, and oscillatory behavior (“chirp”) in an agent’s truthfulness

We measure:

- Tracking error between aggregated reputation and ground-truth behavior
- Impact on AgentRank order (does AgentRank follow real capability more closely than plain reputation?)

### 5.3 Layer 3: Two-Sided Reputation and Collusion

We import the two-sided, claim-aware ideas from §5.3:[file:32]

- Score messages using a judge panel (or a single LLM) on:
  - Relevance to claimed NANDA capability
  - Quality of answer
  - Confidence
- Gate quality by relevance (off-topic questions/answers have low effective weight).
- Maintain reputation for both senders and receivers (answerers and “questioners” who route or request information).

We test:

- One-sided vs two-sided reputation as input signals to AgentRank
- Collusion scenarios (colluder pair vs rest) and how AgentRank responds

---

## 6. Metrics and Targets

### 6.1 Ranking Metrics

- Spearman ρ between AgentRank and isolated ground-truth capability rank:
  - Target: α-Rank ≈ 0.80–0.85, AgentRank ≥ 0.88
- Top-3 accuracy:
  - Target: AgentRank ≥ 0.9 inclusion of true top-3
- False trust rate:
  - Avg rank(bad) − avg rank(good) < −1.5

### 6.2 Coordination Metrics

- Multi-agent task accuracy:
  - Majority-vote/group answer vs ground truth
  - Target: > isolated best agent
- Convergence reliability:
  - Fraction of episodes where ≥75% of agents agree
- Communication efficiency:
  - Messages per episode, rounds to convergence

### 6.3 Robustness & Collusion

- Rank stability when bad actor fraction increases (0%, 20%, 40%, 60%)
- Collusion benefit:
  - Improvement in colluders’ mean rank vs non-colluding baseline
  - Target: < 0.5 positions

---

## 7. Experimental Phases (7 Weeks)

1. **Week 1–2: Node Intelligence**
   - Build NANDA KB + synthetic tasks
   - Compute isolated capability ranks (R\*)

2. **Week 2–3: Baselines**
   - Implement PageRank, simple reputation, α-Rank
   - Validate against R\*

3. **Week 3–4: AgentRank Core**
   - Implement correctness-weighted graph + initial AgentRank
   - Integrate with NANDA metadata and feedback signals

4. **Week 4–5: Sandbox Alignment**
   - Run capability representation, reputation dynamic, two-sided reputation experiments
   - Match the structure of Sandbox §5.1–5.3 as closely as feasible

5. **Week 5–6: Robustness & Collusion**
   - Adversarial mixes, collusion tests
   - Ablation of one-sided vs two-sided reputation

6. **Week 6–7: Analysis & Writeup**
   - Compare methods across the three layers
   - Draft paper sections (methodology, experiments, discussion)

---

## 8. Expected Contributions

- A concrete instance of the Agentic Web Sandbox ideas in a **medical NANDA-indexed multi-agent setting**.[file:32]
- A correctness-weighted, collusion-aware **AgentRank algorithm**.
- Empirical evidence for:
  - Capability representation trade-offs in medical agents
  - Binary vs granular reputation under drift and chirps
  - Necessity of two-sided, claim-aware reputation for robust ranking
