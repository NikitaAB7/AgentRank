# How Agentic Web Sandbox Improved the AgentRank Design

**Purpose**: Summarize how the Agentic Web Sandbox testbed ideas (§5.1–5.3) sharpened your AgentRank + NANDA experimental design.[file:32]

---

## 1. Three-Layer Evaluation Mindset

### Before

- Single-layer focus: “how good is the ranking algorithm?” on a fixed interaction log.
- Less explicit separation between per-agent capability, coordination, and infrastructure.

### After (Borrowed from Sandbox)

- **Node intelligence layer**: isolated accuracy and calibration of each agent on NANDA-grounded synthetic tasks.[file:32]
- **Coordination layer**: how agents route information and reach consensus in episodes.
- **Infrastructure layer**: capability schemas, feedback pipelines, and ranking algorithms themselves.

Impact: Your experiment now mirrors the Sandbox’s “system fitness” perspective instead of only measuring rank–ground truth correlation.[file:32]

---

## 2. Capability Representation (§5.1 → NANDA Variants)

Sandbox insight: capability representation (keywords, descriptions, embeddings) creates trade-offs in latency, storage, and discovery quality.[file:32]

You adapted this as:

- Baseline: **NANDA-only** (structured codes).
- Extended: **NANDA + descriptions** and **NANDA + embeddings** per agent capability.
- Evaluation: latency, memory, and discovery hops; effect on AgentRank’s ranking quality.

Result: Capability design is now a tunable experimental variable, not a fixed background assumption.[file:32]

---

## 3. Reputation Dynamics (§5.2 → Feedback and Temporal Behavior)

Sandbox insight: binary feedback is surprisingly robust and storage-efficient; granular feedback helps with fast-changing behavior but still faces detection lag.[file:32]

Your design changes:

- You explicitly compare **binary vs granular** message-level labels:
  - Binary: acceptable vs bad
  - Granular: 1–10 or 0–1 scores
- You adopt **EMA, sliding windows, trimmed mean** as aggregation families.
- You add **drift, sudden switch, oscillation (“chirp”)** to agent behavior, not just static good/bad types.[file:32]

Impact on AgentRank:

- AgentRank can ingest **two channels**:
  - A fast binary-EMA channel for change detection/gating.
  - A slower granular channel for fine-grained ranking.
- This follows Sandbox’s suggested two-branch design (fast for detection, slow for ranking).[file:32]

---

## 4. Two-Sided, Claim-Aware Reputation (§5.3 → Gated AgentRank)

Sandbox result: one-sided reputation collapses when either responders or questioners misbehave; claim-aware, two-sided reputation restores separability.[file:32]

You incorporated:

- **Two-sided scoring**:
  - Responders (message senders) get reputation based on relevance and quality to claimed NANDA capabilities.
  - Questioners/routers also get reputation based on whether they query on-topic vs adversarial patterns.
- **Claim-aware gating**:
  - Quality scores are gated by relevance of question to the responder’s declared NANDA capabilities, mirroring the Sandbox logistic gating idea.[file:32]

Effect on AgentRank:

- AgentRank is now fed with **claim-aware, two-sided correctness signals**, making it far more robust to:
  - Malicious questioners
  - Colluding responders
  - Off-topic query spam

---

## 5. Experiment Set Upgrade

Direct mapping from Sandbox → your experiments:[file:32]

| Sandbox Section | Sandbox Focus | Your Adaptation |
|-----------------|--------------|-----------------|
| §5.1            | Capability schemas (keywords, descriptions, embeddings) | NANDA-only vs NANDA+desc vs NANDA+embeddings for medical agents |
| §5.2            | Reputation (binary vs granular, EMA, chirp dynamics)    | Message-level labels, multiple aggregators, temporal drift/switch/chirp for agents |
| §5.3            | Two-sided, claim-aware reputation                       | Two-sided NANDA-aware scoring feeding into AgentRank and collusion tests |

Outcome: Your experimental design now has **three structured experiments** that directly correspond to the paper’s architecture-level questions (representation, reputation, incentives).[file:32]

---

## 6. Implementation Priorities Extracted from Sandbox

From Sandbox’s deployment and telemetry descriptions, you prioritized:[file:32]

1. **Composable registry / index layer**
   - Keep capability representation and reputation pipeline swappable.
   - Maintain complete logs for offline analysis and replay.

2. **Explicit telemetry**
   - Store message-level correctness, latency, adoption, and domain tags.
   - Support re-running AgentRank and baselines under different parameter choices.

3. **Realistic behavior schedules**
   - Integrate drift, oscillation, and sudden switches into agent prompts or DB corruption schedules.

These priorities align your project with the Sandbox’s emphasis on **architecture-level evidence**, not just per-agent performance.[file:32]
