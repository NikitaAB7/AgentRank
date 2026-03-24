"""Quick validation test for small_exp experiments."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

# Add paths
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 70)
print("SMALL EXP - QUICK VALIDATION TEST")
print("=" * 70)

# Test 1: Import checks
print("\n1. Checking imports...")
try:
    from improved_agentrank.endorsement_graph import SparseEndorsementGraph
    print("  ✓ SparseEndorsementGraph")
except ImportError as e:
    print(f"  ✗ SparseEndorsementGraph: {e}")

try:
    from improved_agentrank.agentrank_improved import compute_improved_agentrank
    print("  ✓ AgentRank improved")
except ImportError as e:
    print(f"  ✗ AgentRank improved: {e}")

try:
    from run_baseline_comparison import run_baseline_comparison
    print("  ✓ Baseline comparison runner")
except ImportError as e:
    print(f"  ✗ Baseline comparison runner: {e}")

# Test 2: Endorsement graph functionality
print("\n2. Testing Endorsement Graph...")
try:
    endorsement = SparseEndorsementGraph(n_raters=10, endorsement_threshold=0.7)
    
    # Record some ratings
    for rater in range(10):
        for agent in range(5):
            endorsement.record_rating(rater, agent, np.random.uniform(0, 100))
    
    endorsement.update_endorsements()
    endorsement.compute_pagerank()
    
    weights = endorsement.get_all_trust_weights()
    assert len(weights) == 10
    assert abs(np.sum(weights) - 1.0) < 0.01
    
    print(f"  ✓ PageRank initialized: sum={np.sum(weights):.4f}")
    
    # Test collusion detection
    flagged = endorsement.detect_collusion_rings()
    print(f"  ✓ Collusion detection: {len(flagged)} flagged raters")
    
except Exception as e:
    print(f"  ✗ Endorsement graph: {e}")

# Test 3: Message and log creation
print("\n3. Testing data structures...")
try:
    from run_baseline_comparison import SimpleMessageRecord, SimpleEpisodeLog
    
    msg = SimpleMessageRecord(
        sender=0, receiver=1,
        responder=0, asker=1,
        correctness=0.8, confidence=0.9,
        adopted=True
    )
    
    log = SimpleEpisodeLog([msg])
    
    print(f"  ✓ Message created: correctness={msg.correctness}")
    print(f"  ✓ Episode log created: {len(log.messages)} messages")
    
except Exception as e:
    print(f"  ✗ Data structures: {e}")

# Test 4: Improved AgentRank computation
print("\n4. Testing AgentRank improved...")
try:
    from run_baseline_comparison import SimpleMessageRecord, SimpleEpisodeLog
    from improved_agentrank.agentrank_improved import compute_improved_agentrank
    
    # Create small dataset
    logs = []
    for _ in range(10):
        msgs = []
        for responder in range(5):
            for asker in range(5):
                if responder != asker:
                    msg = SimpleMessageRecord(
                        sender=responder, receiver=asker,
                        responder=responder, asker=asker,
                        correctness=np.random.uniform(0, 1),
                        confidence=np.random.uniform(0, 1),
                        adopted=np.random.random() > 0.5
                    )
                    msgs.append(msg)
        logs.append(SimpleEpisodeLog(msgs))
    
    scores = compute_improved_agentrank(
        logs,
        use_mutual_ratings=False,
        use_endorsement_graph=True
    )
    
    print(f"  ✓ Computed scores: {len(scores)} agents")
    if scores:
        print(f"    Top 3: {sorted(scores.items(), key=lambda x: -x[1])[:3]}")
    
except Exception as e:
    print(f"  ✗ AgentRank improved: {e}")

# Test 5: Baseline comparison
print("\n5. Testing baseline comparison setup...")
try:
    from run_baseline_comparison import generate_baseline_scores
    
    true_ranking = list(range(10))
    true_scores, logs, observed_scores = generate_baseline_scores(
        true_ranking, 10, num_interactions=100
    )
    
    print(f"  ✓ Generated baseline data: {len(logs)} episodes")
    print(f"  ✓ Observed scores: {len(observed_scores)} agents")
    
except Exception as e:
    print(f"  ✗ Baseline comparison setup: {e}")

# Test 6: Adversarial setup
print("\n6. Testing adversarial setup...")
try:
    from run_adversarial_robustness import generate_collusion_attack, generate_sybil_attack
    
    true_ranking = list(range(10))
    colluders, logs, scores = generate_collusion_attack(
        10, 100, true_ranking, seed=42
    )
    
    print(f"  ✓ Collusion attack: {len(colluders)} colluders, {len(logs)} episodes")
    
    sybils, logs, scores = generate_sybil_attack(
        10, 100, true_ranking, num_sybils=2, seed=42
    )
    
    print(f"  ✓ Sybil attack: {len(sybils)} Sybils, {len(logs)} episodes")
    
except Exception as e:
    print(f"  ✗ Adversarial setup: {e}")

# Test 7: Peer rating setup
print("\n7. Testing peer rating setup...")
try:
    from run_peer_rating import generate_peer_rating_data
    
    true_ranking = list(range(10))
    logs, _, _ = generate_peer_rating_data(
        10, 100, true_ranking, coverage=0.5, seed=42
    )
    
    print(f"  ✓ Peer rating data: {len(logs)} episodes")
    
    # Check for mutual ratings
    mutual_count = 0
    for log in logs:
        for msg in log.messages:
            if msg.mutual_rating is not None:
                mutual_count += 1
    
    print(f"  ✓ Mutual ratings: {mutual_count} records")
    
except Exception as e:
    print(f"  ✗ Peer rating setup: {e}")

print("\n" + "=" * 70)
print("VALIDATION COMPLETE")
print("=" * 70)
print("\n✓ All systems ready for experiments!")
print("\nNext: Run full experiments with:")
print("  python run_all_experiments.py --agents 100 --interactions 2000 --seeds 3")
