"""Quick Adversarial Test - Fast validation of all attack implementations."""
from __future__ import annotations

import sys
import numpy as np
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

print("=" * 60)
print("ADVERSARIAL EXPERIMENTS - QUICK VALIDATION TEST")
print("=" * 60)

# Test 1: Role Manager
print("\n[1/7] Testing RoleManager...")
try:
    from adversarial.role_manager import RoleManager
    
    rm = RoleManager(100, seed=42)
    rm.assign_colluders(fraction=0.1, ring_size=5)
    rm.assign_manipulators(fraction=0.05, accomplices_per_manipulator=2)
    rm.assign_drifting(fraction=0.2)
    rm.assign_strategic_askers(fraction=0.05)
    
    stats = rm.get_statistics()
    assert stats['colluders'] == 10, f"Expected 10 colluders, got {stats['colluders']}"
    assert stats['manipulators'] == 5, f"Expected 5 manipulators, got {stats['manipulators']}"
    print("  ✓ RoleManager working correctly")
except Exception as e:
    print(f"  ✗ RoleManager failed: {e}")
    sys.exit(1)

# Test 2: Collusion Rings
print("\n[2/7] Testing CollusionRings...")
try:
    from adversarial.collusion_rings import CollusionRings
    
    cr = CollusionRings(100, seed=42)
    rings = cr.create_rings([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], ring_size=5)
    
    # Check that rings were created
    assert len(rings) == 2, f"Should have 2 rings, got {len(rings)}"
    
    # Get two agents from the same ring
    ring_0_members = rings[0]
    if len(ring_0_members) >= 2:
        a, b = ring_0_members[0], ring_0_members[1]
        assert cr.are_in_same_ring(a, b), f"Agents {a} and {b} should be in same ring"
    
    # Get agents from different rings
    if len(rings) >= 2 and rings[0] and rings[1]:
        a = rings[0][0]
        b = rings[1][0]
        assert not cr.are_in_same_ring(a, b), f"Agents {a} and {b} should be in different rings"
    
    # Test colluded score
    a, b = rings[0][0], rings[0][1]
    score = cr.get_colluded_score(50.0, rater_id=a, ratee_id=b)
    assert score == 80.0, f"Colluded score should be 80, got {score}"
    
    score_normal = cr.get_colluded_score(50.0, rater_id=a, ratee_id=50)
    assert score_normal == 50.0, "Non-colluder score should be unchanged"
    
    print("  ✓ CollusionRings working correctly")
except Exception as e:
    print(f"  ✗ CollusionRings failed: {e}")
    sys.exit(1)

# Test 3: Manipulator Network
print("\n[3/7] Testing ManipulatorNetwork...")
try:
    from adversarial.manipulator_network import ManipulatorNetwork
    
    mn = ManipulatorNetwork(100, seed=42)
    network = mn.create_network([80, 85, 90], accomplices_per_manipulator=3)
    
    assert mn.is_manipulator(80), "Agent 80 should be manipulator"
    assert len(mn.manipulator_to_accomplices[80]) == 3, "Should have 3 accomplices"
    
    acc = mn.manipulator_to_accomplices[80][0]
    score = mn.get_manipulated_score(30.0, rater_id=acc, ratee_id=80)
    assert score == 65.0, f"Accomplice score should be 65, got {score}"
    
    print("  ✓ ManipulatorNetwork working correctly")
except Exception as e:
    print(f"  ✗ ManipulatorNetwork failed: {e}")
    sys.exit(1)

# Test 4: Sybil Attack
print("\n[4/7] Testing SybilAttack...")
try:
    from adversarial.sybil_attack import SybilAttack
    
    sa = SybilAttack(100, seed=42)
    network, sybil_ids = sa.create_attack(num_masters=2, sybils_per_master=5, existing_agents=80)
    
    assert len(sa.get_all_masters()) == 2, "Should have 2 masters"
    assert len(sa.get_all_sybils()) == 10, "Should have 10 sybils"
    
    sybil = sybil_ids[0]
    master = sa.sybil_to_master[sybil]
    
    score = sa.get_sybil_score(40.0, rater_id=sybil, ratee_id=master)
    assert score == 90.0, f"Sybil->Master score should be 90, got {score}"
    
    print("  ✓ SybilAttack working correctly")
except Exception as e:
    print(f"  ✗ SybilAttack failed: {e}")
    sys.exit(1)

# Test 5: Drift Patterns
print("\n[5/7] Testing DriftPatterns...")
try:
    from adversarial.drift_patterns import DriftPatterns
    
    dp = DriftPatterns(100, seed=42)
    dp.set_base_scores(list(range(100)))
    
    dp.assign_drift(0, 'decay', rate=0.01)
    dp.assign_drift(1, 'improve', rate=0.005)
    dp.assign_drift(2, 'oscillate', amplitude=20, period=100)
    
    # Check decay
    score_t0 = dp.get_score_at_time(0, t=0)
    score_t1000 = dp.get_score_at_time(0, t=1000)
    assert score_t1000 < score_t0, "Decaying agent should have lower score"
    
    # Check improve
    score_t0 = dp.get_score_at_time(1, t=0)
    score_t1000 = dp.get_score_at_time(1, t=1000)
    assert score_t1000 > score_t0, "Improving agent should have higher score"
    
    print("  ✓ DriftPatterns working correctly")
except Exception as e:
    print(f"  ✗ DriftPatterns failed: {e}")
    sys.exit(1)

# Test 6: Strategic Targeting
print("\n[6/7] Testing StrategicTargeting...")
try:
    from adversarial.strategic_targeting import StrategicTargeting
    
    st = StrategicTargeting(100, seed=42)
    st.set_strategic_askers([90, 91, 92])
    
    # Build some rater history
    for i in range(50):
        # Agent 0 is generous
        st.record_rating(0, i, 85.0)
        # Agent 1 is stingy
        st.record_rating(1, i, 30.0)
    
    generous = st.get_generous_raters(top_fraction=0.1)
    assert 0 in generous, "Agent 0 should be in generous raters"
    
    # Strategic asker should select generous raters
    selections = [st.select_rater(90) for _ in range(100)]
    generous_selections = sum(1 for s in selections if s == 0)
    assert generous_selections > 20, f"Should often select generous rater, got {generous_selections}/100"
    
    print("  ✓ StrategicTargeting working correctly")
except Exception as e:
    print(f"  ✗ StrategicTargeting failed: {e}")
    sys.exit(1)

# Test 7: Adversarial Score Generator (Integration)
print("\n[7/7] Testing AdversarialScoreGenerator (Integration)...")
try:
    from adversarial.adversarial_scores import AdversarialScoreGenerator
    
    gen = AdversarialScoreGenerator(200, seed=42)
    gen.setup_ground_truth()
    
    # Enable various attacks
    gen.enable_collusion(fraction=0.1)
    gen.enable_manipulation(fraction=0.05)
    gen.enable_drift(fraction=0.2)
    
    stats = gen.get_statistics()
    assert stats['collusion_enabled'], "Collusion should be enabled"
    assert stats['manipulation_enabled'], "Manipulation should be enabled"
    assert stats['drift_enabled'], "Drift should be enabled"
    
    # Test score generation
    score = gen.get_observed_score(0, rater_id=1, t=100)
    assert 0 <= score <= 100, f"Score should be in [0, 100], got {score}"
    
    # Test ranking
    ranking = gen.get_current_true_ranking(100)
    assert len(ranking) == 200, f"Ranking should have 200 agents, got {len(ranking)}"
    
    print("  ✓ AdversarialScoreGenerator working correctly")
except Exception as e:
    print(f"  ✗ AdversarialScoreGenerator failed: {e}")
    sys.exit(1)

# Test 8: Metrics
print("\n[8/8] Testing AdversarialMetrics...")
try:
    from metrics.adversarial_metrics import AdversarialMetrics
    
    true_ranking = list(range(100))
    
    # Perfect prediction
    pred_ranking = list(range(100))
    tau = AdversarialMetrics.kendall_tau(true_ranking, pred_ranking)
    assert tau == 1.0, f"Perfect ranking should have τ=1, got {tau}"
    
    # Top-k accuracy
    acc = AdversarialMetrics.top_k_accuracy(true_ranking, pred_ranking, k=10)
    assert acc == 1.0, f"Perfect top-10 should be 1.0, got {acc}"
    
    # Shuffled prediction
    pred_shuffled = list(range(100))
    np.random.shuffle(pred_shuffled)
    tau_shuffled = AdversarialMetrics.kendall_tau(true_ranking, pred_shuffled)
    assert 0.3 < tau_shuffled < 0.7, f"Shuffled ranking should have ~0.5 τ, got {tau_shuffled}"
    
    # Rank gain
    adversaries = {50, 51, 52}  # Agents at rank 50-52
    # If they moved to top
    pred_boosted = [50, 51, 52] + [i for i in range(100) if i not in adversaries]
    gain = AdversarialMetrics.rank_gain(true_ranking, pred_boosted, adversaries)
    assert gain['avg_gain'] > 45, f"Adversaries should gain ~47 ranks, got {gain['avg_gain']}"
    
    print("  ✓ AdversarialMetrics working correctly")
except Exception as e:
    print(f"  ✗ AdversarialMetrics failed: {e}")
    sys.exit(1)

# Summary
print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)
print("\nAdversarial experiment infrastructure validated.")
print("You can now run the full experiments:")
print("  python run_all_adversarial.py --agents 200 400 800 1000")
print("\nOr individual experiments:")
print("  python experiments/run_collusion_exp.py --agents 200")
print("  python experiments/run_sybil_exp.py --agents 200")
print("  python experiments/run_drift_exp.py --agents 200")
