"""
Experiment: Evaluate AgentRank on LMSYS Chatbot Arena Dataset

Dataset: https://huggingface.co/datasets/lmsys/chatbot_arena_conversations
Contains human preference judgments between pairs of LLM responses.

Goal: Use pairwise human preferences to rank LLMs and compare AgentRank
against baselines (Elo, UniformAveraging, Copeland, etc.)
"""
from __future__ import annotations

import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from dataclasses import dataclass
from scipy.stats import kendalltau, spearmanr

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import baselines
from baseline_experiments.baselines.uniform_averaging import UniformAveraging
from baseline_experiments.baselines.elo import OnlineElo, BatchElo
from baseline_experiments.baselines.vase_baselines import CopelandMethod, BordaCount

# Import AgentRank
from evaluation.agentrank_v2 import compute_agentrank_v2
from environment.interaction_log import EpisodeLog, MessageRecord, MutualRating


@dataclass
class ArenaResult:
    """Result from a Chatbot Arena conversation."""
    model_a: str
    model_b: str
    winner: str  # 'model_a', 'model_b', 'tie', 'tie (bothbad)'
    conversation_id: str


def load_chatbot_arena_data(max_samples: int = None, hf_token: str = None) -> List[ArenaResult]:
    """
    Load the LMSYS Chatbot Arena dataset from HuggingFace.
    
    Returns list of pairwise comparison results.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Installing datasets library...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets"])
        from datasets import load_dataset
    
    import os
    
    # Try multiple dataset sources
    datasets_to_try = [
        ("lmarena-ai/chatbot-arena-human-preference-55k", None),  # Public dataset
        ("lmsys/chatbot_arena_conversations", "train"),  # Gated dataset
    ]
    
    # Use token from argument, env var, or HF cache
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    
    for dataset_name, split in datasets_to_try:
        print(f"Trying to load: {dataset_name}...")
        try:
            if split:
                dataset = load_dataset(dataset_name, split=split, token=token)
            else:
                dataset = load_dataset(dataset_name, token=token)
                # Get the first available split
                if hasattr(dataset, 'keys'):
                    split_name = list(dataset.keys())[0]
                    dataset = dataset[split_name]
            
            print(f"Successfully loaded {dataset_name}!")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue
    else:
        print("\nCould not load any HuggingFace dataset.")
        print("Falling back to simulated Arena data based on published Elo rankings...")
        return generate_simulated_arena_data(max_samples or 10000)
    
    results = []
    for i, item in enumerate(dataset):
        if max_samples and i >= max_samples:
            break
        
        # Handle different dataset formats
        model_a = item.get('model_a') or item.get('model_a_name') or item.get('model_1')
        model_b = item.get('model_b') or item.get('model_b_name') or item.get('model_2')
        winner = item.get('winner') or item.get('winner_model') or item.get('label')
        conv_id = item.get('conversation_id') or item.get('id') or str(i)
        
        if model_a and model_b and winner:
            # Normalize winner field
            if winner in ['model_a', 'A', 'left', model_a]:
                winner = 'model_a'
            elif winner in ['model_b', 'B', 'right', model_b]:
                winner = 'model_b'
            elif winner in ['tie', 'draw', 'tie (bothbad)']:
                winner = 'tie'
            
            result = ArenaResult(
                model_a=model_a,
                model_b=model_b,
                winner=winner,
                conversation_id=str(conv_id)
            )
            results.append(result)
    
    print(f"Loaded {len(results)} conversations")
    return results


def generate_simulated_arena_data(n_battles: int = 10000) -> List[ArenaResult]:
    """
    Generate simulated Chatbot Arena battles based on known model rankings.
    Uses Bradley-Terry model with realistic Elo ratings from public leaderboard.
    """
    # Approximate Elo ratings from public Chatbot Arena leaderboard (as of early 2024)
    # Source: https://chat.lmsys.org/?leaderboard
    model_elos = {
        'gpt-4-turbo': 1280,
        'gpt-4': 1250,
        'claude-3-opus': 1245,
        'claude-3-sonnet': 1200,
        'gpt-3.5-turbo': 1105,
        'claude-2.1': 1115,
        'claude-2': 1100,
        'mistral-large': 1155,
        'gemini-pro': 1095,
        'llama-2-70b': 1070,
        'llama-2-13b': 1020,
        'mixtral-8x7b': 1110,
        'yi-34b': 1080,
        'vicuna-33b': 1050,
        'wizardlm-70b': 1055,
    }
    
    models = list(model_elos.keys())
    rng = np.random.default_rng(42)
    
    results = []
    for i in range(n_battles):
        # Sample two different models
        m1, m2 = rng.choice(models, size=2, replace=False)
        
        # Compute win probability using Bradley-Terry model
        elo1, elo2 = model_elos[m1], model_elos[m2]
        prob_m1_wins = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
        
        # Simulate outcome
        r = rng.random()
        if r < prob_m1_wins * 0.85:  # Clear win for m1
            winner = 'model_a'
        elif r < prob_m1_wins * 0.85 + (1 - prob_m1_wins) * 0.85:  # Clear win for m2
            winner = 'model_b'
        else:  # Tie (~15% of battles)
            winner = 'tie'
        
        results.append(ArenaResult(
            model_a=m1,
            model_b=m2,
            winner=winner,
            conversation_id=f"sim_{i}"
        ))
    
    print(f"Generated {len(results)} simulated Arena battles")
    return results


def get_model_statistics(results: List[ArenaResult]) -> Dict:
    """Get statistics about models in the dataset."""
    models = set()
    model_counts = defaultdict(int)
    model_wins = defaultdict(int)
    
    for r in results:
        models.add(r.model_a)
        models.add(r.model_b)
        model_counts[r.model_a] += 1
        model_counts[r.model_b] += 1
        
        if r.winner == 'model_a':
            model_wins[r.model_a] += 1
        elif r.winner == 'model_b':
            model_wins[r.model_b] += 1
    
    print(f"\n=== Dataset Statistics ===")
    print(f"Total conversations: {len(results)}")
    print(f"Unique models: {len(models)}")
    
    # Sort by win rate
    model_winrates = {}
    for m in models:
        if model_counts[m] > 0:
            model_winrates[m] = model_wins[m] / model_counts[m]
    
    sorted_models = sorted(model_winrates.items(), key=lambda x: -x[1])
    
    print(f"\nTop 15 models by win rate (min 50 battles):")
    for i, (model, wr) in enumerate(sorted_models[:15]):
        if model_counts[model] >= 50:
            print(f"  {i+1}. {model}: {wr:.3f} ({model_wins[model]}/{model_counts[model]})")
    
    return {
        'models': models,
        'model_counts': model_counts,
        'model_wins': model_wins,
        'model_winrates': model_winrates
    }


def filter_top_models(results: List[ArenaResult], min_battles: int = 100, top_n: int = 20) -> Tuple[List[ArenaResult], List[str]]:
    """Filter to only include top models with sufficient data."""
    model_counts = defaultdict(int)
    model_wins = defaultdict(int)
    
    for r in results:
        model_counts[r.model_a] += 1
        model_counts[r.model_b] += 1
        if r.winner == 'model_a':
            model_wins[r.model_a] += 1
        elif r.winner == 'model_b':
            model_wins[r.model_b] += 1
    
    # Get models with enough battles
    eligible_models = {m for m, c in model_counts.items() if c >= min_battles}
    
    # Sort by win rate and take top N
    model_winrates = {m: model_wins[m] / model_counts[m] for m in eligible_models}
    top_models = sorted(model_winrates.keys(), key=lambda m: -model_winrates[m])[:top_n]
    top_models_set = set(top_models)
    
    # Filter results to only include battles between top models
    filtered = [r for r in results if r.model_a in top_models_set and r.model_b in top_models_set]
    
    print(f"\nFiltered to {len(filtered)} battles between top {len(top_models)} models")
    return filtered, top_models


def create_interaction_logs(results: List[ArenaResult], model_to_id: Dict[str, int]) -> List[EpisodeLog]:
    """Convert Arena results to AgentRank interaction logs."""
    messages = []
    
    for i, r in enumerate(results):
        if r.model_a not in model_to_id or r.model_b not in model_to_id:
            continue
        
        # Determine scores based on winner
        if r.winner == 'model_a':
            score_a, score_b = 1.0, 0.0
        elif r.winner == 'model_b':
            score_a, score_b = 0.0, 1.0
        else:  # tie
            score_a, score_b = 0.5, 0.5
        
        # Create message record (model_a as "responder", model_b as "asker" for this interaction)
        mutual = MutualRating(
            answer_correctness=score_a,
            answer_usefulness=score_a,
            answer_overall=score_a,
            question_clarity=score_b,
            question_relevance=score_b,
            question_overall=score_b,
        )
        
        msg = MessageRecord(
            sender_id=r.model_a,
            receiver_id=r.model_b,
            content="",
            nanda_domain="chat",
            nanda_diagnosis="arena",
            timestamp=i,
            correctness=score_a,
            confidence_score=0.8,
            adopted=score_a > 0.5,
            responder_id=r.model_a,
            asker_id=r.model_b,
            mutual_rating=mutual,
        )
        messages.append(msg)
    
    return [EpisodeLog(episode_id="arena", messages=messages)]


def compute_elo_rankings(results: List[ArenaResult], models: List[str], k: float = 32.0) -> Dict[str, float]:
    """Compute Elo ratings from pairwise results."""
    elo = {m: 1500.0 for m in models}
    model_set = set(models)
    
    for r in results:
        if r.model_a not in model_set or r.model_b not in model_set:
            continue
        
        ra, rb = elo[r.model_a], elo[r.model_b]
        ea = 1 / (1 + 10 ** ((rb - ra) / 400))
        eb = 1 - ea
        
        if r.winner == 'model_a':
            sa, sb = 1.0, 0.0
        elif r.winner == 'model_b':
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5
        
        elo[r.model_a] += k * (sa - ea)
        elo[r.model_b] += k * (sb - eb)
    
    return elo


def compute_winrate_rankings(results: List[ArenaResult], models: List[str]) -> Dict[str, float]:
    """Compute simple win rate rankings."""
    wins = defaultdict(int)
    total = defaultdict(int)
    model_set = set(models)
    
    for r in results:
        if r.model_a not in model_set or r.model_b not in model_set:
            continue
        
        total[r.model_a] += 1
        total[r.model_b] += 1
        
        if r.winner == 'model_a':
            wins[r.model_a] += 1
        elif r.winner == 'model_b':
            wins[r.model_b] += 1
        else:
            wins[r.model_a] += 0.5
            wins[r.model_b] += 0.5
    
    return {m: wins[m] / total[m] if total[m] > 0 else 0.5 for m in models}


def compute_copeland_rankings(results: List[ArenaResult], models: List[str]) -> Dict[str, float]:
    """Compute Copeland scores from pairwise results."""
    # Count head-to-head wins
    h2h_wins = defaultdict(lambda: defaultdict(int))
    h2h_total = defaultdict(lambda: defaultdict(int))
    model_set = set(models)
    
    for r in results:
        if r.model_a not in model_set or r.model_b not in model_set:
            continue
        
        h2h_total[r.model_a][r.model_b] += 1
        h2h_total[r.model_b][r.model_a] += 1
        
        if r.winner == 'model_a':
            h2h_wins[r.model_a][r.model_b] += 1
        elif r.winner == 'model_b':
            h2h_wins[r.model_b][r.model_a] += 1
    
    # Copeland score = # opponents beaten - # opponents lost to
    copeland = {}
    for m in models:
        score = 0
        for opp in models:
            if opp == m:
                continue
            if h2h_total[m][opp] > 0:
                win_rate = h2h_wins[m][opp] / h2h_total[m][opp]
                if win_rate > 0.5:
                    score += 1
                elif win_rate < 0.5:
                    score -= 1
        copeland[m] = score
    
    return copeland


def normalized_kendall_tau(ranking1: List[str], ranking2: List[str]) -> float:
    """Compute normalized Kendall tau between two rankings."""
    # Convert to numeric ranks
    rank1 = {m: i for i, m in enumerate(ranking1)}
    rank2 = {m: i for i, m in enumerate(ranking2)}
    
    common = set(rank1.keys()) & set(rank2.keys())
    if len(common) < 2:
        return 0.5
    
    r1 = [rank1[m] for m in common]
    r2 = [rank2[m] for m in common]
    
    tau, _ = kendalltau(r1, r2)
    return (tau + 1) / 2  # Normalize to [0, 1]


def run_experiment(max_samples: int = None, min_battles: int = 100, top_n: int = 15, hf_token: str = None):
    """Run the full experiment."""
    print("=" * 70)
    print("CHATBOT ARENA EXPERIMENT: AgentRank vs Baselines")
    print("=" * 70)
    
    # Load data
    results = load_chatbot_arena_data(max_samples, hf_token)
    stats = get_model_statistics(results)
    
    # Filter to top models
    filtered_results, top_models = filter_top_models(results, min_battles, top_n)
    
    if len(filtered_results) < 100:
        print("ERROR: Not enough data after filtering. Try lower min_battles or higher top_n.")
        return
    
    model_to_id = {m: i for i, m in enumerate(top_models)}
    
    print(f"\n=== Running Ranking Algorithms ===")
    
    # 1. Compute Elo (reference ranking)
    start = time.perf_counter()
    elo_scores = compute_elo_rankings(filtered_results, top_models)
    elo_time = (time.perf_counter() - start) * 1000
    elo_ranking = sorted(top_models, key=lambda m: -elo_scores[m])
    print(f"Elo: {elo_time:.2f}ms")
    
    # 2. Compute Win Rate
    start = time.perf_counter()
    winrate_scores = compute_winrate_rankings(filtered_results, top_models)
    winrate_time = (time.perf_counter() - start) * 1000
    winrate_ranking = sorted(top_models, key=lambda m: -winrate_scores[m])
    print(f"WinRate: {winrate_time:.2f}ms")
    
    # 3. Compute Copeland
    start = time.perf_counter()
    copeland_scores = compute_copeland_rankings(filtered_results, top_models)
    copeland_time = (time.perf_counter() - start) * 1000
    copeland_ranking = sorted(top_models, key=lambda m: -copeland_scores[m])
    print(f"Copeland: {copeland_time:.2f}ms")
    
    # 4. Compute AgentRank
    start = time.perf_counter()
    logs = create_interaction_logs(filtered_results, model_to_id)
    agentrank_scores = compute_agentrank_v2(logs)
    agentrank_time = (time.perf_counter() - start) * 1000
    
    # Map back to model names
    agentrank_ranking = sorted(
        [m for m in top_models if m in agentrank_scores],
        key=lambda m: -agentrank_scores.get(m, 0)
    )
    print(f"AgentRank: {agentrank_time:.2f}ms")
    
    # Use Elo as ground truth (it's the standard for Chatbot Arena)
    print(f"\n=== Results (Elo as reference ranking) ===")
    print(f"\nElo Ranking (ground truth):")
    for i, m in enumerate(elo_ranking[:10]):
        print(f"  {i+1}. {m}: {elo_scores[m]:.1f}")
    
    print(f"\nAgentRank Ranking:")
    for i, m in enumerate(agentrank_ranking[:10]):
        score = agentrank_scores.get(m, 0)
        print(f"  {i+1}. {m}: {score:.4f}")
    
    # Compute correlations with Elo ranking
    tau_winrate = normalized_kendall_tau(elo_ranking, winrate_ranking)
    tau_copeland = normalized_kendall_tau(elo_ranking, copeland_ranking)
    tau_agentrank = normalized_kendall_tau(elo_ranking, agentrank_ranking)
    
    print(f"\n=== Correlation with Elo Ranking ===")
    print(f"  Method        | Kendall τ | Runtime (ms) | μs/battle")
    print(f"  " + "-" * 55)
    print(f"  Elo (ref)     | 1.000     | {elo_time:10.2f}   | {elo_time * 1000 / len(filtered_results):.2f}")
    print(f"  WinRate       | {tau_winrate:.3f}     | {winrate_time:10.2f}   | {winrate_time * 1000 / len(filtered_results):.2f}")
    print(f"  Copeland      | {tau_copeland:.3f}     | {copeland_time:10.2f}   | {copeland_time * 1000 / len(filtered_results):.2f}")
    print(f"  AgentRank     | {tau_agentrank:.3f}     | {agentrank_time:10.2f}   | {agentrank_time * 1000 / len(filtered_results):.2f}")
    
    # Show ranking differences
    print(f"\n=== Ranking Comparison (Top 10) ===")
    print(f"  Rank | Elo              | AgentRank        | WinRate          | Copeland")
    print(f"  " + "-" * 85)
    for i in range(min(10, len(elo_ranking))):
        elo_m = elo_ranking[i] if i < len(elo_ranking) else "-"
        ar_m = agentrank_ranking[i] if i < len(agentrank_ranking) else "-"
        wr_m = winrate_ranking[i] if i < len(winrate_ranking) else "-"
        cop_m = copeland_ranking[i] if i < len(copeland_ranking) else "-"
        print(f"  {i+1:4} | {elo_m:16} | {ar_m:16} | {wr_m:16} | {cop_m}")
    
    return {
        'elo_ranking': elo_ranking,
        'agentrank_ranking': agentrank_ranking,
        'winrate_ranking': winrate_ranking,
        'copeland_ranking': copeland_ranking,
        'tau_agentrank': tau_agentrank,
        'tau_winrate': tau_winrate,
        'tau_copeland': tau_copeland,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run AgentRank on Chatbot Arena data")
    parser.add_argument("--max-samples", type=int, default=None, help="Max conversations to load")
    parser.add_argument("--min-battles", type=int, default=100, help="Min battles per model")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top models to rank")
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token for gated datasets")
    args = parser.parse_args()
    
    run_experiment(
        max_samples=args.max_samples,
        min_battles=args.min_battles,
        top_n=args.top_n,
        hf_token=args.hf_token
    )
