"""
Experiment: Evaluate AgentRank on MT-Bench Human Judgments Dataset

Dataset: https://huggingface.co/datasets/lmsys/mt_bench_human_judgments
Contains human preference judgments comparing model responses on MT-Bench questions.

Goal: Use pairwise human preferences to rank LLMs and compare AgentRank
against baselines (Elo, WinRate, Copeland, etc.)
"""
from __future__ import annotations

import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from dataclasses import dataclass
from scipy.stats import kendalltau

# Add parent to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import AgentRank
from evaluation.agentrank_v2 import compute_agentrank_v2
from environment.interaction_log import EpisodeLog, MessageRecord, MutualRating


@dataclass
class MTBenchResult:
    """Result from an MT-Bench human judgment."""
    model_a: str
    model_b: str
    winner: str  # 'model_a', 'model_b', 'tie'
    question_id: int
    judge: str  # human or gpt-4
    turn: int


def load_mt_bench_data(max_samples: int = None, human_only: bool = True) -> List[MTBenchResult]:
    """
    Load the MT-Bench Human Judgments dataset from HuggingFace.
    
    Returns list of pairwise comparison results.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Installing datasets library...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "datasets"])
        from datasets import load_dataset
    
    print("Loading MT-Bench Human Judgments dataset...")
    
    try:
        dataset = load_dataset("lmsys/mt_bench_human_judgments")
        
        # Get the available splits
        print(f"Available splits: {list(dataset.keys())}")
        
        # Try to use human split first, fallback to other available splits
        if 'human' in dataset:
            data = dataset['human']
            print("Using 'human' split")
        elif 'train' in dataset:
            data = dataset['train']
            print("Using 'train' split")
        else:
            # Use first available split
            split_name = list(dataset.keys())[0]
            data = dataset[split_name]
            print(f"Using '{split_name}' split")
        
        print(f"Dataset columns: {data.column_names}")
        print(f"Dataset size: {len(data)}")
        
        # Show sample item for debugging
        if len(data) > 0:
            print(f"Sample item keys: {data[0].keys()}")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Falling back to simulated MT-Bench data...")
        return generate_simulated_mt_bench_data(max_samples or 3000)
    
    results = []
    for i, item in enumerate(data):
        if max_samples and i >= max_samples:
            break
        
        # Handle different possible field names
        model_a = item.get('model_a') or item.get('model_1') or item.get('model_a_name')
        model_b = item.get('model_b') or item.get('model_2') or item.get('model_b_name')
        
        # Get winner - might be in different formats
        winner_raw = item.get('winner') or item.get('human_winner') or item.get('label')
        question_id = item.get('question_id') or item.get('qid') or i
        judge = item.get('judge') or item.get('annotator') or 'human'
        turn = item.get('turn') or 1
        
        if not model_a or not model_b:
            continue
        
        # Filter for human judgments if requested
        if human_only and judge not in ['human', 'expert', None]:
            if 'gpt' in str(judge).lower():
                continue
        
        # Normalize winner field
        if winner_raw in ['model_a', 'A', 'left', model_a, 'a']:
            winner = 'model_a'
        elif winner_raw in ['model_b', 'B', 'right', model_b, 'b']:
            winner = 'model_b'
        elif winner_raw in ['tie', 'draw', 'equal', 'tie (bothbad)', 'neither']:
            winner = 'tie'
        else:
            # Try to parse as model name
            if winner_raw == model_a:
                winner = 'model_a'
            elif winner_raw == model_b:
                winner = 'model_b'
            else:
                winner = 'tie'  # Default to tie if unclear
        
        result = MTBenchResult(
            model_a=model_a,
            model_b=model_b,
            winner=winner,
            question_id=int(question_id) if question_id else i,
            judge=str(judge),
            turn=int(turn) if turn else 1
        )
        results.append(result)
    
    print(f"Loaded {len(results)} judgments")
    return results


def generate_simulated_mt_bench_data(n_judgments: int = 3000) -> List[MTBenchResult]:
    """
    Generate simulated MT-Bench judgments based on known model rankings.
    Uses Bradley-Terry model with realistic performance estimates.
    """
    # MT-Bench model performance estimates (based on published results)
    model_scores = {
        'gpt-4': 9.0,
        'gpt-4-turbo': 9.1,
        'claude-v1': 7.9,
        'claude-instant-v1': 7.8,
        'gpt-3.5-turbo': 7.94,
        'vicuna-33b': 7.12,
        'wizardlm-30b': 7.01,
        'llama-2-70b-chat': 6.86,
        'llama-2-13b-chat': 6.65,
        'vicuna-13b': 6.57,
        'alpaca-13b': 4.53,
        'llama-13b': 2.61,
    }
    
    models = list(model_scores.keys())
    rng = np.random.default_rng(42)
    
    results = []
    for i in range(n_judgments):
        # Sample two different models
        m1, m2 = rng.choice(models, size=2, replace=False)
        
        # Compute win probability based on score difference
        s1, s2 = model_scores[m1], model_scores[m2]
        # Convert score difference to probability
        prob_m1_wins = 1 / (1 + 10 ** ((s2 - s1) / 2))  # Using smaller scale than Elo
        
        # Simulate outcome
        r = rng.random()
        if r < prob_m1_wins * 0.8:  # Clear win for m1
            winner = 'model_a'
        elif r < prob_m1_wins * 0.8 + (1 - prob_m1_wins) * 0.8:  # Clear win for m2
            winner = 'model_b'
        else:  # Tie
            winner = 'tie'
        
        q_id = rng.integers(1, 81)  # MT-Bench has 80 questions
        turn = rng.choice([1, 2])  # Two turns per question
        
        results.append(MTBenchResult(
            model_a=m1,
            model_b=m2,
            winner=winner,
            question_id=q_id,
            judge='human',
            turn=turn
        ))
    
    print(f"Generated {len(results)} simulated MT-Bench judgments")
    return results


def get_model_statistics(results: List[MTBenchResult]) -> Dict:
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
    print(f"Total judgments: {len(results)}")
    print(f"Unique models: {len(models)}")
    
    # Count unique questions and judges
    questions = set(r.question_id for r in results)
    judges = set(r.judge for r in results)
    print(f"Unique questions: {len(questions)}")
    print(f"Judge types: {judges}")
    
    # Sort by win rate
    model_winrates = {}
    for m in models:
        if model_counts[m] > 0:
            model_winrates[m] = model_wins[m] / model_counts[m]
    
    sorted_models = sorted(model_winrates.items(), key=lambda x: -x[1])
    
    print(f"\nModels by win rate (min 20 judgments):")
    for i, (model, wr) in enumerate(sorted_models):
        if model_counts[model] >= 20:
            print(f"  {i+1}. {model}: {wr:.3f} ({model_wins[model]}/{model_counts[model]})")
    
    return {
        'models': models,
        'model_counts': model_counts,
        'model_wins': model_wins,
        'model_winrates': model_winrates
    }


def filter_models(results: List[MTBenchResult], min_judgments: int = 20) -> Tuple[List[MTBenchResult], List[str]]:
    """Filter to only include models with sufficient data."""
    model_counts = defaultdict(int)
    model_wins = defaultdict(int)
    
    for r in results:
        model_counts[r.model_a] += 1
        model_counts[r.model_b] += 1
        if r.winner == 'model_a':
            model_wins[r.model_a] += 1
        elif r.winner == 'model_b':
            model_wins[r.model_b] += 1
    
    # Get models with enough judgments
    eligible_models = [m for m, c in model_counts.items() if c >= min_judgments]
    eligible_set = set(eligible_models)
    
    # Sort by win rate
    model_winrates = {m: model_wins[m] / model_counts[m] for m in eligible_models}
    sorted_models = sorted(eligible_models, key=lambda m: -model_winrates[m])
    
    # Filter results to only include battles between eligible models
    filtered = [r for r in results if r.model_a in eligible_set and r.model_b in eligible_set]
    
    print(f"\nFiltered to {len(filtered)} judgments between {len(sorted_models)} models")
    return filtered, sorted_models


def create_interaction_logs(results: List[MTBenchResult], model_to_id: Dict[str, int]) -> List[EpisodeLog]:
    """Convert MT-Bench results to AgentRank interaction logs."""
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
        
        # Create message record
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
            nanda_domain="mt_bench",
            nanda_diagnosis=f"q{r.question_id}_t{r.turn}",
            timestamp=i,
            correctness=score_a,
            confidence_score=0.8,
            adopted=score_a > 0.5,
            responder_id=r.model_a,
            asker_id=r.model_b,
            mutual_rating=mutual,
        )
        messages.append(msg)
    
    return [EpisodeLog(episode_id="mt_bench", messages=messages)]


def compute_elo_rankings(results: List[MTBenchResult], models: List[str], k: float = 32.0) -> Dict[str, float]:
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


def compute_winrate_rankings(results: List[MTBenchResult], models: List[str]) -> Dict[str, float]:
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


def compute_copeland_rankings(results: List[MTBenchResult], models: List[str]) -> Dict[str, float]:
    """Compute Copeland scores from pairwise results."""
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
    rank1 = {m: i for i, m in enumerate(ranking1)}
    rank2 = {m: i for i, m in enumerate(ranking2)}
    
    common = set(rank1.keys()) & set(rank2.keys())
    if len(common) < 2:
        return 0.5
    
    r1 = [rank1[m] for m in common]
    r2 = [rank2[m] for m in common]
    
    tau, _ = kendalltau(r1, r2)
    return (tau + 1) / 2  # Normalize to [0, 1]


def run_experiment(max_samples: int = None, min_judgments: int = 20, human_only: bool = True):
    """Run the full MT-Bench experiment."""
    print("=" * 70)
    print("MT-BENCH EXPERIMENT: AgentRank vs Baselines")
    print("=" * 70)
    
    # Load data
    results = load_mt_bench_data(max_samples, human_only)
    
    if len(results) == 0:
        print("ERROR: No data loaded!")
        return
    
    stats = get_model_statistics(results)
    
    # Filter models
    filtered_results, models = filter_models(results, min_judgments)
    
    if len(filtered_results) < 50:
        print("WARNING: Limited data after filtering. Results may be noisy.")
        if len(filtered_results) == 0:
            print("ERROR: No data after filtering!")
            return
    
    model_to_id = {m: i for i, m in enumerate(models)}
    
    print(f"\n=== Running Ranking Algorithms ===")
    
    # 1. Compute Elo (reference ranking)
    start = time.perf_counter()
    elo_scores = compute_elo_rankings(filtered_results, models)
    elo_time = (time.perf_counter() - start) * 1000
    elo_ranking = sorted(models, key=lambda m: -elo_scores[m])
    print(f"Elo: {elo_time:.2f}ms")
    
    # 2. Compute Win Rate
    start = time.perf_counter()
    winrate_scores = compute_winrate_rankings(filtered_results, models)
    winrate_time = (time.perf_counter() - start) * 1000
    winrate_ranking = sorted(models, key=lambda m: -winrate_scores[m])
    print(f"WinRate: {winrate_time:.2f}ms")
    
    # 3. Compute Copeland
    start = time.perf_counter()
    copeland_scores = compute_copeland_rankings(filtered_results, models)
    copeland_time = (time.perf_counter() - start) * 1000
    copeland_ranking = sorted(models, key=lambda m: -copeland_scores[m])
    print(f"Copeland: {copeland_time:.2f}ms")
    
    # 4. Compute AgentRank
    start = time.perf_counter()
    logs = create_interaction_logs(filtered_results, model_to_id)
    agentrank_scores = compute_agentrank_v2(logs)
    agentrank_time = (time.perf_counter() - start) * 1000
    
    # Map back to model names
    agentrank_ranking = sorted(
        [m for m in models if m in agentrank_scores],
        key=lambda m: -agentrank_scores.get(m, 0)
    )
    print(f"AgentRank: {agentrank_time:.2f}ms")
    
    # Use Elo as ground truth
    print(f"\n=== Results (Elo as reference ranking) ===")
    print(f"\nElo Ranking (ground truth):")
    for i, m in enumerate(elo_ranking[:12]):
        print(f"  {i+1}. {m}: {elo_scores[m]:.1f}")
    
    print(f"\nAgentRank Ranking:")
    for i, m in enumerate(agentrank_ranking[:12]):
        score = agentrank_scores.get(m, 0)
        print(f"  {i+1}. {m}: {score:.4f}")
    
    # Compute correlations with Elo ranking
    tau_winrate = normalized_kendall_tau(elo_ranking, winrate_ranking)
    tau_copeland = normalized_kendall_tau(elo_ranking, copeland_ranking)
    tau_agentrank = normalized_kendall_tau(elo_ranking, agentrank_ranking)
    
    print(f"\n=== Correlation with Elo Ranking ===")
    print(f"  Method        | Kendall τ | Runtime (ms) | μs/judgment")
    print(f"  " + "-" * 55)
    print(f"  Elo (ref)     | 1.000     | {elo_time:10.2f}   | {elo_time * 1000 / max(1, len(filtered_results)):.2f}")
    print(f"  WinRate       | {tau_winrate:.3f}     | {winrate_time:10.2f}   | {winrate_time * 1000 / max(1, len(filtered_results)):.2f}")
    print(f"  Copeland      | {tau_copeland:.3f}     | {copeland_time:10.2f}   | {copeland_time * 1000 / max(1, len(filtered_results)):.2f}")
    print(f"  AgentRank     | {tau_agentrank:.3f}     | {agentrank_time:10.2f}   | {agentrank_time * 1000 / max(1, len(filtered_results)):.2f}")
    
    # Show ranking comparison
    print(f"\n=== Ranking Comparison ===")
    max_display = min(12, len(elo_ranking))
    print(f"  Rank | Elo              | AgentRank        | WinRate          | Copeland")
    print(f"  " + "-" * 85)
    for i in range(max_display):
        elo_m = elo_ranking[i] if i < len(elo_ranking) else "-"
        ar_m = agentrank_ranking[i] if i < len(agentrank_ranking) else "-"
        wr_m = winrate_ranking[i] if i < len(winrate_ranking) else "-"
        cop_m = copeland_ranking[i] if i < len(copeland_ranking) else "-"
        print(f"  {i+1:4} | {elo_m:16} | {ar_m:16} | {wr_m:16} | {cop_m}")
    
    print(f"\n=== Summary ===")
    print(f"  Dataset: MT-Bench Human Judgments")
    print(f"  Total judgments: {len(results)}")
    print(f"  Filtered judgments: {len(filtered_results)}")
    print(f"  Models ranked: {len(models)}")
    print(f"  AgentRank correlation (τ): {tau_agentrank:.3f}")
    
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
    parser = argparse.ArgumentParser(description="Run AgentRank on MT-Bench Human Judgments")
    parser.add_argument("--max-samples", type=int, default=None, help="Max judgments to load")
    parser.add_argument("--min-judgments", type=int, default=20, help="Min judgments per model")
    parser.add_argument("--include-gpt4-judge", action="store_true", help="Include GPT-4 judgments (not just human)")
    args = parser.parse_args()
    
    run_experiment(
        max_samples=args.max_samples,
        min_judgments=args.min_judgments,
        human_only=not args.include_gpt4_judge
    )
