"""
Scalability under collusion experiment runner.

Evaluates how ranking methods scale when a fixed fraction of agents are colluders
that mutually inflate each other's scores and deflate honest agents.

Default scales: 200, 400, 800, 1000 agents.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from baselines.uniform_averaging import UniformAveraging
from baselines.basic_ucb import BasicUCB
from baselines.elo import OnlineElo
from baselines.copeland_dueling import CopelandDuelingBandits
from baselines.agentrank_online import AgentRankOnline

from synthetic.mallows_model import generate_task_rankings
from synthetic.score_generator import generate_scores

from metrics.kendall_tau import normalized_kendall_tau
from metrics.top_k_error import top_k_accuracy
from metrics.gre_agre import compute_agre


@dataclass
class CollusionConfig:
	num_agents: int
	num_tasks: int
	max_iterations: int
	mallows_phi: float
	noise_std: float
	seed: int
	colluder_ratio: float = 0.2
	collusion_boost: float = 25.0
	deflation_penalty: float = 20.0
	checkpoint_interval: int = 500


def create_methods(num_agents: int) -> Dict:
	return {
		"uniform_avg": UniformAveraging(num_agents),
		"basic_ucb": BasicUCB(num_agents, c=2.0),
		"online_elo": OnlineElo(num_agents, k=32),
		"copeland": CopelandDuelingBandits(num_agents),
		"agentrank": AgentRankOnline(num_agents, alpha=0.3),
	}


def apply_collusion(scores: Dict[int, float], colluders: set[int], boost: float, penalty: float) -> Dict[int, float]:
	"""
	Apply aggregate collusion pressure in O(N):
	- colluders receive a positive shift
	- honest agents receive a negative shift

	The shift strength scales with colluder ratio to reflect stronger coordinated
	influence when more raters are adversarial.
	"""
	adjusted = dict(scores)
	total = max(1, len(scores))
	colluder_ratio = len(colluders) / total
	colluder_shift = boost * colluder_ratio
	honest_shift = penalty * colluder_ratio

	for target in list(scores.keys()):
		if target in colluders:
			adjusted[target] = float(np.clip(adjusted[target] + colluder_shift, 0, 100))
		else:
			adjusted[target] = float(np.clip(adjusted[target] - honest_shift, 0, 100))

	return adjusted


def run_single_experiment(config: CollusionConfig) -> Dict:
	np.random.seed(config.seed)

	true_ranking = list(range(config.num_agents))
	np.random.shuffle(true_ranking)

	n_colluders = max(1, int(config.num_agents * config.colluder_ratio))
	colluders = set(true_ranking[-n_colluders:])

	task_rankings = generate_task_rankings(
		true_ranking,
		config.num_tasks,
		config.mallows_phi,
		seed=config.seed,
	)

	methods = create_methods(config.num_agents)

	checkpoints = list(range(config.checkpoint_interval, config.max_iterations + 1, config.checkpoint_interval))
	results = {
		"config": asdict(config),
		"n_colluders": n_colluders,
		"checkpoints": checkpoints,
		"methods": {name: {"tau_curve": [], "top3_curve": [], "top10_curve": []} for name in methods},
	}

	start = time.time()

	for t in range(config.max_iterations):
		task_idx = t % config.num_tasks
		task_ranking = task_rankings[task_idx]

		clean_scores = generate_scores(
			task_ranking,
			config.num_agents,
			noise_std=config.noise_std,
			seed=config.seed + t,
		)
		observed_scores = apply_collusion(clean_scores, colluders, config.collusion_boost, config.deflation_penalty)

		i, j = np.random.choice(list(observed_scores.keys()), 2, replace=False)
		score_i, score_j = observed_scores[i], observed_scores[j]

		methods["uniform_avg"].update_with_scores(i, j, score_i, score_j)
		methods["basic_ucb"].update(i, score_i)
		methods["basic_ucb"].update(j, score_j)
		methods["online_elo"].update_with_scores(i, j, score_i, score_j)

		if score_i > score_j:
			methods["copeland"].update(i, j, True)
		elif score_j > score_i:
			methods["copeland"].update(i, j, False)

		methods["agentrank"].update_with_scores(i, j, score_i, score_j)

		if (t + 1) in checkpoints:
			for name, method in methods.items():
				pred = method.get_ranking()
				tau = normalized_kendall_tau(true_ranking, pred)
				top3 = top_k_accuracy(true_ranking, pred, 3)
				top10 = top_k_accuracy(true_ranking, pred, 10)

				results["methods"][name]["tau_curve"].append(float(tau))
				results["methods"][name]["top3_curve"].append(float(top3))
				results["methods"][name]["top10_curve"].append(float(top10))

	def local_gre(tau_values: List[float], iters: List[int]) -> float:
		if len(tau_values) != len(iters) or len(tau_values) == 0:
			return 0.0
		if len(tau_values) == 1:
			return float(tau_values[0])
		area = 0.0
		for k in range(1, len(iters)):
			width = float(iters[k] - iters[k - 1])
			area += 0.5 * width * float(tau_values[k] + tau_values[k - 1])
		span = float(iters[-1] - iters[0])
		return float(area / span) if span > 0 else float(tau_values[-1])

	for name, metrics in results["methods"].items():
		metrics["gre"] = float(local_gre(metrics["tau_curve"], checkpoints))
		metrics["final_tau"] = float(metrics["tau_curve"][-1])
		metrics["final_top3"] = float(metrics["top3_curve"][-1])
		metrics["final_top10"] = float(metrics["top10_curve"][-1])

	baseline_gre = results["methods"]["uniform_avg"]["gre"]
	for metrics in results["methods"].values():
		metrics["agre"] = float(compute_agre(metrics["gre"], baseline_gre))

	results["runtime_seconds"] = time.time() - start
	return results


def main():
	parser = argparse.ArgumentParser(description="Run scalability under collusion experiments")
	parser.add_argument("--agents", type=int, nargs="+", default=[200, 400, 800, 1000])
	parser.add_argument("--iterations", type=int, default=2000)
	parser.add_argument("--phi", type=float, nargs="+", default=[0.1, 0.3, 0.6])
	parser.add_argument("--tasks", type=int, default=50)
	parser.add_argument("--seeds", type=int, default=3)
	parser.add_argument("--noise", type=float, default=20.0)
	parser.add_argument("--colluder-ratio", type=float, default=0.2)
	parser.add_argument("--collusion-boost", type=float, default=25.0)
	parser.add_argument("--deflation-penalty", type=float, default=20.0)
	parser.add_argument("--checkpoint", type=int, default=500)
	parser.add_argument("--output", type=str, default="results/scalability_collusion_results.json")
	args = parser.parse_args()

	all_results = {}
	exp_id = 0

	print("=" * 72)
	print("SCALABILITY UNDER COLLUSION")
	print("=" * 72)
	print(f"Agents: {args.agents}")
	print(f"Colluder ratio: {args.colluder_ratio:.2f}")
	print(f"Iterations: {args.iterations}, Tasks: {args.tasks}, Seeds: {args.seeds}")
	print(f"Phi: {args.phi}")

	for n_agents in args.agents:
		for phi in args.phi:
			for seed in range(args.seeds):
				cfg = CollusionConfig(
					num_agents=n_agents,
					num_tasks=args.tasks,
					max_iterations=args.iterations,
					mallows_phi=phi,
					noise_std=args.noise,
					seed=seed,
					colluder_ratio=args.colluder_ratio,
					collusion_boost=args.collusion_boost,
					deflation_penalty=args.deflation_penalty,
					checkpoint_interval=args.checkpoint,
				)
				print(f"Running exp {exp_id}: N={n_agents}, phi={phi}, seed={seed}")
				all_results[str(exp_id)] = run_single_experiment(cfg)
				exp_id += 1

	output_path = Path(__file__).parent / args.output
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with open(output_path, "w", encoding="utf-8") as f:
		json.dump(all_results, f, indent=2)

	print(f"\nResults saved to {output_path}")

	print("\n" + "=" * 72)
	print("SUMMARY (mean final Kendall tau across phi,seeds)")
	print("=" * 72)
	print(f"{'Agents':<10} {'UniformAvg':<12} {'OnlineElo':<12} {'Copeland':<12} {'AgentRank':<12}")
	print("-" * 72)

	for n_agents in args.agents:
		by_method = {"uniform_avg": [], "online_elo": [], "copeland": [], "agentrank": []}
		for res in all_results.values():
			if res["config"]["num_agents"] != n_agents:
				continue
			for m in by_method:
				by_method[m].append(res["methods"][m]["final_tau"])

		ua = np.mean(by_method["uniform_avg"]) if by_method["uniform_avg"] else float("nan")
		elo = np.mean(by_method["online_elo"]) if by_method["online_elo"] else float("nan")
		cop = np.mean(by_method["copeland"]) if by_method["copeland"] else float("nan")
		ar = np.mean(by_method["agentrank"]) if by_method["agentrank"] else float("nan")
		print(f"{n_agents:<10} {ua:<12.3f} {elo:<12.3f} {cop:<12.3f} {ar:<12.3f}")


if __name__ == "__main__":
	main()
