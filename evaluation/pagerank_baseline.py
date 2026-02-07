from __future__ import annotations

from typing import Dict

import numpy as np

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None


def run_weighted_pagerank(graph, damping: float = 0.85) -> Dict[str, float]:
    if nx is None:
        return {node: 1.0 for node in graph}
    try:
        return nx.pagerank(graph, alpha=damping, weight="weight")
    except Exception:
        try:
            return nx.pagerank(graph, alpha=damping, weight="weight", max_iter=1000)
        except Exception:
            nodes = list(graph.nodes())
            n = len(nodes)
            if n == 0:
                return {}
            index = {node: i for i, node in enumerate(nodes)}
            mat = np.zeros((n, n), dtype=float)
            for u, v, data in graph.edges(data=True):
                i = index[u]
                j = index[v]
                mat[i, j] += float(data.get("weight", 1.0))

            out_weight = mat.sum(axis=1)
            for i in range(n):
                if out_weight[i] > 0:
                    mat[i, :] /= out_weight[i]
                else:
                    mat[i, :] = 1.0 / n

            rank = np.full(n, 1.0 / n, dtype=float)
            for _ in range(2000):
                new_rank = (1 - damping) / n + damping * rank.dot(mat)
                if np.linalg.norm(new_rank - rank, ord=1) < 1e-8:
                    rank = new_rank
                    break
                rank = new_rank
            return {node: float(rank[index[node]]) for node in nodes}
