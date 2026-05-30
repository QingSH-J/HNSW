from __future__ import annotations

import heapq
import math
import random
from collections import defaultdict

import numpy as np


class HNSW:
    """
    Hierarchical Navigable Small World (HNSW) index for approximate nearest neighbor search.

    The index builds a multi-layer graph where:
      - Layer 0 contains all nodes (densest layer, used for precise search)
      - Higher layers contain fewer nodes (sparser, used for fast navigation)

    On insertion, each node is randomly assigned a maximum layer level.
    Edges connect each node to its M closest neighbors within each layer.
    Search starts from the top layer and greedily descends, narrowing the
    candidate set at each level until reaching layer 0.

    Parameters
    ----------
    M : int
        Maximum number of neighbors per node in layers 1 and above.
        Higher M → better recall, more memory, slower inserts.
        Typical values: 8–32. Default: 16.
    ef : int
        Size of the dynamic candidate list during search and insert.
        Higher ef → better recall, slower search.
        Typical values: 50–200. Default: 50.
    """

    def __init__(self, M: int = 16, ef: int = 50):
        self.M = M
        self.M0 = M * 2           # Layer 0 allows twice as many neighbors for denser connectivity
        self.ef = ef
        self.ml = 1.0 / math.log(M)  # Level generation factor: controls how sparse upper layers are

        self.vectors: list[np.ndarray] = []      # vectors[i] stores the raw vector for node i
        self.graphs: list[defaultdict] = []      # graphs[layer][node_id] = set of neighbor node_ids
        self.entry_point: int | None = None      # Node id of the current top-level entry point
        self.max_level: int = -1                 # Highest layer that currently exists in the index

    # ------------------------------------------------------------------
    # Distance
    # ------------------------------------------------------------------

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute squared Euclidean distance between two vectors.

        Squared distance is used instead of true Euclidean distance because
        it avoids an expensive sqrt while preserving the ordering needed for
        nearest-neighbor comparisons.
        """
        diff = a - b
        return float(np.dot(diff, diff))

    # ------------------------------------------------------------------
    # Level assignment
    # ------------------------------------------------------------------

    def _random_level(self) -> int:
        """
        Sample the maximum layer for a new node.

        Uses an exponentially decaying probability so that:
          - Most nodes land on layer 0 only
          - A few nodes reach layer 1
          - Very few reach layer 2 or above

        This mimics a skip-list distribution and keeps upper layers sparse,
        which is what enables fast top-down navigation.
        """
        return int(-math.log(random.random()) * self.ml)

    # ------------------------------------------------------------------
    # Core search primitive
    # ------------------------------------------------------------------

    def _search_layer(
        self,
        query: np.ndarray,
        entry_points: list[tuple[float, int]],
        ef: int,
        layer: int,
    ) -> list[tuple[float, int]]:
        """
        Greedy best-first search within a single layer of the graph.

        Starting from one or more entry points, the algorithm expands the
        closest unvisited node at each step, adding its neighbors to both
        the exploration frontier (candidates) and the result set, until no
        candidate can improve the current result set.

        Parameters
        ----------
        query        : The vector we are searching for.
        entry_points : Initial nodes to start from, as (distance, node_id) pairs.
        ef           : Maximum number of candidates to keep in the result set.
        layer        : Which graph layer to search in.

        Returns
        -------
        list of (distance, node_id) sorted closest-first, length ≤ ef.

        Data structures
        ---------------
        candidates  min-heap  — nodes waiting to be expanded; pop gives closest node
        result      max-heap  — best ef nodes found so far; top gives the worst one
                               (stored as negative distances so Python's min-heap
                               behaves like a max-heap)
        visited     set       — nodes already seen; prevents re-processing
        """
        graph = self.graphs[layer]

        # Mark all entry points as visited upfront
        visited: set[int] = {nid for _, nid in entry_points}

        # Both heaps start with the same entry points
        candidates: list[tuple[float, int]] = list(entry_points)
        heapq.heapify(candidates)

        # Result stored with negated distances to simulate a max-heap
        result: list[tuple[float, int]] = [(-d, nid) for d, nid in entry_points]
        heapq.heapify(result)

        while candidates:
            # Pick the closest unexplored node
            c_dist, c_id = heapq.heappop(candidates)

            # The worst distance currently in our result set
            worst_result_dist = -result[0][0]

            # Termination: if even the closest candidate is farther than the
            # worst result we already have, expanding further cannot improve
            # the result set — stop early.
            if c_dist > worst_result_dist:
                break

            # Expand all neighbors of the current node
            for neighbor_id in graph.get(c_id, set()):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)

                neighbor_dist = self._distance(query, self.vectors[neighbor_id])
                worst_result_dist = -result[0][0]

                # Accept this neighbor if the result set is not full yet,
                # or if it is closer than the current worst result
                if len(result) < ef or neighbor_dist < worst_result_dist:
                    heapq.heappush(candidates, (neighbor_dist, neighbor_id))
                    heapq.heappush(result, (-neighbor_dist, neighbor_id))

                    # Evict the worst element when result exceeds ef
                    if len(result) > ef:
                        heapq.heappop(result)

        # Convert back to positive distances and return sorted closest-first
        return sorted((-d, nid) for d, nid in result)

    # ------------------------------------------------------------------
    # Neighbor selection
    # ------------------------------------------------------------------

    def _select_neighbors(
        self,
        candidates: list[tuple[float, int]],
        M: int,
    ) -> list[int]:
        """
        Select the best M neighbors from a sorted candidate list.

        This is the simple greedy variant: just take the M closest nodes.
        The original paper also describes a heuristic variant that improves
        graph connectivity by preferring neighbors that are close to the new
        node but far from each other — useful at large scale, omitted here
        for clarity.

        Parameters
        ----------
        candidates : (distance, node_id) pairs, sorted closest-first.
        M          : Maximum neighbors to select.

        Returns
        -------
        List of node_ids for the chosen neighbors.
        """
        return [nid for _, nid in candidates[:M]]

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------

    def insert(self, vector: list[float]) -> int:
        """
        Insert a new vector into the HNSW index.

        Steps
        -----
        1. Assign the new node a random maximum layer.
        2. From the global entry point, greedily descend through layers
           above the new node's level, tracking the closest node seen
           (ef=1 — we only need a good starting point, not a full result).
        3. From the new node's top layer down to layer 0, run a wider
           search (ef=self.ef) to find the best neighbors, then wire
           bidirectional edges. Prune any neighbor whose degree exceeds M.
        4. If the new node's level exceeds the current maximum, promote it
           to be the new global entry point.

        Parameters
        ----------
        vector : Raw vector to insert (any float sequence).

        Returns
        -------
        node_id of the newly inserted node.
        """
        vec = np.array(vector, dtype=np.float32)
        node_id = len(self.vectors)
        self.vectors.append(vec)

        # Randomly decide how many layers this node participates in
        node_level = self._random_level()

        # Extend the graph list if new layers are needed
        while len(self.graphs) <= node_level:
            self.graphs.append(defaultdict(set))

        # First node: becomes the entry point with no edges to add
        if self.entry_point is None:
            self.entry_point = node_id
            self.max_level = node_level
            return node_id

        # Initial entry point for the top-down traversal
        ep: list[tuple[float, int]] = [
            (self._distance(vec, self.vectors[self.entry_point]), self.entry_point)
        ]
        current_layer = self.max_level

        # Phase 1 — layers above the new node's level
        # Use ef=1: we just need a good landing point, not a full neighbor list
        for layer in range(current_layer, node_level, -1):
            ep = self._search_layer(vec, ep, ef=1, layer=layer)
            ep = [ep[0]]  # Keep only the single closest node as the next entry

        # Phase 2 — layers from node_level down to 0
        # Use full ef: find proper neighbors and wire edges
        for layer in range(min(node_level, current_layer), -1, -1):
            candidates = self._search_layer(vec, ep, ef=self.ef, layer=layer)

            # Layer 0 allows more neighbors (M0 = 2*M) for denser base connectivity
            M_layer = self.M0 if layer == 0 else self.M
            neighbors = self._select_neighbors(candidates, M_layer)

            # Add bidirectional edges between the new node and each chosen neighbor
            for neighbor_id in neighbors:
                self.graphs[layer][node_id].add(neighbor_id)
                self.graphs[layer][neighbor_id].add(node_id)

                # Prune the neighbor's edge list if it now exceeds M_layer
                # Keep only the M_layer closest connections
                if len(self.graphs[layer][neighbor_id]) > M_layer:
                    neighbor_vec = self.vectors[neighbor_id]
                    pruned = sorted(
                        (self._distance(neighbor_vec, self.vectors[nid]), nid)
                        for nid in self.graphs[layer][neighbor_id]
                    )
                    self.graphs[layer][neighbor_id] = {
                        nid for _, nid in pruned[:M_layer]
                    }

            # The result of this layer's search becomes the entry for the next layer down
            ep = candidates

        # Promote this node to global entry point if it reaches a new highest layer
        if node_level > self.max_level:
            self.entry_point = node_id
            self.max_level = node_level

        return node_id

    # ------------------------------------------------------------------
    # Public search
    # ------------------------------------------------------------------

    def search(self, query: list[float], k: int = 5) -> list[tuple[float, int]]:
        """
        Find the k approximate nearest neighbors of a query vector.

        The search mirrors the insertion traversal:
          - Descend from the top layer to layer 1 with ef=1 (fast navigation)
          - Search layer 0 with ef=max(self.ef, k) (precise retrieval)

        Parameters
        ----------
        query : Query vector.
        k     : Number of nearest neighbors to return.

        Returns
        -------
        List of (distance, node_id) pairs sorted closest-first, length ≤ k.
        """
        if self.entry_point is None:
            return []

        vec = np.array(query, dtype=np.float32)

        # Start from the global entry point
        ep: list[tuple[float, int]] = [
            (self._distance(vec, self.vectors[self.entry_point]), self.entry_point)
        ]

        # Fast greedy descent through upper layers (ef=1)
        for layer in range(self.max_level, 0, -1):
            ep = self._search_layer(vec, ep, ef=1, layer=layer)
            ep = [ep[0]]

        # Full search at layer 0 with a wide candidate pool
        candidates = self._search_layer(vec, ep, ef=max(self.ef, k), layer=0)

        return candidates[:k]


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    DIM = 128
    N = 1000
    K = 5

    print(f"Building HNSW index with {N} vectors of dimension {DIM} ...")
    hnsw = HNSW(M=16, ef=50)

    np.random.seed(42)
    data = np.random.rand(N, DIM).astype(np.float32)

    t0 = time.time()
    for vec in data:
        hnsw.insert(vec.tolist())
    build_time = time.time() - t0
    print(f"Index built in {build_time:.2f}s  |  layers: {hnsw.max_level + 1}")

    # Run a search
    query = np.random.rand(DIM).astype(np.float32)

    t0 = time.time()
    hnsw_results = hnsw.search(query.tolist(), k=K)
    hnsw_time = (time.time() - t0) * 1000

    # Brute-force ground truth
    t0 = time.time()
    brute = sorted(
        (float(np.sum((query - data[i]) ** 2)), i) for i in range(N)
    )[:K]
    brute_time = (time.time() - t0) * 1000

    # Recall: how many of HNSW's results appear in brute-force top-k
    hnsw_ids = {nid for _, nid in hnsw_results}
    brute_ids = {nid for _, nid in brute}
    recall = len(hnsw_ids & brute_ids) / K

    print(f"\nQuery results (top {K}):")
    print(f"  HNSW        : {[nid for _, nid in hnsw_results]}  ({hnsw_time:.2f} ms)")
    print(f"  Brute force : {[nid for _, nid in brute]}  ({brute_time:.2f} ms)")
    print(f"  Recall@{K}   : {recall * 100:.0f}%")