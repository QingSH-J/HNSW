# HNSW

This project is a Python implementation of **HNSW (Hierarchical Navigable Small World)**, an index structure for approximate nearest neighbor search.

HNSW organizes vectors into a multi-layer graph:

- Layer 0 contains all nodes and performs the most detailed search.
- Higher layers contain fewer nodes and provide fast navigation.
- Search starts from the highest layer, greedily descends through the graph, and finally retrieves candidates from layer 0.

This implementation is intended mainly for learning and experimentation. The code includes detailed comments to make the algorithm easier to follow.

## Features

- Insert floating-point vectors of arbitrary dimensionality
- Search approximate nearest neighbors using squared Euclidean distance
- Configurable HNSW parameters:
  - `M`: maximum number of neighbors per node
  - `ef`: candidate list size during search and insertion
- Built-in smoke test in `hnsw.py`

## Project Structure

```text
.
├── hnsw.py
└── README.md
```

## Requirements

- Python 3.9+
- NumPy

Install dependencies:

```bash
pip install numpy
```

## Quick Start

Run the built-in example:

```bash
python hnsw.py
```

The script generates 1000 random 128-dimensional vectors, builds an HNSW index, and compares the HNSW results with brute-force nearest neighbors.

Example output:

```text
Building HNSW index with 1000 vectors of dimension 128 ...
Index built in 1.23s  |  layers: 3

Query results (top 5):
  HNSW        : [...]
  Brute force : [...]
  Recall@5   : ...
```

## Usage

```python
from hnsw import HNSW

index = HNSW(M=16, ef=50)

index.insert([0.1, 0.2, 0.3])
index.insert([0.2, 0.1, 0.4])
index.insert([0.9, 0.8, 0.7])

results = index.search([0.1, 0.2, 0.35], k=2)

print(results)
```

`search()` returns results sorted by distance:

```python
[(distance, node_id), ...]
```

Where:

- `distance` is the squared Euclidean distance between the query vector and the result vector.
- `node_id` is the automatically assigned vector ID, starting from `0`.

## API

### `HNSW(M=16, ef=50)`

Create an HNSW index.

| Parameter | Description |
| --- | --- |
| `M` | Maximum number of neighbors per node in upper layers. Larger values usually improve recall, but increase memory usage and build time. |
| `ef` | Number of candidate nodes kept during search and insertion. Larger values usually improve search quality, but make search slower. |

Layer 0 uses `M0 = M * 2` to keep the base graph more densely connected.

### `insert(vector)`

Insert a vector into the index.

```python
node_id = index.insert([0.1, 0.2, 0.3])
```

Returns the `node_id` of the inserted vector.

### `search(query, k=5)`

Search for the `k` nearest neighbors of a query vector.

```python
results = index.search([0.1, 0.2, 0.3], k=5)
```

Returns:

```python
list[tuple[float, int]]
```

Each result is a `(distance, node_id)` pair, sorted from nearest to farthest.

## Parameter Tips

- `M=8~32` is a common range. Larger values usually improve recall, but make the index larger.
- `ef=50~200` is a common range. Larger values usually improve search quality, but increase latency.
- To improve search accuracy, try increasing `ef` first.
- If the dataset becomes larger and graph connectivity is weak, try increasing `M`.

## Notes

- The distance function is currently fixed to squared Euclidean distance.
- This implementation focuses on clarity and the core HNSW idea, not large-scale performance optimization.
- Delete, update, serialization, and multi-threaded indexing are not implemented.
- Inserted vectors and query vectors should have the same dimensionality.

## License

No license has been specified yet. Add a clear license before publishing or using this project commercially.
