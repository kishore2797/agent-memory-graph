# agent-memory-graph

[![CI](https://github.com/kishore2797/agent-memory-graph/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Zero-dependency **Python 3** (`sqlite3`) episodic + entity-relation graph memory store for AI agents with tenant/session isolation, exponential temporal decay scoring, BFS multi-hop entity recall, and near-duplicate memory consolidation.

---

## Architecture

```mermaid
flowchart LR
  Agent["AI Agent Session<br/>(tenant_id · session_id)"] --> Add["add_episode() / add_triple()<br/>(SHA-256 Exact Dedup)"]
  Add --> DB["SQLite Store<br/>episodes · episode_entities · triples"]
  DB --> Decay["recall_episodes()<br/>Lexical Overlap × Exponential Decay"]
  DB --> BFS["bfs_recall()<br/>Multi-Hop Entity & Triple Traversal"]
  DB --> Merge["consolidate_memories()<br/>Jaccard Clustering & Entity Preservation"]
```

---

## Usage

### Python API

```python
from src.memory_graph import MemoryGraph

graph = MemoryGraph(":memory:")
graph.add_episode(
    tenant_id="acme",
    session_id="sess-1",
    content="Alice leads Project_Orion targeting EdgeCluster telemetry.",
    entities=("Alice", "Project_Orion", "EdgeCluster"),
    triples=(
        ("Alice", "leads", "Project_Orion"),
        ("Project_Orion", "deploys_to", "EdgeCluster"),
    ),
)

hits = graph.recall_episodes("acme", "Project_Orion telemetry")
bfs = graph.bfs_recall("acme", ["Alice"], max_hops=2)
graph.consolidate_memories("acme", similarity_threshold=0.72)
graph.close()
```

### CLI Demo

```bash
python3 -m src.cli --format markdown
python3 -m src.cli --format json
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

[MIT](./LICENSE)
