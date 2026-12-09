"""CLI demo showcasing episodic decay recall, multi-hop BFS entity recall, and consolidation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from .memory_graph import MemoryGraph


def run_demo() -> dict:
    """Populate a sample multi-tenant graph, consolidate duplicates, and run recall + BFS."""
    graph = MemoryGraph(":memory:")
    try:
        base_ts = 1_700_000_000.0

        # Tenant acme: episodes with near-duplicates + multi-hop relations
        graph.add_episode(
            tenant_id="acme",
            session_id="sess-1",
            content="Alice leads Project_Orion targeting EdgeCluster telemetry.",
            entities=("Alice", "Project_Orion", "EdgeCluster"),
            triples=(
                ("Alice", "leads", "Project_Orion"),
                ("Project_Orion", "deploys_to", "EdgeCluster"),
            ),
            importance=1.5,
            timestamp_s=base_ts - 72_000.0,
        )
        graph.add_episode(
            tenant_id="acme",
            session_id="sess-1",
            content="Alice leads Project_Orion targeting EdgeCluster telemetry workloads.",
            entities=("Alice", "Project_Orion", "EdgeCluster"),
            importance=1.2,
            timestamp_s=base_ts - 3_600.0,
        )
        graph.add_episode(
            tenant_id="acme",
            session_id="sess-1",
            content="EdgeCluster stores telemetry checkpoints inside SQLite_FTS5.",
            entities=("EdgeCluster", "SQLite_FTS5"),
            triples=(("EdgeCluster", "runs", "SQLite_FTS5"),),
            importance=1.4,
            timestamp_s=base_ts - 600.0,
        )

        # Tenant globex (isolated)
        graph.add_episode(
            tenant_id="globex",
            session_id="sess-9",
            content="Bob maintains Project_Orion legacy adapter.",
            entities=("Bob", "Project_Orion"),
            triples=(("Bob", "maintains", "Project_Orion"),),
            importance=2.0,
            timestamp_s=base_ts,
        )

        consolidation = graph.consolidate_memories("acme", similarity_threshold=0.70)
        recalled = graph.recall_episodes(
            "acme",
            "Project_Orion EdgeCluster telemetry",
            now_s=base_ts,
            half_life_s=43_200.0,
            top_k=5,
        )
        bfs = graph.bfs_recall("acme", ["Alice"], max_hops=3)
        stats = graph.get_stats("acme")

        return {
            "stats": stats,
            "consolidation": asdict(consolidation),
            "recalled_episodes": [asdict(h) for h in recalled],
            "bfs_discovered_entities": bfs.discovered_entities,
            "bfs_triples": [asdict(t) for t in bfs.triples],
        }
    finally:
        graph.close()


def format_demo_markdown(payload: dict) -> str:
    lines = [
        "## Agent Memory Graph Demo (`tenant=acme`)",
        "",
        f"- **Active Episodes:** {payload['stats']['active_episodes']} "
        f"(Archived via Consolidation: {payload['consolidation']['episodes_archived']})",
        f"- **Graph Triples:** {payload['stats']['triples']}",
        f"- **BFS 3-Hop Discovered Entities from `Alice`:** "
        + ", ".join(f"`{k}` (hop {v})" for k, v in payload["bfs_discovered_entities"].items()),
        "",
        "### Episodic Recall Ranking",
        "| Episode ID | Score | Decay | Importance | Content |",
        "| ---: | ---: | ---: | ---: | :--- |",
    ]
    for ep in payload["recalled_episodes"]:
        lines.append(
            f"| {ep['episode_id']} | {ep['score']:.4f} | {ep['decay_factor']:.4f} | "
            f"{ep['importance']:.2f} | {ep['content']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Agent Memory Graph CLI demo.")
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        dest="output_format",
    )
    args = parser.parse_args(argv)
    payload = run_demo()
    if args.output_format == "json":
        print(json.dumps(payload, indent=2))
    else:
        print(format_demo_markdown(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
