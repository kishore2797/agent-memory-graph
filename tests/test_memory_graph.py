"""Comprehensive unit tests for MemoryGraph isolation, temporal decay, BFS recall, and consolidation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.memory_graph import MemoryGraph


class TestMemoryGraph(unittest.TestCase):
    def test_tenant_and_session_isolation(self) -> None:
        graph = MemoryGraph(":memory:")
        try:
            graph.add_episode(
                "tenant-a",
                "s1",
                "Alpha team deployed vector gateway.",
                entities=("Alpha", "Gateway"),
                triples=(("Alpha", "deployed", "Gateway"),),
                timestamp_s=1000.0,
            )
            graph.add_episode(
                "tenant-b",
                "s1",
                "Alpha team secret internal rollout.",
                entities=("Alpha", "SecretRollout"),
                triples=(("Alpha", "owns", "SecretRollout"),),
                timestamp_s=1000.0,
            )

            hits_a = graph.recall_episodes("tenant-a", "Alpha rollout gateway", now_s=1000.0)
            self.assertEqual(len(hits_a), 1)
            self.assertEqual(hits_a[0].tenant_id, "tenant-a")
            self.assertNotIn("secret", hits_a[0].content.lower())

            bfs_a = graph.bfs_recall("tenant-a", ["Alpha"], max_hops=2)
            self.assertNotIn("secretrollout", bfs_a.discovered_entities)
            self.assertEqual(len(bfs_a.triples), 1)
            self.assertEqual(bfs_a.triples[0].object, "Gateway")
        finally:
            graph.close()

    def test_exponential_temporal_decay_and_relevance_ranking(self) -> None:
        graph = MemoryGraph(":memory:")
        try:
            now_s = 100_000.0
            half_life = 3_600.0
            old_id = graph.add_episode(
                "acme",
                "s1",
                "Kubernetes cluster upgraded GPU node pool.",
                importance=1.0,
                timestamp_s=now_s - (3 * half_life),
            )
            fresh_id = graph.add_episode(
                "acme",
                "s2",
                "Kubernetes cluster upgraded GPU node drivers.",
                importance=1.0,
                timestamp_s=now_s,
            )

            hits = graph.recall_episodes(
                "acme",
                "Kubernetes GPU cluster",
                now_s=now_s,
                half_life_s=half_life,
                top_k=5,
            )
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0].episode_id, fresh_id)
            self.assertEqual(hits[1].episode_id, old_id)
            self.assertAlmostEqual(hits[0].decay_factor, 1.0, places=4)
            self.assertAlmostEqual(hits[1].decay_factor, 0.125, places=3)
        finally:
            graph.close()

    def test_bfs_multi_hop_recall_and_cycle_handling(self) -> None:
        graph = MemoryGraph(":memory:")
        try:
            # 3-hop chain with cycle: User -> Project -> Service -> Database -> User
            ep1 = graph.add_episode(
                "acme",
                "s1",
                "User works on SearchProject.",
                entities=("User", "SearchProject"),
                triples=(("User", "works_on", "SearchProject"),),
            )
            graph.add_triple("acme", "s1", "SearchProject", "depends_on", "RankerService", confidence=0.95)
            graph.add_triple("acme", "s1", "RankerService", "reads_from", "VectorDB", confidence=0.85)
            graph.add_triple("acme", "s1", "VectorDB", "notifies", "User", confidence=0.40)

            res_1hop = graph.bfs_recall("acme", ["User"], max_hops=1, min_confidence=0.5)
            self.assertEqual(set(res_1hop.discovered_entities.keys()), {"user", "searchproject"})
            self.assertEqual(len(res_1hop.linked_episodes), 1)
            self.assertEqual(res_1hop.linked_episodes[0].episode_id, ep1)

            res_3hop = graph.bfs_recall("acme", ["User"], max_hops=3, min_confidence=0.5)
            self.assertEqual(res_3hop.discovered_entities["user"], 0)
            self.assertEqual(res_3hop.discovered_entities["searchproject"], 1)
            self.assertEqual(res_3hop.discovered_entities["rankerservice"], 2)
            self.assertEqual(res_3hop.discovered_entities["vectordb"], 3)
            self.assertEqual(len(res_3hop.triples), 3)
        finally:
            graph.close()

    def test_duplicate_reinforcement_and_consolidation(self) -> None:
        graph = MemoryGraph(":memory:")
        try:
            # Exact hash match reinforces instead of duplicating
            id1 = graph.add_episode("acme", "s1", "Deploy model v2 to canary", importance=1.0, timestamp_s=100.0)
            id1_dup = graph.add_episode("acme", "s1", "  deploy   model v2 to canary ", importance=1.5, timestamp_s=200.0)
            self.assertEqual(id1, id1_dup)

            # Near-duplicate episodes in same session get consolidated (4/5 = 0.80 Jaccard)
            graph.add_episode(
                "acme",
                "s1",
                "Deploy model v2 to canary cluster",
                entities=("CanaryCluster",),
                importance=1.1,
                timestamp_s=250.0,
            )
            graph.add_episode(
                "acme",
                "s1",
                "Unrelated billing invoice reconciliation task",
                importance=1.0,
                timestamp_s=260.0,
            )

            stats_before = graph.get_stats("acme")
            self.assertEqual(stats_before["active_episodes"], 3)

            res = graph.consolidate_memories("acme", similarity_threshold=0.70)
            self.assertEqual(res.clusters_merged, 1)
            self.assertEqual(res.episodes_archived, 1)

            stats_after = graph.get_stats("acme")
            self.assertEqual(stats_after["active_episodes"], 2)
            self.assertEqual(stats_after["archived_episodes"], 1)

            # Archived near-duplicate entity link was preserved on surviving episode
            recalled = graph.recall_episodes("acme", "CanaryCluster model v2", now_s=260.0)
            self.assertEqual(len(recalled), 1)
            self.assertIn("CanaryCluster", recalled[0].entities)
        finally:
            graph.close()

    def test_sqlite_disk_persistence_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "memory.sqlite"
            g1 = MemoryGraph(str(db_file))
            g1.add_episode(
                "acme",
                "s1",
                "Disk persisted orbital telemetry note.",
                entities=("Telemetry",),
                triples=(("Telemetry", "uses", "CCSDS"),),
                timestamp_s=500.0,
            )
            g1.close()

            g2 = MemoryGraph(str(db_file))
            hits = g2.recall_episodes("acme", "orbital telemetry", now_s=500.0)
            self.assertEqual(len(hits), 1)
            bfs = g2.bfs_recall("acme", ["Telemetry"], max_hops=1)
            self.assertIn("ccsds", bfs.discovered_entities)
            g2.close()

        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-m", "src.cli", "--format", "json"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["consolidation"]["episodes_archived"], 1)
        self.assertIn("sqlite_fts5", payload["bfs_discovered_entities"])


if __name__ == "__main__":
    unittest.main()
