"""SQLite-backed episodic + entity-relation graph memory with decay, BFS recall, and consolidation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import re
import sqlite3
import time
from typing import Any, Iterable

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "into", "is", "it", "of", "on", "or", "that", "the", "to",
    "was", "were", "with", "we", "our", "you", "your",
})


@dataclass(frozen=True)
class EpisodeHit:
    """Scored episodic memory hit returned by lexical + temporal-decay recall."""

    episode_id: int
    tenant_id: str
    session_id: str
    content: str
    importance: float
    timestamp_s: float
    lexical_score: float
    decay_factor: float
    score: float
    entities: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphTriple:
    """Directed subject-predicate-object relation stored in the knowledge graph."""

    triple_id: int
    tenant_id: str
    session_id: str
    subject: str
    predicate: str
    object: str
    confidence: float
    timestamp_s: float
    hop: int = 1


@dataclass(frozen=True)
class BfsRecallResult:
    """Multi-hop BFS graph traversal result anchored at seed entities."""

    tenant_id: str
    seed_entities: tuple[str, ...]
    max_hops: int
    discovered_entities: dict[str, int]
    triples: list[GraphTriple] = field(default_factory=list)
    linked_episodes: list[EpisodeHit] = field(default_factory=list)


@dataclass(frozen=True)
class ConsolidationResult:
    """Summary of near-duplicate episodic memory consolidation."""

    tenant_id: str
    clusters_merged: int
    episodes_archived: int
    surviving_episode_ids: list[int]


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {t for t in tokens if len(t) > 1 and t not in STOPWORDS}
    return filtered if filtered else set(tokens)


def _content_hash(content: str) -> str:
    normalized = " ".join(content.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return (len(a & b) / len(union)) if union else 0.0


class MemoryGraph:
    """Tenant/session-isolated episodic and entity-relation graph store backed by sqlite3."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                importance REAL NOT NULL DEFAULT 1.0,
                timestamp_s REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 1,
                consolidated_into INTEGER REFERENCES episodes(id) ON DELETE SET NULL,
                UNIQUE(tenant_id, session_id, content_hash)
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_tenant_session
                ON episodes(tenant_id, session_id, consolidated_into);

            CREATE TABLE IF NOT EXISTS episode_entities (
                episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                entity TEXT NOT NULL,
                entity_norm TEXT NOT NULL,
                PRIMARY KEY(episode_id, entity_norm)
            );

            CREATE INDEX IF NOT EXISTS idx_episode_entities_norm
                ON episode_entities(entity_norm);

            CREATE TABLE IF NOT EXISTS triples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                subject_norm TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                object_norm TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                timestamp_s REAL NOT NULL,
                episode_id INTEGER REFERENCES episodes(id) ON DELETE SET NULL,
                UNIQUE(tenant_id, session_id, subject_norm, predicate, object_norm)
            );

            CREATE INDEX IF NOT EXISTS idx_triples_tenant_subj
                ON triples(tenant_id, subject_norm);

            CREATE INDEX IF NOT EXISTS idx_triples_tenant_obj
                ON triples(tenant_id, object_norm);
            """
        )
        self.conn.commit()

    def _assert_open(self) -> None:
        if self.closed:
            raise RuntimeError("MemoryGraph database is closed")

    @staticmethod
    def _validate_scope(tenant_id: str, session_id: str) -> tuple[str, str]:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        return tenant_id.strip(), session_id.strip()

    def add_episode(
        self,
        tenant_id: str,
        session_id: str,
        content: str,
        entities: Iterable[str] = (),
        triples: Iterable[tuple[str, str, str] | dict[str, Any]] = (),
        importance: float = 1.0,
        timestamp_s: float | None = None,
    ) -> int:
        """Store an episodic memory (reinforcing exact duplicates) with optional entities & triples."""
        self._assert_open()
        clean_tenant, clean_session = self._validate_scope(tenant_id, session_id)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        if importance <= 0:
            raise ValueError("importance must be positive")

        ts = float(time.time() if timestamp_s is None else timestamp_s)
        clean_content = content.strip()
        chash = _content_hash(clean_content)

        with self.conn:
            existing = self.conn.execute(
                """
                SELECT id, importance, timestamp_s, access_count
                FROM episodes
                WHERE tenant_id = ? AND session_id = ? AND content_hash = ?
                """,
                (clean_tenant, clean_session, chash),
            ).fetchone()

            if existing is not None:
                episode_id = int(existing["id"])
                self.conn.execute(
                    """
                    UPDATE episodes
                    SET importance = ?, timestamp_s = ?, access_count = ?, consolidated_into = NULL
                    WHERE id = ?
                    """,
                    (
                        max(float(existing["importance"]), float(importance)),
                        max(float(existing["timestamp_s"]), ts),
                        int(existing["access_count"]) + 1,
                        episode_id,
                    ),
                )
            else:
                cur = self.conn.execute(
                    """
                    INSERT INTO episodes (
                        tenant_id, session_id, content, content_hash, importance, timestamp_s
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_tenant, clean_session, clean_content, chash, float(importance), ts),
                )
                episode_id = int(cur.lastrowid)

            for ent in entities:
                clean_ent = str(ent).strip()
                if clean_ent:
                    self.conn.execute(
                        """
                        INSERT OR IGNORE INTO episode_entities (episode_id, entity, entity_norm)
                        VALUES (?, ?, ?)
                        """,
                        (episode_id, clean_ent, clean_ent.lower()),
                    )

            for triple in triples:
                if isinstance(triple, dict):
                    subj = str(triple["subject"]).strip()
                    pred = str(triple["predicate"]).strip()
                    obj = str(triple["object"]).strip()
                    conf = float(triple.get("confidence", 1.0))
                else:
                    subj, pred, obj = (str(x).strip() for x in triple)
                    conf = 1.0
                self._upsert_triple_tx(
                    clean_tenant, clean_session, subj, pred, obj, conf, ts, episode_id
                )

        return episode_id

    def _upsert_triple_tx(
        self,
        tenant_id: str,
        session_id: str,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float,
        timestamp_s: float,
        episode_id: int | None,
    ) -> int:
        if not subject or not predicate or not obj:
            raise ValueError("Triple subject, predicate, and object must be non-empty")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")

        subj_norm = subject.lower()
        obj_norm = obj.lower()
        pred_norm = predicate.strip()

        existing = self.conn.execute(
            """
            SELECT id, confidence, timestamp_s
            FROM triples
            WHERE tenant_id = ? AND session_id = ?
              AND subject_norm = ? AND predicate = ? AND object_norm = ?
            """,
            (tenant_id, session_id, subj_norm, pred_norm, obj_norm),
        ).fetchone()

        if existing is not None:
            tid = int(existing["id"])
            self.conn.execute(
                """
                UPDATE triples
                SET confidence = ?, timestamp_s = ?, episode_id = COALESCE(?, episode_id)
                WHERE id = ?
                """,
                (
                    max(float(existing["confidence"]), confidence),
                    max(float(existing["timestamp_s"]), timestamp_s),
                    episode_id,
                    tid,
                ),
            )
            return tid

        cur = self.conn.execute(
            """
            INSERT INTO triples (
                tenant_id, session_id, subject, subject_norm, predicate, object, object_norm,
                confidence, timestamp_s, episode_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tenant_id,
                session_id,
                subject,
                subj_norm,
                pred_norm,
                obj,
                obj_norm,
                confidence,
                timestamp_s,
                episode_id,
            ),
        )
        return int(cur.lastrowid)

    def add_triple(
        self,
        tenant_id: str,
        session_id: str,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
        timestamp_s: float | None = None,
        episode_id: int | None = None,
    ) -> int:
        """Insert or update a tenant/session-scoped subject-predicate-object triple."""
        self._assert_open()
        clean_tenant, clean_session = self._validate_scope(tenant_id, session_id)
        ts = float(time.time() if timestamp_s is None else timestamp_s)
        with self.conn:
            return self._upsert_triple_tx(
                clean_tenant,
                clean_session,
                subject.strip(),
                predicate.strip(),
                obj.strip(),
                float(confidence),
                ts,
                episode_id,
            )

    def _get_episode_entities(self, episode_id: int) -> tuple[str, ...]:
        rows = self.conn.execute(
            "SELECT entity FROM episode_entities WHERE episode_id = ? ORDER BY entity_norm ASC",
            (episode_id,),
        ).fetchall()
        return tuple(str(r["entity"]) for r in rows)

    def recall_episodes(
        self,
        tenant_id: str,
        query: str,
        session_id: str | None = None,
        now_s: float | None = None,
        half_life_s: float = 86400.0,
        top_k: int = 5,
    ) -> list[EpisodeHit]:
        """Recall active episodes ranked by lexical relevance + exponential temporal decay."""
        self._assert_open()
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if half_life_s <= 0:
            raise ValueError("half_life_s must be positive")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        ref_now = float(time.time() if now_s is None else now_s)
        params: list[Any] = [tenant_id.strip()]
        sql = """
            SELECT id, tenant_id, session_id, content, importance, timestamp_s
            FROM episodes
            WHERE tenant_id = ? AND consolidated_into IS NULL
        """
        if session_id is not None and session_id.strip():
            sql += " AND session_id = ?"
            params.append(session_id.strip())

        rows = self.conn.execute(sql, params).fetchall()
        hits: list[EpisodeHit] = []

        for row in rows:
            ep_id = int(row["id"])
            entities = self._get_episode_entities(ep_id)
            doc_tokens = _tokenize(f"{row['content']} {' '.join(entities)}")
            if not doc_tokens:
                continue

            overlap = len(query_tokens & doc_tokens)
            if overlap == 0:
                continue

            recall = overlap / len(query_tokens)
            jaccard = _jaccard(query_tokens, doc_tokens)
            lexical_score = 0.70 * recall + 0.30 * jaccard

            age_s = max(0.0, ref_now - float(row["timestamp_s"]))
            decay = math.exp(-math.log(2.0) * age_s / half_life_s)
            importance = float(row["importance"])
            importance_weight = min(2.0, 0.7 + 0.3 * importance)
            combined = lexical_score * (0.55 + 0.45 * decay) * importance_weight

            hits.append(
                EpisodeHit(
                    episode_id=ep_id,
                    tenant_id=str(row["tenant_id"]),
                    session_id=str(row["session_id"]),
                    content=str(row["content"]),
                    importance=importance,
                    timestamp_s=float(row["timestamp_s"]),
                    lexical_score=round(lexical_score, 4),
                    decay_factor=round(decay, 4),
                    score=round(combined, 6),
                    entities=entities,
                )
            )

        hits.sort(key=lambda h: (-h.score, -h.timestamp_s, h.episode_id))
        return hits[:top_k]

    def bfs_recall(
        self,
        tenant_id: str,
        seed_entities: Iterable[str],
        max_hops: int = 2,
        session_id: str | None = None,
        min_confidence: float = 0.0,
    ) -> BfsRecallResult:
        """Perform tenant-isolated multi-hop BFS over the knowledge graph from `seed_entities`."""
        self._assert_open()
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if max_hops < 0:
            raise ValueError("max_hops must be >= 0")

        clean_tenant = tenant_id.strip()
        seeds = [str(s).strip() for s in seed_entities if str(s).strip()]
        discovered: dict[str, int] = {}
        queue: list[tuple[str, int]] = []

        for s in seeds:
            norm = s.lower()
            if norm not in discovered:
                discovered[norm] = 0
                queue.append((norm, 0))

        collected_triples: list[GraphTriple] = []
        seen_triple_ids: set[int] = set()

        session_clause = " AND session_id = ?" if session_id else ""
        base_params: list[Any] = [clean_tenant]
        if session_id:
            base_params.append(session_id.strip())

        cursor = 0
        while cursor < len(queue):
            entity_norm, hop = queue[cursor]
            cursor += 1
            if hop >= max_hops:
                continue

            rows = self.conn.execute(
                f"""
                SELECT id, tenant_id, session_id, subject, subject_norm, predicate,
                       object, object_norm, confidence, timestamp_s
                FROM triples
                WHERE tenant_id = ?{session_clause}
                  AND confidence >= ?
                  AND (subject_norm = ? OR object_norm = ?)
                ORDER BY confidence DESC, id ASC
                """,
                (*base_params, min_confidence, entity_norm, entity_norm),
            ).fetchall()

            for row in rows:
                tid = int(row["id"])
                next_hop = hop + 1
                if tid not in seen_triple_ids:
                    seen_triple_ids.add(tid)
                    collected_triples.append(
                        GraphTriple(
                            triple_id=tid,
                            tenant_id=str(row["tenant_id"]),
                            session_id=str(row["session_id"]),
                            subject=str(row["subject"]),
                            predicate=str(row["predicate"]),
                            object=str(row["object"]),
                            confidence=float(row["confidence"]),
                            timestamp_s=float(row["timestamp_s"]),
                            hop=next_hop,
                        )
                    )

                for neighbor in (str(row["subject_norm"]), str(row["object_norm"])):
                    if neighbor not in discovered:
                        discovered[neighbor] = next_hop
                        queue.append((neighbor, next_hop))

        # Fetch active episodes linked to any discovered entity within this tenant
        linked_episodes: list[EpisodeHit] = []
        if discovered:
            placeholders = ",".join("?" for _ in discovered)
            ep_rows = self.conn.execute(
                f"""
                SELECT DISTINCT e.id, e.tenant_id, e.session_id, e.content,
                                e.importance, e.timestamp_s
                FROM episodes e
                JOIN episode_entities ee ON ee.episode_id = e.id
                WHERE e.tenant_id = ?{session_clause.replace('session_id', 'e.session_id')}
                  AND e.consolidated_into IS NULL
                  AND ee.entity_norm IN ({placeholders})
                ORDER BY e.timestamp_s DESC, e.id ASC
                """,
                (*base_params, *discovered.keys()),
            ).fetchall()

            for row in ep_rows:
                ep_id = int(row["id"])
                linked_episodes.append(
                    EpisodeHit(
                        episode_id=ep_id,
                        tenant_id=str(row["tenant_id"]),
                        session_id=str(row["session_id"]),
                        content=str(row["content"]),
                        importance=float(row["importance"]),
                        timestamp_s=float(row["timestamp_s"]),
                        lexical_score=1.0,
                        decay_factor=1.0,
                        score=float(row["importance"]),
                        entities=self._get_episode_entities(ep_id),
                    )
                )

        return BfsRecallResult(
            tenant_id=clean_tenant,
            seed_entities=tuple(seeds),
            max_hops=max_hops,
            discovered_entities=discovered,
            triples=collected_triples,
            linked_episodes=linked_episodes,
        )

    def consolidate_memories(
        self,
        tenant_id: str,
        session_id: str | None = None,
        similarity_threshold: float = 0.72,
    ) -> ConsolidationResult:
        """Cluster near-duplicate active episodes and merge them into canonical survivors."""
        self._assert_open()
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string")
        if not (0.0 < similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in (0.0, 1.0]")

        clean_tenant = tenant_id.strip()
        params: list[Any] = [clean_tenant]
        sql = """
            SELECT id, session_id, content, importance, timestamp_s, access_count
            FROM episodes
            WHERE tenant_id = ? AND consolidated_into IS NULL
        """
        if session_id is not None and session_id.strip():
            sql += " AND session_id = ?"
            params.append(session_id.strip())
        sql += " ORDER BY importance DESC, timestamp_s DESC, id ASC"

        rows = self.conn.execute(sql, params).fetchall()
        token_sets = {int(r["id"]): _tokenize(str(r["content"])) for r in rows}

        assigned: set[int] = set()
        clusters_merged = 0
        episodes_archived = 0
        surviving_ids: list[int] = []

        with self.conn:
            for i, anchor in enumerate(rows):
                anchor_id = int(anchor["id"])
                if anchor_id in assigned:
                    continue
                assigned.add(anchor_id)
                surviving_ids.append(anchor_id)

                cluster = [anchor]
                for cand in rows[i + 1 :]:
                    cand_id = int(cand["id"])
                    if cand_id in assigned:
                        continue
                    if cand["session_id"] != anchor["session_id"]:
                        continue
                    sim = _jaccard(token_sets[anchor_id], token_sets[cand_id])
                    if sim >= similarity_threshold:
                        assigned.add(cand_id)
                        cluster.append(cand)

                if len(cluster) > 1:
                    clusters_merged += 1
                    merged_importance = min(
                        5.0,
                        max(float(r["importance"]) for r in cluster) + 0.1 * (len(cluster) - 1),
                    )
                    total_access = sum(int(r["access_count"]) for r in cluster)
                    newest_ts = max(float(r["timestamp_s"]) for r in cluster)

                    self.conn.execute(
                        """
                        UPDATE episodes
                        SET importance = ?, timestamp_s = ?, access_count = ?
                        WHERE id = ?
                        """,
                        (round(merged_importance, 4), newest_ts, total_access, anchor_id),
                    )

                    for dup in cluster[1:]:
                        dup_id = int(dup["id"])
                        episodes_archived += 1
                        self.conn.execute(
                            "UPDATE episodes SET consolidated_into = ? WHERE id = ?",
                            (anchor_id, dup_id),
                        )
                        # Preserve entity & triple links on the surviving episode
                        self.conn.execute(
                            """
                            INSERT OR IGNORE INTO episode_entities (episode_id, entity, entity_norm)
                            SELECT ?, entity, entity_norm FROM episode_entities WHERE episode_id = ?
                            """,
                            (anchor_id, dup_id),
                        )
                        self.conn.execute(
                            "UPDATE triples SET episode_id = ? WHERE episode_id = ?",
                            (anchor_id, dup_id),
                        )

        return ConsolidationResult(
            tenant_id=clean_tenant,
            clusters_merged=clusters_merged,
            episodes_archived=episodes_archived,
            surviving_episode_ids=surviving_ids,
        )

    def get_stats(self, tenant_id: str | None = None) -> dict[str, int]:
        """Return counts of active episodes, archived episodes, and graph triples."""
        self._assert_open()
        if tenant_id:
            clean = tenant_id.strip()
            active = self.conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE tenant_id = ? AND consolidated_into IS NULL",
                (clean,),
            ).fetchone()[0]
            archived = self.conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE tenant_id = ? AND consolidated_into IS NOT NULL",
                (clean,),
            ).fetchone()[0]
            triples = self.conn.execute(
                "SELECT COUNT(*) FROM triples WHERE tenant_id = ?",
                (clean,),
            ).fetchone()[0]
        else:
            active = self.conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE consolidated_into IS NULL"
            ).fetchone()[0]
            archived = self.conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE consolidated_into IS NOT NULL"
            ).fetchone()[0]
            triples = self.conn.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
        return {
            "active_episodes": int(active),
            "archived_episodes": int(archived),
            "triples": int(triples),
        }

    def close(self) -> None:
        if not self.closed:
            self.conn.close()
            self.closed = True
