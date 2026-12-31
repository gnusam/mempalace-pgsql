"""
test_db.py — Non-regression tests for PostgreSQL + pgvector storage layer.

Requires a running PostgreSQL with pgvector. Uses DATABASE_URL env var.
Run: docker compose up -d postgres && DATABASE_URL=postgresql://mempalace:mempalace@localhost:5433/mempalace pytest tests/test_db.py
"""

import os
import time
import pytest

# Skip if no DATABASE_URL
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://mempalace:mempalace@localhost:5433/mempalace"
)


@pytest.fixture(scope="module")
def db():
    from mempalace.db import PalaceDB

    db = PalaceDB(DATABASE_URL)
    # Schema already created by docker-compose init script
    # Clean test data before suite
    cur = db.conn().cursor()
    cur.execute("DELETE FROM drawers WHERE wing LIKE 'test_%'")
    cur.execute("DELETE FROM compressed WHERE id LIKE 'test_%'")
    cur.execute("DELETE FROM triples WHERE subject LIKE 'test_%' OR object LIKE 'test_%'")
    cur.execute("DELETE FROM entities WHERE id LIKE 'test_%'")
    yield db
    # Clean after
    cur = db.conn().cursor()
    cur.execute("DELETE FROM drawers WHERE wing LIKE 'test_%'")
    cur.execute("DELETE FROM compressed WHERE id LIKE 'test_%'")
    cur.execute("DELETE FROM triples WHERE subject LIKE 'test_%' OR object LIKE 'test_%'")
    cur.execute("DELETE FROM entities WHERE id LIKE 'test_%'")
    db.close()


# ── Drawer ID uniqueness (regression: diary collision) ───────────────────


class TestDrawerIDUniqueness:
    def test_diary_entries_get_unique_ids(self, db):
        """Regression: diary entries with source_file='' all got the same ID."""
        id1 = db.add_drawer("test_diary", "diary", "First entry", source_file="", chunk_index=0)
        time.sleep(0.01)  # ensure different timestamp
        id2 = db.add_drawer("test_diary", "diary", "Second entry", source_file="", chunk_index=0)
        assert id1 is not None
        assert id2 is not None
        assert id1 != id2, "Diary entries must get unique IDs"

    def test_mcp_add_drawer_unique_ids(self, db):
        """Regression: MCP add_drawer with no source_file got duplicate IDs."""
        id1 = db.add_drawer("test_mcp", "notes", "Note about auth", source_file="")
        time.sleep(0.01)
        id2 = db.add_drawer("test_mcp", "notes", "Note about billing", source_file="")
        assert id1 != id2

    def test_mine_drawer_reupsert_by_source(self, db):
        """Mine mode: re-filing same source_file + chunk_index updates the row.

        This is the fix for upstream finding #11 (HIGH — add ignores updates):
        re-mining a modified file used to silently drop the new content under
        ON CONFLICT DO NOTHING. The new behaviour is a true upsert: same
        deterministic slot ID, new content overwrites old.
        """
        id1 = db.add_drawer("test_mine", "code", "content A", source_file="/a/b.py", chunk_index=0)
        id2 = db.add_drawer("test_mine", "code", "content B", source_file="/a/b.py", chunk_index=0)
        assert id1 is not None
        assert id2 == id1  # same deterministic ID
        # The stored content should be the latest one, not the first.
        cur = db.conn().cursor()
        cur.execute("SELECT content FROM drawers WHERE id = %s", (id1,))
        assert cur.fetchone()[0] == "content B"

    def test_mcp_add_drawer_is_idempotent_on_same_content(self, db):
        """MCP path: filing the same content twice produces the same ID.

        Regression for upstream findings #6 (TOCTOU) and #13 (non-deterministic
        IDs): the old content[:200] + datetime.now() hash produced a fresh ID
        on every call, letting identical content pile up as duplicates.
        """
        id1 = db.add_drawer("test_mcp_idem", "notes", "A unique note body", source_file="")
        id2 = db.add_drawer("test_mcp_idem", "notes", "A unique note body", source_file="")
        assert id1 is not None
        assert id1 == id2
        # Only one row should exist.
        assert db.count(where={"wing": "test_mcp_idem"}) == 1


# ── Filtered vector search (regression: HNSW + WHERE) ───────────────────


class TestFilteredSearch:
    def test_search_with_wing_filter(self, db):
        """Regression: HNSW index broke WHERE clause, returned empty results."""
        db.add_drawer("test_search_a", "docs", "PostgreSQL vector search with pgvector")
        db.add_drawer("test_search_b", "docs", "ChromaDB uses ONNX for embeddings")

        results = db.query("vector database search", n_results=5, where={"wing": "test_search_a"})
        assert len(results["ids"][0]) > 0, "Filtered search must return results"
        for meta in results["metadatas"][0]:
            assert meta["wing"] == "test_search_a"

    def test_search_with_compound_filter(self, db):
        """Search with $and filter on wing + room."""
        db.add_drawer("test_compound", "backend", "Flask REST API endpoint")
        db.add_drawer("test_compound", "frontend", "React component rendering")

        results = db.query(
            "API endpoint",
            n_results=5,
            where={"$and": [{"wing": "test_compound"}, {"room": "backend"}]},
        )
        assert len(results["ids"][0]) > 0
        for meta in results["metadatas"][0]:
            assert meta["room"] == "backend"

    def test_search_without_filter_uses_index(self, db):
        """Global search (no WHERE) should still work."""
        results = db.query("test query", n_results=3)
        assert "ids" in results
        assert "distances" in results


# ── Knowledge graph (regression: add_triple return value) ────────────────


class TestKnowledgeGraph:
    def test_add_triple_returns_id(self, db):
        """First add should return a triple ID."""
        tid = db.add_triple("test_max", "child_of", "test_alice", valid_from="2015-04-01")
        assert tid is not None

    def test_add_duplicate_triple_returns_existing_id(self, db):
        """Regression: duplicate triple returned None instead of existing ID."""
        tid1 = db.add_triple("test_dup_sub", "works_on", "test_dup_proj")
        tid2 = db.add_triple("test_dup_sub", "works_on", "test_dup_proj")
        assert tid1 is not None
        assert tid2 == tid1, "Duplicate triple must return existing ID, not None"

    @staticmethod
    def _row(db, triple_id):
        cur = db.conn().cursor()
        cur.execute(
            "SELECT valid_from, valid_to, confidence, source_closet, source_file "
            "FROM triples WHERE id=%s",
            (triple_id,),
        )
        return cur.fetchone()

    def test_duplicate_triple_backfills_missing_metadata(self, db):
        fact = ("test_fill_sub", "works_on", "test_fill_proj")
        first = db.add_triple(*fact, confidence=0.5)
        again = db.add_triple(
            *fact, valid_from="2026-02-01", source_closet="c1", source_file="/f.md", confidence=0.75
        )
        assert again == first
        assert self._row(db, first) == ("2026-02-01", None, 0.75, "c1", "/f.md")

    def test_duplicate_triple_never_overwrites_settled_metadata(self, db):
        fact = ("test_keep_sub", "works_on", "test_keep_proj")
        first = db.add_triple(*fact, valid_from="2026-02-01", source_closet="c1", source_file="/a")
        db.add_triple(
            *fact, valid_from="2026-03-01", source_closet="c2", source_file="/b", confidence=0.5
        )
        assert self._row(db, first) == ("2026-02-01", None, 1.0, "c1", "/a")

    def test_closed_import_stays_apart_from_current_fact(self, db):
        fact = ("test_hist_sub", "uses", "test_hist_tool")
        current = db.add_triple(*fact, valid_from="2026-12-19", confidence=0.5)
        history = dict(valid_from="2026-10-12", valid_to="2026-11-12", source_file="/h.md")

        past = db.add_triple(*fact, **history, confidence=0.9)
        assert past != current
        assert db.add_triple(*fact, **history, confidence=0.9) == past, "replay must be idempotent"
        assert self._row(db, current) == ("2026-12-19", None, 0.5, None, None)

    def test_invalidate_sets_end_date(self, db):
        db.add_triple("test_inv_sub", "uses", "test_inv_tool")
        db.invalidate("test_inv_sub", "uses", "test_inv_tool", ended="2026-04-07")
        results = db.query_entity("test_inv_sub")
        ended = [r for r in results if r["predicate"] == "uses" and not r["current"]]
        assert len(ended) > 0

    def test_invalidate_returns_number_of_ended_facts(self, db):
        fact = ("test_cnt_sub", "uses", "test_cnt_tool")
        db.add_triple(*fact)
        assert db.invalidate(*fact) == 1
        assert db.invalidate(*fact) == 0
        assert db.invalidate("test_cnt_sub", "uses", "test_cnt_absent") == 0

    def test_invalidate_rejects_end_before_start(self, db):
        fact = ("test_inv_order", "uses", "test_order_tool")
        tid = db.add_triple(*fact, valid_from="2026-03-01")
        with pytest.raises(ValueError, match="before valid_from"):
            db.invalidate(*fact, ended="2026-02-01")
        assert self._row(db, tid)[1] is None

    def test_invalidate_accepts_same_day_as_datetime_start(self, db):
        fact = ("test_same_day", "uses", "test_day_tool")
        db.add_triple(*fact, valid_from="2026-03-01T09:00:00")
        assert db.invalidate(*fact, ended="2026-03-01") == 1

    def test_query_entity_both_directions(self, db):
        db.add_triple("test_dir_a", "manages", "test_dir_b")
        outgoing = db.query_entity("test_dir_a", direction="outgoing")
        incoming = db.query_entity("test_dir_b", direction="incoming")
        assert any(r["predicate"] == "manages" for r in outgoing)
        assert any(r["predicate"] == "manages" for r in incoming)

    def test_timeline(self, db):
        db.add_triple("test_tl", "started", "test_tl_proj", valid_from="2026-01-01")
        db.add_triple("test_tl", "completed", "test_tl_proj", valid_from="2026-03-15")
        tl = db.timeline("test_tl")
        assert len(tl) >= 2


# ── file_already_mined ───────────────────────────────────────────────────


class TestFileAlreadyMined:
    def test_returns_false_for_new_file(self, db):
        assert db.file_already_mined("/nonexistent/path.py") is False

    def test_returns_false_for_nonexistent_source(self, db):
        """Source file stored in a drawer but no longer present on disk
        should not count as "already mined" — the os.getmtime call fails
        and we return False so the caller can decide what to do."""
        db.add_drawer("test_mined_gone", "code", "content", source_file="/gone/missing.py")
        assert db.file_already_mined("/gone/missing.py") is False

    def test_returns_true_for_unchanged_file(self, tmp_path, db):
        """Regression (2026-04-09, port of upstream bf88daa): the miner
        must skip files whose mtime matches what we stored, and re-mine
        any file whose mtime has changed."""
        f = tmp_path / "stable.py"
        f.write_text("original content")
        db.add_drawer("test_mtime", "code", "original content", source_file=str(f))
        assert db.file_already_mined(str(f)) is True

    def test_returns_false_after_file_modified(self, tmp_path, db):
        """Modifying the file must invalidate the 'already mined' cache."""
        import os as _os
        import time as _time

        f = tmp_path / "mod.py"
        f.write_text("v1")
        db.add_drawer("test_mtime_mod", "code", "v1", source_file=str(f))
        assert db.file_already_mined(str(f)) is True
        # Bump mtime to simulate an edit (touch with a later timestamp so
        # we don't depend on real wall-clock granularity).
        new_mtime = _os.path.getmtime(str(f)) + 10
        _os.utime(str(f), (new_mtime, new_mtime))
        _ = _time  # silence unused if we later remove the helper
        assert db.file_already_mined(str(f)) is False

    def test_returns_false_when_no_mtime_stored(self, db):
        """Legacy rows written before the source_mtime port must trigger
        a re-mine so the upgrade path fills in the mtime. We simulate by
        writing a row directly with no mtime in metadata."""
        cur = db.conn().cursor()
        import numpy as np

        emb = np.zeros(384, dtype=np.float32)
        cur.execute(
            """INSERT INTO drawers (id, wing, room, content, embedding, source_file,
               chunk_index, added_by, filed_at, metadata)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now(), %s)
               ON CONFLICT (id) DO NOTHING""",
            (
                "test_legacy_nomtime",
                "test_legacy",
                "code",
                "legacy content",
                emb,
                "/legacy/path.py",
                0,
                "mempalace",
                "{}",
            ),
        )
        assert db.file_already_mined("/legacy/path.py") is False


# ── Compressed (AAAK) ───────────────────────────────────────────────────


class TestCompressed:
    def test_upsert_compressed(self, db):
        db.upsert_compressed("test_comp_1", "TEAM:ALC|KAI|SOR", {"ratio": 8.5})
        # Second upsert should overwrite
        db.upsert_compressed("test_comp_1", "TEAM:ALC|KAI|SOR|MAY", {"ratio": 7.2})
        # No error = success


# ── Count and delete ─────────────────────────────────────────────────────


# ── Wing name auto-detection (regression: "gzyk" returned noise) ─────────


class TestAutoDetectFilter:
    def test_exact_wing_match(self, db):
        """Searching for a wing name should auto-filter to that wing."""
        db.add_drawer("test_autodetect", "code", "some rust code with cpal audio")
        db.add_drawer("test_other_wing", "code", "completely unrelated python code")

        detected = db._auto_detect_filter("test_autodetect")
        assert detected == {"wing": "test_autodetect"}

    def test_no_match_returns_none(self, db):
        """Query that doesn't match any wing/room should return None."""
        detected = db._auto_detect_filter("xyzzy_nonexistent_project")
        assert detected is None

    def test_search_by_wing_name_returns_right_wing(self, db):
        """End-to-end: searching a wing name finds content from that wing."""
        db.add_drawer("test_wingmatch", "src", "crossfade audio transition mixer")
        results = db.query("test_wingmatch", n_results=3)
        assert len(results["ids"][0]) > 0
        assert all(m["wing"] == "test_wingmatch" for m in results["metadatas"][0])

    def test_short_names_not_matched(self, db):
        """Wing names <= 2 chars should not be auto-matched from query words."""
        detected = db._auto_detect_filter("go is a language")
        # Should not match a wing named "go" if it existed
        # (we test the len > 2 guard)
        assert detected is None or len(list(detected.values())[0]) > 2

    def test_auto_detect_disabled(self, db):
        """Regression (2026-04-09): check_duplicate must search the whole
        palace. Passing auto_detect=False must skip the wing/room matching."""
        db.add_drawer("test_adoff", "code", "unique sentinel content alpha beta gamma")
        # Query text contains "test_adoff" literally, which would normally
        # trigger the auto-filter. With auto_detect=False, the search must
        # not be constrained to that wing.
        results = db.query(
            "test_adoff contains sentinel alpha beta gamma",
            n_results=5,
            auto_detect=False,
        )
        assert "ids" in results
        # No constraint means the result set can include drawers from other
        # wings, so we assert only that the call succeeds and returns.

    def test_query_rollback_on_failure_keeps_connection_usable(self, db):
        """Regression (2026-04-09): a failing filtered query used to leave
        autocommit=False + an aborted transaction, poisoning the connection
        and making every subsequent call return KO. The try/finally fix in
        db.query must recover cleanly."""
        # Force a failure by giving an invalid where key that _build_where
        # will emit as-is and postgres will reject. Use a column that does
        # not exist on the drawers table.
        try:
            db.query("anything", n_results=3, where={"no_such_column": "x"})
        except Exception:
            pass  # expected — SQL will reject unknown column
        # The connection must still be usable. This used to fail with
        # "current transaction is aborted, commands ignored until end of
        # transaction block".
        results = db.query("another query", n_results=3)
        assert "ids" in results
        # Autocommit must be restored to its original True state.
        assert db.conn().autocommit is True


# ── Skip directories ────────────────────────────────────────────────────


class TestSkipDirs:
    def test_target_in_skip_dirs(self):
        from mempalace.miner import SKIP_DIRS

        assert "target" in SKIP_DIRS, "Rust target/ must be skipped"

    def test_vendor_in_skip_dirs(self):
        from mempalace.miner import SKIP_DIRS

        assert "vendor" in SKIP_DIRS, "PHP/Go vendor/ must be skipped"

    def test_storage_in_skip_dirs(self):
        from mempalace.miner import SKIP_DIRS

        assert "storage" in SKIP_DIRS, "Laravel storage/ must be skipped"

    def test_node_modules_in_skip_dirs(self):
        from mempalace.miner import SKIP_DIRS

        assert "node_modules" in SKIP_DIRS


# ── Count and delete ─────────────────────────────────────────────────────


class TestCountAndDelete:
    def test_count_with_filter(self, db):
        db.add_drawer("test_count", "a", "content a", source_file="/count/a.py")
        db.add_drawer("test_count", "b", "content b", source_file="/count/b.py")
        total = db.count(where={"wing": "test_count"})
        assert total >= 2

    def test_delete_drawer(self, db):
        did = db.add_drawer("test_del", "x", "to delete", source_file="/del/x.py")
        assert db.drawer_exists(did)
        db.delete_drawer(did)
        assert not db.drawer_exists(did)


# ── PostgreSQL-unstorable bytes (port of upstream #1829 / #1833) ─────────


class TestPgSanitization:
    """A NUL or lone surrogate in transcript content must never abort a mine.

    Postgres rejects NUL (0x00) in text/jsonb and psycopg raises
    UnicodeEncodeError on lone UTF-16 surrogates — either aborts the whole
    mine run at the first polluted transcript. Port of upstream abaf09b
    (#1829) + a27129a (#1833), adapted to PalaceDB's single write path.
    """

    def test_nul_in_content_ingests(self, db):
        did = db.add_drawer("test_nul", "tools", "before\x00after", source_file="/nul/a.log")
        got = db.get_drawers(where={"wing": "test_nul"})
        assert did in got["ids"]
        idx = got["ids"].index(did)
        assert got["documents"][idx] == "beforeafter"

    def test_nul_in_metadata_ingests(self, db):
        did = db.add_drawer(
            "test_nul",
            "tools",
            "clean content",
            source_file="/nul/b.log",
            metadata={"tool_output": "x\x00y"},
        )
        got = db.get_drawers(where={"wing": "test_nul"})
        idx = got["ids"].index(did)
        assert got["metadatas"][idx]["tool_output"] == "xy"

    def test_lone_surrogate_in_content_ingests(self, db):
        did = db.add_drawer("test_nul", "tools", "bad \ud800 byte", source_file="/nul/c.log")
        got = db.get_drawers(where={"wing": "test_nul"})
        idx = got["ids"].index(did)
        assert got["documents"][idx] == "bad � byte"

    def test_lone_surrogate_in_metadata_ingests(self, db):
        did = db.add_drawer(
            "test_nul",
            "tools",
            "clean again",
            source_file="/nul/d.log",
            metadata={"snippet": "x\udfffy"},
        )
        got = db.get_drawers(where={"wing": "test_nul"})
        idx = got["ids"].index(did)
        assert got["metadatas"][idx]["snippet"] == "x�y"

    def test_clean_content_unchanged(self, db):
        did = db.add_drawer("test_nul", "tools", "café ✓ ok", source_file="/nul/e.log")
        got = db.get_drawers(where={"wing": "test_nul"})
        idx = got["ids"].index(did)
        assert got["documents"][idx] == "café ✓ ok"


# ── KG temporal semantics (ports of upstream 9815f0a / 0b8c2c1) ──────────


class TestKGTemporalSemantics:
    def test_as_of_boundary_returns_only_successor(self, db):
        """Half-open interval [valid_from, valid_to): when a fact and its
        successor share a boundary instant, an as-of query at that instant
        must return only the successor, not both."""
        db.add_triple(
            "test_alice",
            "works_at",
            "test_acme",
            valid_from="2026-01-01T00:00:00",
            valid_to="2026-06-01T09:00:00",
        )
        db.add_triple(
            "test_alice",
            "works_at",
            "test_globex",
            valid_from="2026-06-01T09:00:00",
        )
        facts = db.query_entity("test_alice", as_of="2026-06-01T09:00:00")
        objects = {f["object"] for f in facts}
        assert "test_globex" in objects
        assert "test_acme" not in objects

    def test_date_only_fact_valid_through_final_day(self, db):
        """A date-only valid_to still expands to end-of-day: the fact stays
        valid through its whole final day, as before the half-open change."""
        db.add_triple(
            "test_bob",
            "lives_in",
            "test_paris",
            valid_from="2026-01-01",
            valid_to="2026-03-15",
        )
        facts = db.query_entity("test_bob", as_of="2026-03-15")
        assert any(f["object"] == "test_paris" for f in facts)
        facts_after = db.query_entity("test_bob", as_of="2026-03-16")
        assert not any(f["object"] == "test_paris" for f in facts_after)

    def test_add_triple_rejects_inverted_interval(self, db):
        with pytest.raises(ValueError, match="before valid_from"):
            db.add_triple(
                "test_carol",
                "worked_at",
                "test_initech",
                valid_from="2026-03-01",
                valid_to="2026-02-01",
            )

    def test_add_triple_accepts_equal_dates(self, db):
        tid = db.add_triple(
            "test_carol",
            "joined",
            "test_initech",
            valid_from="2026-03-15",
            valid_to="2026-03-15",
        )
        assert tid is not None


# ── Atomic per-file replace + strict scoped freshness ────────────────────
# Adapted from upstream PR #2088 (re-mine safety gaps) and the over-match
# lesson of PR #2089: one transaction per file, stale rows purged within
# the mining scope only, and file_already_mined() requires EVERY scoped
# drawer to carry the current mtime.


class TestReplaceFileDrawers:
    def _chunks(self, n, room="general"):
        return [
            {"room": room, "content": f"replace test chunk {i} " * 10, "chunk_index": i}
            for i in range(n)
        ]

    def _count(self, db, source_file):
        cur = db.conn().cursor()
        cur.execute("SELECT COUNT(*) FROM drawers WHERE source_file = %s", (source_file,))
        return cur.fetchone()[0]

    def test_shrunk_remine_purges_stale_tail(self, db, tmp_path):
        f = tmp_path / "shrink.md"
        f.write_text("x")
        src = str(f)
        db.replace_file_drawers("test_replace", self._chunks(3), src, source_mtime=1000.0)
        assert self._count(db, src) == 3
        db.replace_file_drawers("test_replace", self._chunks(2), src, source_mtime=2000.0)
        assert self._count(db, src) == 2, "stale tail chunk must be purged on re-mine"

    def test_empty_chunkset_purges_scope(self, db, tmp_path):
        f = tmp_path / "empty.md"
        f.write_text("x")
        src = str(f)
        db.replace_file_drawers("test_replace", self._chunks(2), src, source_mtime=1000.0)
        db.replace_file_drawers("test_replace", [], src, source_mtime=2000.0)
        assert self._count(db, src) == 0, (
            "a file whose content now yields nothing must stop serving old drawers"
        )

    def test_replace_preserves_other_scope_rows(self, db, tmp_path):
        """The purge must not cross mining scopes — the over-match class of
        upstream PR #2089, where a legacy catch-all rule deleted another
        pass's drawers."""
        f = tmp_path / "scoped.md"
        f.write_text("x")
        src = str(f)
        db.add_drawer(
            "test_replace",
            "general",
            "convo exchange drawer " * 5,
            source_file=src,
            chunk_index=99,
            metadata={"ingest_mode": "convos", "extract_mode": "exchange"},
        )
        db.replace_file_drawers("test_replace", [], src, source_mtime=1000.0)
        assert self._count(db, src) == 1, "project-scope purge deleted a convos-scope row"
        db.replace_file_drawers(
            "test_replace",
            [],
            src,
            source_mtime=1000.0,
            ingest_mode="convos",
            extract_mode="general",
        )
        assert self._count(db, src) == 1, "general-mode purge deleted an exchange-mode row"
        db.replace_file_drawers(
            "test_replace",
            [],
            src,
            source_mtime=1000.0,
            ingest_mode="convos",
            extract_mode="exchange",
        )
        assert self._count(db, src) == 0

    def test_failed_replace_rolls_back_leaving_old_rows(self, db, tmp_path, monkeypatch):
        """A mine that dies mid-file must leave the previous state fully
        intact — no partial chunk set, no purged-but-not-replaced rows
        (upstream PR #2088 gaps 1 and 3, solved here via transactionality)."""
        import numpy as np

        import mempalace.db as mdb

        f = tmp_path / "atomic.md"
        f.write_text("x")
        src = str(f)
        db.replace_file_drawers("test_replace", self._chunks(2), src, source_mtime=1000.0)

        def bad_embed(texts):
            # Second embedding has the wrong dimension → the second INSERT
            # fails inside the transaction.
            embs = [np.zeros(384, dtype=np.float32) for _ in texts]
            embs[-1] = np.zeros(3, dtype=np.float32)
            return embs

        monkeypatch.setattr(mdb, "embed", bad_embed)
        with pytest.raises(Exception):
            db.replace_file_drawers("test_replace", self._chunks(3), src, source_mtime=2000.0)
        db.reset()
        assert self._count(db, src) == 2, (
            "failed replace left a partial state instead of rolling back"
        )

    def test_replace_drops_registry_sentinel_when_chunks_land(self, db, tmp_path):
        f = tmp_path / "was_empty.md"
        f.write_text("now has real content")
        src = str(f)
        db.register_empty_file(src, "test_replace")
        db.replace_file_drawers(
            "test_replace", self._chunks(1), src, source_mtime=os.path.getmtime(src)
        )
        cur = db.conn().cursor()
        cur.execute(
            "SELECT COUNT(*) FROM drawers WHERE source_file = %s "
            "AND metadata->>'ingest_mode' = 'registry'",
            (src,),
        )
        assert cur.fetchone()[0] == 0, "stale 0-chunk sentinel must go once real chunks land"
        assert db.file_already_mined(src) is True


class TestFileAlreadyMinedStrict:
    def test_partial_state_reads_as_not_mined(self, db, tmp_path):
        """Rows left by a pre-atomic mine that died mid-file: some chunks
        carry the current mtime, the tail is missing/stale. The old LIMIT 1
        probe could accept that as fully mined (upstream PR #2088 gap 1)."""
        f = tmp_path / "partial.md"
        f.write_text("content")
        src = str(f)
        mtime = os.path.getmtime(src)
        db.add_drawer(
            "test_famined",
            "general",
            "fresh chunk " * 10,
            source_file=src,
            chunk_index=0,
            metadata={"source_mtime": mtime},
        )
        assert db.file_already_mined(src) is True
        db.add_drawer(
            "test_famined",
            "general",
            "stale chunk " * 10,
            source_file=src,
            chunk_index=1,
            metadata={"source_mtime": mtime - 999},
        )
        assert db.file_already_mined(src) is False, (
            "a scoped drawer with a stale mtime must force a re-mine"
        )

    def test_scoped_by_extract_mode(self, db, tmp_path):
        f = tmp_path / "modes.md"
        f.write_text("content")
        src = str(f)
        mtime = os.path.getmtime(src)
        db.add_drawer(
            "test_famined",
            "general",
            "exchange drawer " * 10,
            source_file=src,
            chunk_index=0,
            metadata={"ingest_mode": "convos", "extract_mode": "exchange", "source_mtime": mtime},
        )
        db.add_drawer(
            "test_famined",
            "decision",
            "general-mode drawer " * 10,
            source_file=src,
            chunk_index=0,
            metadata={
                "ingest_mode": "convos",
                "extract_mode": "general",
                "source_mtime": mtime - 999,
            },
        )
        assert db.file_already_mined(src, ingest_mode="convos", extract_mode="exchange") is True
        assert db.file_already_mined(src, ingest_mode="convos", extract_mode="general") is False, (
            "one mode's staleness must not be masked by the other mode's freshness"
        )

    def test_legacy_convo_rows_count_as_exchange(self, db, tmp_path):
        f = tmp_path / "legacy.md"
        f.write_text("content")
        src = str(f)
        mtime = os.path.getmtime(src)
        db.add_drawer(
            "test_famined",
            "general",
            "legacy convo drawer " * 10,
            source_file=src,
            chunk_index=0,
            metadata={"ingest_mode": "convos", "source_mtime": mtime},
        )
        assert db.file_already_mined(src, ingest_mode="convos", extract_mode="exchange") is True
        assert db.file_already_mined(src, ingest_mode="convos", extract_mode="general") is False


# ── Battery-aware embedding device selection (no DB required) ────────────


class TestDeviceSelection:
    def _fake_sysfs(self, tmp_path, entries):
        """entries: list of (type, online) tuples; online may be None."""
        for i, (ps_type, online) in enumerate(entries):
            ps = tmp_path / f"ps{i}"
            ps.mkdir()
            (ps / "type").write_text(ps_type + "\n")
            if online is not None:
                (ps / "online").write_text(online + "\n")
        return tmp_path

    def test_on_ac_power_mains_online(self, tmp_path, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setattr(mdb, "_POWER_SUPPLY_PATH", self._fake_sysfs(tmp_path, [("Mains", "1")]))
        assert mdb._on_ac_power() is True

    def test_on_ac_power_mains_offline(self, tmp_path, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setattr(
            mdb,
            "_POWER_SUPPLY_PATH",
            self._fake_sysfs(tmp_path, [("Battery", None), ("Mains", "0")]),
        )
        assert mdb._on_ac_power() is False

    def test_on_ac_power_no_mains_assumes_plugged(self, tmp_path, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setattr(
            mdb, "_POWER_SUPPLY_PATH", self._fake_sysfs(tmp_path, [("Battery", None)])
        )
        assert mdb._on_ac_power() is True

    def test_on_ac_power_missing_sysfs_assumes_plugged(self, tmp_path, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setattr(mdb, "_POWER_SUPPLY_PATH", tmp_path / "does-not-exist")
        assert mdb._on_ac_power() is True

    def test_override_cpu_wins_over_cuda(self, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setenv("MEMPALACE_DEVICE", "cpu")
        monkeypatch.setattr(mdb, "_on_ac_power", lambda: True)
        assert mdb._select_device(cuda_available=True) == "cpu"

    def test_override_cuda_ignores_battery(self, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setenv("MEMPALACE_DEVICE", "cuda")
        monkeypatch.setattr(mdb, "_on_ac_power", lambda: False)
        assert mdb._select_device(cuda_available=True) == "cuda"

    def test_override_cuda_falls_back_without_gpu(self, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.setenv("MEMPALACE_DEVICE", "cuda")
        assert mdb._select_device(cuda_available=False) == "cpu"

    def test_auto_gpu_on_ac(self, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.delenv("MEMPALACE_DEVICE", raising=False)
        monkeypatch.setattr(mdb, "_on_ac_power", lambda: True)
        assert mdb._select_device(cuda_available=True) == "cuda"

    def test_auto_cpu_on_battery(self, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.delenv("MEMPALACE_DEVICE", raising=False)
        monkeypatch.setattr(mdb, "_on_ac_power", lambda: False)
        assert mdb._select_device(cuda_available=True) == "cpu"

    def test_auto_cpu_without_gpu(self, monkeypatch):
        import mempalace.db as mdb

        monkeypatch.delenv("MEMPALACE_DEVICE", raising=False)
        assert mdb._select_device(cuda_available=False) == "cpu"


# ── Search surface: round-trippable IDs + date window ────────────────────


class TestSearchSurface:
    def test_search_memories_returns_round_trippable_drawer_id(self, db, monkeypatch):
        """Every search hit must carry the stored drawer ID so results can
        feed mempalace_delete_drawer / dedup flows directly (adapted from
        upstream PR #2090 — previously hits carried no ID at all)."""
        import mempalace.searcher as searcher_mod

        monkeypatch.setattr(searcher_mod, "get_db", lambda: db)
        drawer_id = db.add_drawer(
            "test_searchsurface", "general", "the zanzibar quorum protocol design note " * 3
        )
        result = searcher_mod.search_memories(
            "zanzibar quorum protocol", wing="test_searchsurface", n_results=3
        )
        assert result["results"], "expected at least one hit"
        assert result["results"][0]["drawer_id"] == drawer_id
        assert db.delete_drawer(drawer_id) is True

    def test_query_since_before_window(self, db):
        """since is inclusive of that day, before exclusive (upstream PR
        #2000, implemented as SQL bounds on filed_at)."""
        old_id = db.add_drawer(
            "test_datewin", "general", "ancient meeting notes about the quasar project " * 3
        )
        new_id = db.add_drawer(
            "test_datewin", "general", "recent meeting notes about the quasar project " * 3
        )
        cur = db.conn().cursor()
        cur.execute("UPDATE drawers SET filed_at = '2026-01-15T12:00:00' WHERE id = %s", (old_id,))

        hits = db.query(
            "quasar project meeting notes",
            n_results=5,
            where={"wing": "test_datewin"},
            since="2026-02-01",
        )
        ids = hits["ids"][0]
        assert new_id in ids and old_id not in ids

        hits = db.query(
            "quasar project meeting notes",
            n_results=5,
            where={"wing": "test_datewin"},
            before="2026-02-01",
        )
        ids = hits["ids"][0]
        assert old_id in ids and new_id not in ids

        # since inclusive: the old drawer's own day
        hits = db.query(
            "quasar project meeting notes",
            n_results=5,
            where={"wing": "test_datewin"},
            since="2026-01-15",
            before="2026-01-16",
        )
        ids = hits["ids"][0]
        assert ids == [old_id]


# ── Near-duplicate audit (upstream PR #1951, adapted) ────────────────────


class TestFindDuplicates:
    def test_find_duplicate_pairs_and_clustering(self, db):
        import mempalace.mcp_server as mcp

        a = db.add_drawer(
            "test_dupaudit", "notes", "The deployment meeting is scheduled for noon on Friday."
        )
        b = db.add_drawer(
            "test_dupaudit", "plans", "The deployment meeting is scheduled for noon on Friday!"
        )
        c = db.add_drawer(
            "test_dupaudit", "notes", "Recipe: fold the egg whites gently into the batter."
        )

        pairs = db.find_duplicate_pairs(where={"wing": "test_dupaudit"}, similarity_threshold=0.9)
        pair_ids = {frozenset((x, y)) for x, y, _ in pairs}
        assert frozenset((a, b)) in pair_ids
        assert all(c not in p for p in pair_ids), "unrelated drawer must not pair"

        result = mcp.tool_find_duplicates(wing="test_dupaudit", threshold=0.9)
        assert result["clusters"], "expected one duplicate cluster"
        top = result["clusters"][0]
        assert top["size"] == 2
        member_ids = {d["drawer_id"] for d in top["drawers"]}
        assert member_ids == {a, b}
        assert top["min_similarity"] >= 0.9
        assert all("preview" in d for d in top["drawers"])

    def test_find_duplicates_validates_params(self):
        import mempalace.mcp_server as mcp

        assert "error" in mcp.tool_find_duplicates(threshold=1.5)
        assert "error" in mcp.tool_find_duplicates(max_drawers=1)
        assert "error" in mcp.tool_find_duplicates(threshold="not-a-number")


# ── Bulk already-mined pre-fetch ─────────────────────────────────────────


class TestFilesAlreadyMined:
    def test_bulk_matches_per_file_semantics(self, db, tmp_path):
        fresh_f = tmp_path / "fresh.md"
        stale_f = tmp_path / "stale.md"
        unknown_f = tmp_path / "unknown.md"
        for f in (fresh_f, stale_f, unknown_f):
            f.write_text("content")

        fresh_mtime = os.path.getmtime(fresh_f)
        db.add_drawer(
            "test_bulkmined",
            "general",
            "fresh bulk drawer " * 8,
            source_file=str(fresh_f),
            chunk_index=0,
            metadata={"source_mtime": fresh_mtime},
        )
        db.add_drawer(
            "test_bulkmined",
            "general",
            "stale bulk drawer " * 8,
            source_file=str(stale_f),
            chunk_index=0,
            metadata={"source_mtime": os.path.getmtime(stale_f) - 999},
        )

        pairs = [
            (str(fresh_f), fresh_mtime),
            (str(stale_f), os.path.getmtime(stale_f)),
            (str(unknown_f), os.path.getmtime(unknown_f)),
        ]
        result = db.files_already_mined(pairs)
        assert result == {str(fresh_f)}, (
            "only the file whose every scoped drawer carries the current mtime may be skipped"
        )
        # Bulk must agree with the per-file check.
        assert db.file_already_mined(str(fresh_f)) is True
        assert db.file_already_mined(str(stale_f)) is False

    def test_bulk_scoped_by_extract_mode(self, db, tmp_path):
        f = tmp_path / "scoped_bulk.md"
        f.write_text("content")
        mtime = os.path.getmtime(f)
        db.add_drawer(
            "test_bulkmined",
            "general",
            "scoped bulk exchange drawer " * 6,
            source_file=str(f),
            chunk_index=0,
            metadata={"ingest_mode": "convos", "extract_mode": "exchange", "source_mtime": mtime},
        )
        pairs = [(str(f), mtime)]
        assert db.files_already_mined(pairs, ingest_mode="convos", extract_mode="exchange") == {
            str(f)
        }
        assert db.files_already_mined(pairs, ingest_mode="convos", extract_mode="general") == set()
        assert db.files_already_mined(pairs) == set(), "project scope must not see convo rows"


# ── Drawer CRUD tool batch (upstream tool parity) ────────────────────────


class TestDrawerCrudTools:
    def test_get_and_list_drawers(self, db, monkeypatch):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        a = db.add_drawer("test_crud", "notes", "crud tool alpha drawer " * 5)
        db.add_drawer("test_crud", "plans", "crud tool beta drawer " * 5)

        got = mcp.tool_get_drawer(a)
        assert got["drawer_id"] == a
        assert "alpha" in got["content"]
        assert "error" in mcp.tool_get_drawer("drawer_does_not_exist")

        listed = mcp.tool_list_drawers(wing="test_crud", limit=1)
        assert listed["total"] == 2
        assert listed["count"] == 1
        page2 = mcp.tool_list_drawers(wing="test_crud", limit=1, offset=1)
        assert page2["drawers"][0]["drawer_id"] != listed["drawers"][0]["drawer_id"]

    def test_list_drawers_date_window(self, db, monkeypatch):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        old = db.add_drawer("test_crud_dates", "notes", "ancient crud drawer " * 5)
        db.add_drawer("test_crud_dates", "notes", "recent crud drawer " * 5)
        cur = db.conn().cursor()
        cur.execute("UPDATE drawers SET filed_at = '2026-01-10T09:00:00' WHERE id = %s", (old,))

        res = mcp.tool_list_drawers(wing="test_crud_dates", before="2026-02-01")
        assert [d["drawer_id"] for d in res["drawers"]] == [old]
        assert res["total"] == 1
        assert "error" in mcp.tool_list_drawers(since="not-a-date")
        assert "error" in mcp.tool_list_drawers(since="2026-03-01", before="2026-02-01")

    def test_update_drawer_replace_append_and_move(self, db, monkeypatch):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        d = db.add_drawer("test_crud_upd", "notes", "original update drawer body " * 5)

        assert mcp.tool_update_drawer(d, content="replaced body entirely " * 5)["success"]
        assert "replaced body" in mcp.tool_get_drawer(d)["content"]

        assert mcp.tool_update_drawer(d, content="appended tail line", append=True)["success"]
        got = mcp.tool_get_drawer(d)["content"]
        assert "replaced body" in got and got.endswith("appended tail line")

        assert mcp.tool_update_drawer(d, room="archive")["success"]
        assert mcp.tool_get_drawer(d)["metadata"]["room"] == "archive"

        assert mcp.tool_update_drawer(d)["noop"] is True
        assert "error" in mcp.tool_update_drawer(d, append=True)
        assert mcp.tool_update_drawer("nope", content="x")["success"] is False

    def test_delete_by_source_dry_run_then_commit(self, db, monkeypatch):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        src = "/fake/eval/results_bench.jsonl"
        db.add_drawer(
            "test_crud_del", "notes", "bench noise one " * 5, source_file=src, chunk_index=0
        )
        db.add_drawer(
            "test_crud_del", "plans", "bench noise two " * 5, source_file=src, chunk_index=1
        )
        keep = db.add_drawer("test_crud_del", "notes", "real content kept " * 5)

        preview = mcp.tool_delete_by_source(src)
        assert preview["dry_run"] is True
        assert preview["matched"] == 2
        assert preview["deleted"] == 0
        assert db.count(where={"wing": "test_crud_del"}) == 3, "dry run must not delete"

        result = mcp.tool_delete_by_source(src, dry_run=False)
        assert result["deleted"] == 2
        assert db.drawer_exists(keep) is True
        assert "error" in mcp.tool_delete_by_source("   ")


class TestRegistrySentinelsHidden:
    """0-chunk registry sentinels must stay out of every user-facing read.

    Adapted from upstream a778964f / 93aac28c: the filter keys on
    metadata.ingest_mode, never on the room name, so a user's own room
    called "_registry" keeps its drawers. The freshness check and the
    by-source delete still see the sentinels (they own them).
    """

    def _seed(self, db, tmp_path, wing):
        f = tmp_path / f"{wing}.md"
        f.write_text("empty-ish")
        src = str(f)
        sentinel = db.register_empty_file(src, wing)
        real = db.add_drawer(wing, "notes", "a real drawer about registries " * 3)
        return src, sentinel, real

    def test_reads_exclude_sentinels(self, db, tmp_path):
        wing = "test_regsent_reads"
        src, sentinel, real = self._seed(db, tmp_path, wing)
        assert db.count(where={"wing": wing}) == 1
        got = db.get_drawers(where={"wing": wing})
        assert got["ids"] == [real]
        assert db.get_drawers(where={"id": sentinel})["ids"] == []

    def test_query_filtered_and_unfiltered_skip_sentinels(self, db, tmp_path):
        wing = "test_regsent_query"
        src, sentinel, real = self._seed(db, tmp_path, wing)
        # Filtered branch: used to raise TypeError on float(None) distance.
        res = db.query("registries", n_results=10, where={"wing": wing}, auto_detect=False)
        assert res["ids"][0] == [real]
        # Unfiltered branch: a small table is seq-scanned, NULL distances last.
        res = db.query("registries", n_results=500, auto_detect=False)
        assert sentinel not in res["ids"][0]
        assert real in res["ids"][0]

    def test_auto_detect_ignores_sentinel_only_wing(self, db, tmp_path):
        wing = "test_regsent_onlywing"
        f = tmp_path / "only.md"
        f.write_text("x")
        db.register_empty_file(str(f), wing)
        assert db._auto_detect_filter(wing) is None
        # "_registry" is the sentinel room name, not a room users can detect.
        assert db._auto_detect_filter("_registry") is None

    def test_mcp_taxonomy_tools_exclude_sentinels(self, db, tmp_path, monkeypatch):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        wing = "test_regsent_mcp"
        self._seed(db, tmp_path, wing)
        assert mcp.tool_list_wings()["wings"][wing] == 1
        assert mcp.tool_list_rooms(wing)["rooms"] == {"notes": 1}
        assert "_registry" not in mcp.tool_list_rooms()["rooms"]
        assert mcp.tool_get_taxonomy()["taxonomy"][wing] == {"notes": 1}
        status = mcp.tool_status()
        assert status["wings"][wing] == 1
        assert "_registry" not in status["rooms"]
        listed = mcp.tool_list_drawers(wing=wing)
        assert listed["count"] == 1 and listed["total"] == 1

    def test_graph_has_no_registry_room(self, db, tmp_path, monkeypatch):
        from mempalace import palace_graph

        monkeypatch.setattr(palace_graph, "get_db", lambda: db)
        for wing in ("test_regsent_g1", "test_regsent_g2"):
            self._seed(db, tmp_path, wing)
        nodes, edges = palace_graph.build_graph()
        assert "_registry" not in nodes
        assert not any(e["room"] == "_registry" for e in edges)

    def test_user_room_named_registry_stays_visible(self, db):
        wing = "test_regsent_userroom"
        d = db.add_drawer(wing, "_registry", "a user's own drawer in a room named _registry")
        try:
            assert db.get_drawers(where={"wing": wing})["ids"] == [d]
            assert db.count(where={"wing": wing}) == 1
        finally:
            # Other tests assert no "_registry" room shows up in listings.
            db.delete_drawer(d)

    def test_owners_of_sentinels_still_see_them(self, db, tmp_path):
        wing = "test_regsent_owner"
        src, sentinel, real = self._seed(db, tmp_path, wing)
        # Freshness check counts the sentinel: a sentinel-only file is "mined".
        only = tmp_path / "onlysentinel.md"
        only.write_text("y")
        db.register_empty_file(str(only), wing)
        assert db.file_already_mined(str(only), ingest_mode="convos") is True
        assert str(only) in db.files_already_mined(
            [(str(only), os.path.getmtime(str(only)))], ingest_mode="convos"
        )
        # By-source delete reports and removes the sentinel.
        assert db.delete_by_source(src, dry_run=True)["matched"] == 1
        assert db.delete_by_source(src, dry_run=False)["deleted"] == 1


# ── MCP-owned rows: ingest_mode='mcp' is out of every mining scope ───────


def _row(db, drawer_id):
    cur = db.conn().cursor()
    cur.execute("SELECT content, wing, room, metadata FROM drawers WHERE id = %s", (drawer_id,))
    return cur.fetchone()


class TestMcpAddOwnership:
    """An MCP add is keyed by content: source_file is only a label, so it can
    neither collide with another add nor with a mined chunk slot."""

    TOKEN = "OAuth refresh tokens are rotated every thirty days by the auth gateway"
    GARDEN = "Tomatoes need full sun, deep watering and a sturdy stake in July"
    BRAKES = "The motorcycle front brake caliper is torqued to thirty five newton metres"

    def _add(self, db, monkeypatch, content, src):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        res = mcp.tool_add_drawer("test_mcpown", "notes", content, source_file=src)
        assert res["success"], res
        return res["drawer_id"]

    def _mine(self, db, src, n, mtime):
        chunks = TestReplaceFileDrawers()._chunks(n, room="notes")
        db.replace_file_drawers("test_mcpown", chunks, src, source_mtime=mtime)
        return chunks

    def test_two_adds_on_one_source_file_keep_both(self, db, monkeypatch, tmp_path):
        import mempalace.mcp_server as mcp

        src = str(tmp_path / "two_adds.md")
        a = self._add(db, monkeypatch, self.TOKEN, src)
        b = self._add(db, monkeypatch, self.GARDEN, src)
        assert a != b
        assert mcp.tool_get_drawer(a)["content"] == self.TOKEN
        assert mcp.tool_get_drawer(b)["content"] == self.GARDEN

    def test_add_does_not_overwrite_mined_chunk_zero(self, db, monkeypatch, tmp_path):
        f = tmp_path / "mined.md"
        f.write_text("x")
        src = str(f)
        chunks = self._mine(db, src, 2, 1000.0)
        slot = db._mining_drawer_id("test_mcpown", "notes", src, 0)
        added = self._add(db, monkeypatch, self.BRAKES, src)
        assert _row(db, slot)[0] == chunks[0]["content"]
        assert added != slot

    def test_add_survives_remine(self, db, monkeypatch, tmp_path):
        f = tmp_path / "survive.md"
        f.write_text("x")
        src = str(f)
        self._mine(db, src, 2, 1000.0)
        content = "Invoices are numbered per calendar year and never reused after voiding"
        added = self._add(db, monkeypatch, content, src)
        self._mine(db, src, 1, 2000.0)
        row = _row(db, added)
        assert row is not None and row[0] == content
        assert row[3]["ingest_mode"] == "mcp"
        assert "source_mtime" not in row[3]
        os.utime(src, (2000, 2000))
        assert db.file_already_mined(src) is True

    @pytest.mark.parametrize("src, room", [("", "readd_free"), ("/notes/calls.md", "readd_src")])
    def test_readding_the_original_text_keeps_the_edits(self, db, src, room):
        """An edited row keeps the ID of its first text: filing that text again
        must not land on it, however many times this happens."""

        def add():
            return db.add_drawer("test_mcpown", room, self.TOKEN, source_file=src, mcp=True)

        first = add()
        assert add() == first
        db.update_drawer(first, content=self.GARDEN)
        second = add()
        assert add() == second
        db.update_drawer(second, content=self.BRAKES)
        third = add()
        assert [_row(db, i)[0] for i in (first, second, third)] == [
            self.GARDEN,
            self.BRAKES,
            self.TOKEN,
        ]

    def test_rewriting_an_edited_diary_entry_files_it(self, db, monkeypatch):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)

        def write():
            res = mcp.tool_diary_write("tester", self.TOKEN, wing="test_mcpown_diary")
            assert res["success"], res
            return res["entry_id"]

        first = write()
        db.update_drawer(first, content=self.GARDEN)
        assert _row(db, write())[0] == self.TOKEN
        assert _row(db, first)[0] == self.GARDEN

    def test_mining_add_drawer_keeps_slot_id(self, db):
        d = db.add_drawer("test_mcpown", "code", "x", source_file="/a/c.py", chunk_index=0)
        assert d == db._mining_drawer_id("test_mcpown", "code", "/a/c.py", 0)


class TestMcpEditSurvivesRemine:
    """update_drawer hands a mined row over to the MCP: re-mining the source,
    changed, shrunk or emptied, neither overwrites nor deletes it."""

    WING = "test_editkeep"
    EDIT = "texte corrigé à la main pendant la relecture du transcript"

    def _chunks(self, n):
        return TestReplaceFileDrawers()._chunks(n)

    def _mine(self, db, src, chunks, mtime, **scope):
        return db.replace_file_drawers(self.WING, chunks, src, source_mtime=mtime, **scope)

    def _seed(self, db, tmp_path, **scope):
        f = tmp_path / "edited.md"
        f.write_text("x")
        src = str(f)
        return src, self._mine(db, src, self._chunks(3), 1000.0, **scope)

    def _ids(self, db, src):
        cur = db.conn().cursor()
        cur.execute("SELECT id FROM drawers WHERE source_file = %s", (src,))
        return {r[0] for r in cur.fetchall()}

    def test_edited_content_survives_remine(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        assert db.update_drawer(ids[1], content=self.EDIT)
        self._mine(db, src, self._chunks(3), 2000.0)
        assert _row(db, ids[1])[0] == self.EDIT

    def test_edit_wins_over_changed_source(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], content=self.EDIT)
        chunks = self._chunks(3)
        chunks[0]["content"] = "new source text for the first chunk"
        chunks[1]["content"] = "new source text for the second chunk"
        self._mine(db, src, chunks, 2000.0)
        assert _row(db, ids[1])[0] == self.EDIT
        assert _row(db, ids[0])[0] == chunks[0]["content"]

    def test_appended_tail_survives_remine(self, db, monkeypatch, tmp_path):
        import mempalace.mcp_server as mcp

        monkeypatch.setattr(mcp, "_get_db", lambda: db)
        src, ids = self._seed(db, tmp_path)
        assert mcp.tool_update_drawer(ids[1], content="suite", append=True)["success"]
        self._mine(db, src, self._chunks(3), 2000.0)
        assert _row(db, ids[1])[0].endswith("suite")

    def test_move_survives_remine(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], wing="test_editkeep_moved", room="archive")
        self._mine(db, src, self._chunks(3), 2000.0)
        assert _row(db, ids[1])[1:3] == ("test_editkeep_moved", "archive")

    def test_edited_tail_survives_shrunk_remine(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[2], content=self.EDIT)
        self._mine(db, src, self._chunks(2), 2000.0)
        assert self._ids(db, src) == set(ids)

    def test_edited_row_survives_emptied_file(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[0], content=self.EDIT)
        self._mine(db, src, [], 3000.0)
        assert self._ids(db, src) == {ids[0]}

    def test_edit_records_mined_mode(self, db, tmp_path):
        _, ids = self._seed(db, tmp_path, ingest_mode="convos", extract_mode="exchange")
        for content in (self.EDIT, "seconde correction"):
            db.update_drawer(ids[1], content=content)
            meta = _row(db, ids[1])[3]
            assert meta["ingest_mode"] == "mcp"
            assert meta["mined_ingest_mode"] == "convos"
            assert meta["extract_mode"] == "exchange"

    def test_edit_of_project_row_has_no_mined_mode(self, db, tmp_path):
        _, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], content=self.EDIT)
        meta = _row(db, ids[1])[3]
        assert meta["ingest_mode"] == "mcp"
        assert "mined_ingest_mode" not in meta

    def test_edit_without_source_or_on_sentinel_keeps_mode(self, db, tmp_path):
        note = db.add_drawer(self.WING, "notes", "note libre sans fichier source")
        db.update_drawer(note, content="note libre corrigée")
        assert "ingest_mode" not in _row(db, note)[3]
        f = tmp_path / "empty.md"
        f.write_text("x")
        sentinel = db.register_empty_file(str(f), self.WING)
        db.update_drawer(sentinel, room="archive")
        assert _row(db, sentinel)[3]["ingest_mode"] == "registry"

    def test_file_with_edited_row_reads_as_mined(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], content=self.EDIT)
        self._mine(db, src, self._chunks(3), 2000.0)
        os.utime(src, (2000, 2000))
        assert db.file_already_mined(src) is True

    def test_slot_add_drawer_keeps_edit(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], content=self.EDIT)
        d = db.add_drawer(self.WING, "general", "nouveau", source_file=src, chunk_index=1)
        assert d == ids[1]
        assert _row(db, ids[1])[0] == self.EDIT

    def test_delete_by_source_still_removes_edited_row(self, db, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], content=self.EDIT)
        assert db.delete_by_source(src, dry_run=False)["deleted"] == 3
        assert self._ids(db, src) == set()


class TestRemineKeepsUnchanged:
    """A re-mine embeds and redates only the chunks whose text changed. What it
    decided before embedding is rechecked in SQL: another workstation may have
    written to the same rows in the meantime."""

    WING = "test_unchanged"
    CONVOS = {"ingest_mode": "convos", "extract_mode": "exchange"}
    EDIT = "texte corrigé à la main pendant que le mineur calcule ses embeddings"

    @pytest.fixture
    def peer(self, db):
        """Another workstation: its own connection to the same palace."""
        from mempalace.db import PalaceDB

        peer = PalaceDB(DATABASE_URL)
        yield peer
        peer.close()

    def _chunks(self, n, changed=()):
        # Accented on purpose: the text is compared by md5 computed on both sides.
        chunks = TestReplaceFileDrawers()._chunks(n)
        for i, chunk in enumerate(chunks):
            chunk["content"] += "réécrit à la source" if i in changed else "inchangé, déjà là"
        return chunks

    def _mine(self, db, src, chunks, mtime, wing=WING, **scope):
        return db.replace_file_drawers(wing, chunks, src, source_mtime=mtime, **scope)

    def _seed(self, db, tmp_path, n=3, **scope):
        f = tmp_path / "remined.md"
        f.write_text("x")
        src = str(f)
        return src, self._mine(db, src, self._chunks(n), 1000.0, **scope)

    def _spy(self, monkeypatch, *during_embeds):
        """Record the texts embedded from now on; the nth callback, if any,
        runs once, while the nth embed is in progress."""
        import mempalace.db as mdb

        real_embed, seen = mdb.embed, []
        pending = list(during_embeds)

        def spy(texts):
            seen.extend(texts)
            if pending:
                pending.pop(0)()
            return real_embed(texts)

        monkeypatch.setattr(mdb, "embed", spy)
        return seen

    def _stamps(self, db, drawer_id):
        cur = db.conn().cursor()
        cur.execute(
            "SELECT filed_at, embedding::text, added_by FROM drawers WHERE id = %s", (drawer_id,)
        )
        return cur.fetchone()

    def test_unchanged_file_is_neither_embedded_nor_redated(self, db, monkeypatch, tmp_path):
        src, ids = self._seed(db, tmp_path)
        before = [self._stamps(db, i) for i in ids]
        seen = self._spy(monkeypatch)
        assert self._mine(db, src, self._chunks(3), 2000.0, agent="other-agent") == ids
        assert seen == []
        assert [self._stamps(db, i) for i in ids] == before
        assert [_row(db, i)[3]["source_mtime"] for i in ids] == [2000.0] * 3
        os.utime(src, (2000, 2000))
        assert db.file_already_mined(src) is True

    def test_only_the_changed_chunk_is_embedded(self, db, monkeypatch, tmp_path):
        src, ids = self._seed(db, tmp_path)
        before = [self._stamps(db, i) for i in ids]
        seen = self._spy(monkeypatch)
        chunks = self._chunks(3, changed={1})
        self._mine(db, src, chunks, 2000.0)
        assert seen == [chunks[1]["content"]]
        after = [self._stamps(db, i) for i in ids]
        assert (after[0], after[2]) == (before[0], before[2])
        assert _row(db, ids[1])[0] == chunks[1]["content"]
        assert after[1][0] > before[1][0]
        assert after[1][1] != before[1][1]

    def test_growing_file_files_only_the_new_chunk(self, db, monkeypatch, tmp_path):
        from datetime import datetime

        wing = "test_unchanged_grow"
        src, _ = self._seed(db, tmp_path, n=2, wing=wing)
        between = datetime.now()
        seen = self._spy(monkeypatch)
        ids = self._mine(db, src, self._chunks(3), 2000.0, wing=wing)
        assert len(seen) == 1
        assert db.get_drawers(where={"wing": wing}, since=between)["ids"] == [ids[2]]

    def test_unchanged_convo_row_takes_the_new_metadata(self, db, monkeypatch, tmp_path):
        src, ids = self._seed(db, tmp_path, **self.CONVOS)
        fresh = {"authored_at": "2026-12-02T10:00:00", "file_content_hash": "h2"}
        chunks = [dict(c, metadata=fresh) for c in self._chunks(3)]
        seen = self._spy(monkeypatch)
        self._mine(db, src, chunks, 2000.0, **self.CONVOS)
        assert seen == []
        assert _row(db, ids[1])[3] == {**fresh, **self.CONVOS, "source_mtime": 2000.0}

    def test_mcp_owned_chunk_is_not_embedded(self, db, monkeypatch, tmp_path):
        src, ids = self._seed(db, tmp_path)
        db.update_drawer(ids[1], content=self.EDIT)
        seen = self._spy(monkeypatch)
        chunks = self._chunks(3, changed={0, 1, 2})
        assert self._mine(db, src, chunks, 2000.0) == ids
        assert seen == [chunks[0]["content"], chunks[2]["content"]]
        assert _row(db, ids[1])[0] == self.EDIT

    def test_same_text_in_another_scope_is_taken_over(self, db, tmp_path):
        """A slot ID does not encode the scope: project mining a file already
        mined as a convo must own the row, or the file never reads as mined."""
        src, ids = self._seed(db, tmp_path, **self.CONVOS)
        assert self._mine(db, src, self._chunks(3), 2000.0) == ids
        assert "ingest_mode" not in _row(db, ids[0])[3]
        os.utime(src, (2000, 2000))
        assert db.file_already_mined(src) is True

    def test_failed_write_does_not_stamp_the_unchanged_rows(self, db, monkeypatch, tmp_path):
        """Stamped alone, they would make the file read as fully mined and the
        chunk that failed would never be filed."""
        import numpy as np

        src, ids = self._seed(db, tmp_path)
        monkeypatch.setattr(
            "mempalace.db.embed", lambda texts: [np.zeros(3, dtype=np.float32) for _ in texts]
        )
        with pytest.raises(Exception):
            self._mine(db, src, self._chunks(4), 2000.0)
        db.reset()
        assert [_row(db, i)[3]["source_mtime"] for i in ids] == [1000.0] * 3

    def test_edit_during_the_embed_wins(self, db, peer, monkeypatch, tmp_path):
        src, ids = self._seed(db, tmp_path)

        def edit():
            for drawer_id in ids[:2]:
                peer.update_drawer(drawer_id, content=self.EDIT)

        self._spy(monkeypatch, edit)
        self._mine(db, src, self._chunks(3, changed={0}), 2000.0)
        for drawer_id in ids[:2]:
            content, _, _, meta = _row(db, drawer_id)
            assert (content, meta["ingest_mode"]) == (self.EDIT, "mcp")

    def test_move_during_the_embed_wins(self, db, peer, monkeypatch, tmp_path):
        """The text still matches, so only the ownership guard protects the
        row; without it the convo metadata would put it back in its scope."""
        src, ids = self._seed(db, tmp_path, **self.CONVOS)
        self._spy(monkeypatch, lambda: peer.update_drawer(ids[1], room="archive"))
        self._mine(db, src, self._chunks(3, changed={0}), 2000.0, **self.CONVOS)
        _, _, room, meta = _row(db, ids[1])
        assert (room, meta["ingest_mode"]) == ("archive", "mcp")

    def test_delete_during_the_embed_is_refiled(self, db, peer, monkeypatch, tmp_path):
        src, ids = self._seed(db, tmp_path)
        self._spy(monkeypatch, lambda: peer.delete_drawer(ids[1]))
        chunks = self._chunks(3, changed={0})
        self._mine(db, src, chunks, 2000.0)
        assert _row(db, ids[1])[0] == chunks[1]["content"]
        assert self._stamps(db, ids[1])[1] is not None

    def test_other_miner_during_the_embed_is_overwritten(self, db, peer, monkeypatch, tmp_path):
        """Another workstation re-mines its own version of the file: the last
        mine to commit wins on every row, text and embedding together."""
        import json

        import numpy as np

        src, ids = self._seed(db, tmp_path)
        before = self._stamps(db, ids[1])
        theirs = self._chunks(3)
        theirs[1]["content"] = "une autre version du fichier, minée ailleurs"
        self._spy(monkeypatch, lambda: self._mine(peer, src, theirs, 1500.0))
        chunks = self._chunks(3, changed={0})
        self._mine(db, src, chunks, 2000.0)
        content, _, _, meta = _row(db, ids[1])
        assert (content, meta["source_mtime"]) == (chunks[1]["content"], 2000.0)
        after = self._stamps(db, ids[1])
        assert np.allclose(json.loads(after[1]), json.loads(before[1]), atol=1e-4)

    @pytest.mark.parametrize("other, rows_left", [("longer", 3), ("emptied", 1)])
    def test_concurrent_passes_on_one_file_do_not_deadlock(
        self, db, peer, monkeypatch, tmp_path, other, rows_left
    ):
        """This mine of a shrunk file has locked the tail it purges and not yet
        chunk 0 when another workstation's pass starts, from the other end."""
        import threading

        src, ids = self._seed(db, tmp_path)
        peer_pid = peer.conn().info.backend_pid
        errors = []

        def other_pass():
            try:
                if other == "longer":
                    self._mine(peer, src, self._chunks(3), 3000.0)
                else:
                    peer.register_empty_file(
                        src, self.WING, source_mtime=3000.0, purge_stale=True, ingest_mode=None
                    )
            except Exception as e:
                errors.append(e)

        thread = threading.Thread(target=other_pass, daemon=True)

        def rewrite_chunk_zero():
            # Sends chunk 0 through the fallback embed, inside the transaction.
            peer.conn().cursor().execute(
                "UPDATE drawers SET content = 'autre version' WHERE id = %s", (ids[0],)
            )

        def start_other_pass():
            thread.start()
            cur = db.conn().cursor()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                cur.execute("SELECT cardinality(pg_blocking_pids(%s))", (peer_pid,))
                if cur.fetchone()[0]:
                    return
                time.sleep(0.02)
            pytest.fail("the other pass never had to wait")

        self._spy(monkeypatch, rewrite_chunk_zero, start_other_pass)
        self._mine(db, src, self._chunks(2, changed={1}), 2000.0)
        thread.join(20)
        assert not thread.is_alive() and errors == []
        cur = db.conn().cursor()
        cur.execute("SELECT COUNT(*) FROM drawers WHERE source_file = %s", (src,))
        assert cur.fetchone()[0] == rows_left
        os.utime(src, (3000, 3000))
        assert db.file_already_mined(src) is True, "the last pass to commit must win"
