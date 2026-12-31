import os
import tempfile
import shutil
from pathlib import Path

import pytest

from mempalace import convo_miner
from mempalace.convo_miner import mine_convos, scan_convos
from mempalace.db import PalaceDB


DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://mempalace:mempalace@localhost:5433/mempalace"
)


def test_convo_mining():
    tmpdir = tempfile.mkdtemp()
    with open(os.path.join(tmpdir, "chat.txt"), "w") as f:
        f.write(
            "> What is memory?\nMemory is persistence.\n\n> Why does it matter?\nIt enables continuity.\n\n> How do we build it?\nWith structured storage.\n"
        )

    mine_convos(tmpdir, palace_path=None, wing="test_convo_mining")

    # Verify via PostgreSQL
    db = PalaceDB(DATABASE_URL)
    count = db.count(where={"wing": "test_convo_mining"})
    assert count >= 2

    # Verify search works
    results = db.query("memory persistence", n_results=1, where={"wing": "test_convo_mining"})
    assert len(results["documents"][0]) > 0

    # Cleanup
    cur = db.conn().cursor()
    cur.execute("DELETE FROM drawers WHERE wing = 'test_convo_mining'")
    db.close()
    shutil.rmtree(tmpdir)


def test_scan_convos_skips_symlinks():
    """Symlinks in the convo source tree are refused at scan time."""
    tmpdir = tempfile.mkdtemp()
    try:
        root = Path(tmpdir)
        real = root / "session.txt"
        real.write_text("> hello\nworld\n", encoding="utf-8")
        os.symlink(real, root / "linked.txt")

        files = [p.name for p in scan_convos(str(root))]
        assert "session.txt" in files
        assert "linked.txt" not in files
    finally:
        shutil.rmtree(tmpdir)


def test_scan_convos_skips_oversized_files(monkeypatch):
    """Convo files exceeding MAX_FILE_SIZE are dropped before open()."""
    monkeypatch.setattr(convo_miner, "MAX_FILE_SIZE", 50)
    tmpdir = tempfile.mkdtemp()
    try:
        root = Path(tmpdir)
        (root / "small.txt").write_text("> q\na\n", encoding="utf-8")  # ~7 bytes
        (root / "big.txt").write_text("> q\n" + "x" * 200 + "\n", encoding="utf-8")  # >50

        files = [p.name for p in scan_convos(str(root))]
        assert "small.txt" in files
        assert "big.txt" not in files
    finally:
        shutil.rmtree(tmpdir)


# --- Upstream 9b60c6e (PR #708): full AI response, not first 8 lines ---


def test_chunk_by_exchange_preserves_full_ai_response():
    """The 8-line truncation `ai_lines[:8]` is gone — every line of the AI
    response must end up in some drawer (split across drawers if needed)."""
    user_turn = "> what's up"
    # 12 short lines so we exceed the previous 8-line cap but stay under CHUNK_SIZE
    ai_lines = [f"line-{i:02d}-content" for i in range(12)]
    text = user_turn + "\n" + "\n".join(ai_lines) + "\n"

    chunks = convo_miner.chunk_exchanges(text)
    combined = " ".join(c["content"] for c in chunks)
    for line in ai_lines:
        assert line in combined, f"missing line: {line}"


def test_chunk_by_exchange_splits_oversize_exchange_across_drawers():
    """Exchanges longer than CHUNK_SIZE split into consecutive drawers
    instead of being silently truncated (upstream 9b60c6e)."""
    user_turn = "> long story incoming"
    # 3000 chars of response — well over the 800 CHUNK_SIZE threshold
    ai_response = "word " * 600
    text = f"{user_turn}\n{ai_response}\n\n> next\nshort\n\n> follow\nup\n"

    chunks = convo_miner.chunk_exchanges(text)
    # At least 4 chunks: ≥3 from the oversize exchange (3000/800 = 3.75) +
    # the two short follow-ups
    assert len(chunks) >= 4
    # Total chunked content is at least as long as the original AI response
    total_len = sum(len(c["content"]) for c in chunks)
    assert total_len >= len(ai_response)


# --- Subagent transcripts: mined by default, prunable (upstream 5f425ba4 / a3350ec5 inverted) ---


def _subagent_tree(root):
    session = root / "proj" / "session-uuid"
    (session / "subagents").mkdir(parents=True)
    (session / "Subagents").mkdir()
    (root / "proj" / "mysubagents").mkdir()
    (root / "proj" / "main.jsonl").write_text("{}\n", encoding="utf-8")
    (session / "subagents" / "agent-1.jsonl").write_text("{}\n", encoding="utf-8")
    (session / "Subagents" / "agent-2.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "proj" / "mysubagents" / "keep.jsonl").write_text("{}\n", encoding="utf-8")


def test_scan_convos_skips_workflow_state_files():
    tmpdir = tempfile.mkdtemp()
    try:
        root = Path(tmpdir)
        (root / "sess" / "workflows").mkdir(parents=True)
        (root / "sess" / "workflows" / "wf_1a2b.json").write_text("{}", encoding="utf-8")
        (root / "sess" / "workflows" / "notes.json").write_text("{}", encoding="utf-8")
        (root / "sess" / "workflows" / "wf_journal.jsonl").write_text("{}\n", encoding="utf-8")
        (root / "sess" / "wf_export.json").write_text("{}", encoding="utf-8")
        files = sorted(p.name for p in scan_convos(str(root)))
        # Only wf_*.json directly under a `workflows` directory is state.
        assert files == ["notes.json", "wf_export.json", "wf_journal.jsonl"]
    finally:
        shutil.rmtree(tmpdir)


def test_scan_convos_prunes_subagents_when_excluded():
    tmpdir = tempfile.mkdtemp()
    try:
        root = Path(tmpdir)
        _subagent_tree(root)
        files = sorted(p.name for p in scan_convos(str(root), include_subagents=False))
        # Only the exact directory name (any case) is pruned, not look-alikes.
        assert files == ["keep.jsonl", "main.jsonl"]
    finally:
        shutil.rmtree(tmpdir)


def test_scan_convos_includes_subagents_by_default():
    tmpdir = tempfile.mkdtemp()
    try:
        root = Path(tmpdir)
        _subagent_tree(root)
        files = sorted(p.name for p in scan_convos(str(root)))
        assert files == ["agent-1.jsonl", "agent-2.jsonl", "keep.jsonl", "main.jsonl"]
    finally:
        shutil.rmtree(tmpdir)


def test_mine_convos_forwards_include_subagents_to_scan(monkeypatch):
    seen = []
    monkeypatch.setattr(
        convo_miner,
        "scan_convos",
        lambda d, include_subagents=True: seen.append(include_subagents) or [],
    )
    for flag in (False, True):
        mine_convos("/nonexistent", palace_path=None, dry_run=True, include_subagents=flag)
    assert seen == [False, True]


# --- Upstream 66a354bf (PR #2591): the exchange chunker never discards text ---


def _words(text):
    return text.split()


def test_chunk_by_exchange_keeps_text_after_a_markdown_rule():
    """A `---` rule inside an AI reply used to end the response and skip
    everything up to the next user turn."""
    text = (
        "> first question here\nbefore the rule\n---\nafter the rule survives\n\n"
        "> second question here\nanother answer\n\n> third question here\nlast one\n"
    )
    chunks = convo_miner.chunk_exchanges(text)
    combined = "\n".join(c["content"] for c in chunks)
    assert "after the rule survives" in combined
    assert "---" in combined


def test_chunk_by_exchange_files_text_before_first_user_turn():
    text = (
        "Session started on the staging host and we kept notes\n\n"
        "> q one here\nanswer one\n\n> q two here\nanswer two\n\n> q three here\nanswer three\n"
    )
    chunks = convo_miner.chunk_exchanges(text)
    assert chunks[0]["content"].startswith("Session started on the staging host")
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_chunk_by_exchange_short_units_join_previous_drawer_or_stand_alone():
    """A unit at or below MIN_CHUNK_SIZE is no longer dropped: it joins the
    previous drawer when it fits, and is emitted on its own otherwise."""
    long_answer = "x" * (convo_miner.CHUNK_SIZE - 15)
    text = (
        "> a longer opening question about storage\n"
        "an answer that explains it\n\n"
        "> ok?\nyes\n\n"  # short, fits after the first drawer
        f"> big one\n{long_answer}\n\n"
        "> tiny\nno\n\n"  # short, but the previous drawer is already full
        "> last\nyes\n"
    )
    chunks = convo_miner.chunk_exchanges(text)
    combined = "\n".join(c["content"] for c in chunks)
    for fragment in ("> ok?", "> tiny", "> last"):
        assert fragment in combined, f"dropped short unit: {fragment}"
    assert "> ok?\nyes" in chunks[0]["content"], "short unit should join the previous drawer"
    assert all(len(c["content"]) <= convo_miner.CHUNK_SIZE for c in chunks)
    assert any(c["content"].startswith("> tiny") for c in chunks), (
        "full previous drawer: stand alone"
    )


def test_chunk_by_exchange_short_first_unit_is_kept():
    text = "> hi\nyo\n\n> q two here\nanswer two\n\n> q three here\nanswer three\n"
    chunks = convo_miner.chunk_exchanges(text)
    assert chunks[0]["content"].startswith("> hi")


def test_chunk_by_exchange_cuts_at_whitespace_not_mid_word():
    text = "> explain\n" + " ".join(f"word{i:03d}" for i in range(400)) + "\n\n> b\nc\n\n> d\ne\n"
    chunks = convo_miner.chunk_exchanges(text)
    assert len(chunks) > 1
    assert all(len(c["content"]) <= convo_miner.CHUNK_SIZE for c in chunks)
    seen = _words("\n".join(c["content"] for c in chunks))
    # Every word survives whole: no "word0" / "12" fragments from a mid-word cut.
    assert all(w in ("explain", ">", "b", "c", "d", "e") or w.startswith("word") for w in seen)
    assert all(len(w) == 7 for w in seen if w.startswith("word"))
    assert [w for w in seen if w.startswith("word")] == [f"word{i:03d}" for i in range(400)]


def test_split_bounded_is_lossless_and_bounded():
    size = convo_miner.CHUNK_SIZE
    for content in ("a" * (size * 2 + 7), ("lorem ipsum " * 400).strip(), "x\n" * 900):
        pieces = convo_miner._split_bounded(content)
        assert "".join(pieces) == content
        assert all(len(p) <= size for p in pieces)
    # No whitespace in the back half of the window: cut at the hard limit.
    assert [len(p) for p in convo_miner._split_bounded("a" * (size + 5))] == [size, 5]


def test_chunk_by_paragraph_keeps_short_paragraphs():
    text = "A first paragraph that is long enough to stand alone.\n\nok\n\nNext paragraph here, also long enough to be filed."
    chunks = convo_miner.chunk_exchanges(text)
    assert any(c["content"].endswith("\n\nok") for c in chunks), "short paragraph was dropped"


# --- Upstream 038a7e0e (PR #1137): the exchange chunker stores text verbatim ---


def test_chunk_by_exchange_keeps_the_line_structure_of_a_response():
    """Blank lines separate ideas and indentation carries code structure: a
    response must not be flattened into one line."""
    response = (
        "First paragraph of the answer.\n\n"
        "1. First step\n2. Second step\n\n"
        "```python\ndef hello():\n    return 'world'\n```"
    )
    text = f"> show me the steps\n{response}\n\n> what next?\nRun it.\n\n> and then?\nShip it.\n"
    chunks = convo_miner.chunk_exchanges(text)
    assert response in "\n".join(c["content"] for c in chunks)


def test_chunk_by_exchange_keeps_the_line_structure_of_the_preamble():
    preamble = "Notes taken on the staging host:\n\n    make deploy\n    make check"
    text = f"{preamble}\n\n> q one\nanswer one\n\n> q two\nanswer two\n\n> q three\nanswer three\n"
    chunks = convo_miner.chunk_exchanges(text)
    assert chunks[0]["content"].startswith(preamble)


# --- Upstream d313f89a (PR #3275): drawers of both chunkers are slices ---


def _assert_verbatim_slices(content, chunks):
    """The drawers are slices of ``content`` in order, and only blank lines are
    left out between them: every line that holds text is stored unchanged."""
    end = 0
    full = False
    for chunk in chunks:
        text = chunk["content"]
        start = content.find(text, end)
        assert start != -1, f"not a slice of the source: {text!r}"
        skipped = content[end:start]
        assert not skipped.strip()
        assert start == 0 or not skipped or skipped.endswith("\n"), f"lost indent: {text!r}"
        assert end == 0 or not skipped or skipped.startswith("\n") or full
        end = start + len(text)
        full = len(text) == convo_miner.CHUNK_SIZE
    assert not content[end:].strip()


@pytest.mark.parametrize("prompts", [1, 2])
def test_chunk_by_paragraph_keeps_code_indentation(prompts):
    """A session with one or two prompts takes the paragraph path, which used
    to strip the first line of every paragraph."""
    code = (
        "class Cache:\n"
        "    def get(self, key):\n"
        "        return self.data[key]\n"
        "\n"
        "    def put(self, key, value):\n"
        "        self.data[key] = value"
    )
    content = f"> write a cache class please\n{code}\n" + "\n> and then what?\nShip it.\n" * (
        prompts - 1
    )
    stored = "\n\n".join(c["content"] for c in convo_miner.chunk_exchanges(content))
    assert code in stored


def test_chunk_by_paragraph_line_group_keeps_its_indentation():
    content = "\n".join(f"    step_{i}()" for i in range(60))
    chunks = convo_miner.chunk_exchanges(content)
    assert "\n".join(c["content"] for c in chunks) == content


def test_chunk_by_paragraph_tiny_paragraph_keeps_the_blank_lines_before_it():
    content = "A first paragraph of a useful length.\n\n\n\n    pass\n"
    chunks = convo_miner.chunk_exchanges(content)
    assert [c["content"] for c in chunks] == [content.rstrip("\n")]


def test_chunk_by_exchange_user_line_keeps_its_indentation():
    """An indented quote inside a response starts a unit of its own."""
    content = (
        "> how do I install it?\n1. Run this in the project folder:\n\n"
        "    > npm install --save-dev some-package\n\n2. Restart the server.\n"
        "> and then?\nNothing else is needed.\n"
    )
    _assert_verbatim_slices(content, convo_miner.chunk_exchanges(content))


def test_chunk_by_exchange_tiny_unit_keeps_the_blank_line_before_it():
    """Joining a small unit to the previous drawer keeps the separator that
    stood between them in the source, not a single newline."""
    content = (
        "> what should we name the module?\nCall it palace_graph, it maps rooms.\n\n"
        "> ok\n\n"
        "> and the tests?\nMirror the module name under tests/ as usual.\n"
    )
    chunks = convo_miner.chunk_exchanges(content)
    assert chunks[0]["content"].endswith("it maps rooms.\n\n> ok")
    _assert_verbatim_slices(content, chunks)


# --- Upstream 7a69545f (PR #3275): no drawer without text ---


@pytest.mark.parametrize("prompts", [1, 2, 3, 4])
def test_chunk_exchanges_long_blank_run_leaves_no_blank_drawer(prompts):
    """Slices of a long run of spaces used to be filed as drawers with no text
    in them by the exchange path (three or more prompts)."""
    answer = "Before the gap.\n" + " " * 3000 + "\nAfter the gap."
    content = "\n\n".join(f"> question number {n}\n{answer}" for n in range(prompts))
    chunks = convo_miner.chunk_exchanges(content)
    assert all(c["content"].strip() for c in chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    stored = "\n".join(c["content"] for c in chunks)
    assert [line.strip() for line in stored.splitlines() if line.strip()] == [
        line for line in content.splitlines() if line.strip()
    ]


# --- Upstream 87e8baf (PR #732): 0-chunk files get a sentinel ---


def test_register_empty_file_purge_stale_removes_only_scoped_rows():
    """When a file's content now yields nothing, its old drawers for THIS
    extract mode must go (in the same transaction as the sentinel), while
    other scopes' rows survive — upstream PR #2089's over-match class."""
    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "now_empty.jsonl"
        f.write_text("hi\n", encoding="utf-8")
        src = str(f)

        db = PalaceDB(DATABASE_URL)
        wing = "test_register_purge"
        try:
            db.add_drawer(
                wing,
                "general",
                "old exchange drawer " * 10,
                source_file=src,
                chunk_index=0,
                metadata={"ingest_mode": "convos", "extract_mode": "exchange"},
            )
            db.add_drawer(
                wing,
                "decision",
                "general-mode drawer " * 10,
                source_file=src,
                chunk_index=0,
                metadata={"ingest_mode": "convos", "extract_mode": "general"},
            )
            db.register_empty_file(src, wing=wing, purge_stale=True, extract_mode="exchange")
            cur = db.conn().cursor()
            cur.execute(
                "SELECT metadata->>'extract_mode', metadata->>'ingest_mode' "
                "FROM drawers WHERE source_file = %s",
                (src,),
            )
            remaining = cur.fetchall()
            modes = {r[1] for r in remaining}
            assert ("exchange", "convos") not in [(r[0], r[1]) for r in remaining], (
                "stale exchange-mode drawers must be purged"
            )
            assert ("general", "convos") in [(r[0], r[1]) for r in remaining], (
                "the other extract mode's drawers must survive the purge"
            )
            assert "registry" in modes
            assert db.file_already_mined(src, ingest_mode="convos", extract_mode="exchange")
        finally:
            cur = db.conn().cursor()
            cur.execute("DELETE FROM drawers WHERE wing = %s", (wing,))
            db.close()
    finally:
        shutil.rmtree(tmpdir)


def test_register_empty_file_without_purge_keeps_existing_rows():
    """The transient-failure path (normalize() raising) registers the
    sentinel but must NOT delete mined data — a parse hiccup is not proof
    the content is gone (upstream PR #2088's failed-purge lesson)."""
    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "hiccup.jsonl"
        f.write_text("hi\n", encoding="utf-8")
        src = str(f)

        db = PalaceDB(DATABASE_URL)
        wing = "test_register_keep"
        try:
            db.add_drawer(
                wing,
                "general",
                "previously mined drawer " * 10,
                source_file=src,
                chunk_index=0,
                metadata={"ingest_mode": "convos", "extract_mode": "exchange"},
            )
            db.register_empty_file(src, wing=wing)
            cur = db.conn().cursor()
            cur.execute(
                "SELECT COUNT(*) FROM drawers WHERE source_file = %s "
                "AND metadata->>'ingest_mode' = 'convos'",
                (src,),
            )
            assert cur.fetchone()[0] == 1
        finally:
            cur = db.conn().cursor()
            cur.execute("DELETE FROM drawers WHERE wing = %s", (wing,))
            db.close()
    finally:
        shutil.rmtree(tmpdir)


def test_register_empty_file_stores_caller_mtime_not_a_restat():
    """The sentinel must carry the mtime captured with the read, not a fresh
    getmtime() at register time (upstream PR #2088's TOCTOU gap)."""
    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "toctou.jsonl"
        f.write_text("hi\n", encoding="utf-8")
        src = str(f)

        db = PalaceDB(DATABASE_URL)
        wing = "test_register_mtime"
        try:
            db.register_empty_file(src, wing=wing, source_mtime=1234.5)
            cur = db.conn().cursor()
            cur.execute(
                "SELECT metadata->>'source_mtime' FROM drawers WHERE source_file = %s",
                (src,),
            )
            assert float(cur.fetchone()[0]) == 1234.5
        finally:
            cur = db.conn().cursor()
            cur.execute("DELETE FROM drawers WHERE wing = %s", (wing,))
            db.close()
    finally:
        shutil.rmtree(tmpdir)


def test_mine_convos_files_atomically_with_read_time_mtime(monkeypatch):
    """mine_convos must file each transcript through one scoped
    replace_file_drawers call carrying the mtime captured before
    normalize() read the file — session logs are appended to while being
    mined (upstream PRs #2088/#2089)."""

    class RecordingDB:
        def __init__(self):
            self.replace_calls = []

        def file_already_mined(self, source_file, ingest_mode=None, extract_mode=None):
            return False

        def files_already_mined(self, file_mtimes, ingest_mode=None, extract_mode=None):
            return set()

        def content_hash_exists(self, file_content_hash, exclude_source_file):
            return False

        def register_empty_file(self, *args, **kwargs):
            raise AssertionError("should not be called: chunks exist")

        def replace_file_drawers(
            self,
            wing,
            chunks,
            source_file,
            agent="mempalace",
            source_mtime=None,
            ingest_mode=None,
            extract_mode=None,
        ):
            self.replace_calls.append(
                {
                    "chunks": chunks,
                    "source_mtime": source_mtime,
                    "ingest_mode": ingest_mode,
                    "extract_mode": extract_mode,
                }
            )
            return [f"id_{c['chunk_index']}" for c in chunks]

    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "session.jsonl"
        f.write_text("USER: hello\nAI: world\n" * 50, encoding="utf-8")
        real_mtime = f.stat().st_mtime

        db = RecordingDB()
        monkeypatch.setattr(convo_miner, "get_db_instance", lambda palace_path=None: db)
        monkeypatch.setattr(convo_miner, "normalize", lambda path: "USER: hello\nAI: world\n" * 50)
        monkeypatch.setattr(
            convo_miner,
            "chunk_exchanges",
            lambda content: [
                {"content": "exchange one " * 20, "chunk_index": 0},
                {"content": "exchange two " * 20, "chunk_index": 1},
            ],
        )
        # Any later re-stat would observe this bogus value instead.
        monkeypatch.setattr(os.path, "getmtime", lambda path: real_mtime + 9999)

        mine_convos(tmpdir, palace_path=None, wing="test_convo_atomic")

        assert len(db.replace_calls) == 1
        call = db.replace_calls[0]
        assert len(call["chunks"]) == 2
        assert call["ingest_mode"] == "convos"
        assert call["extract_mode"] == "exchange"
        assert call["source_mtime"] == real_mtime
    finally:
        shutil.rmtree(tmpdir)


def test_register_empty_file_makes_file_already_mined_true():
    """A file that produces zero chunks must register a no-embedding sentinel
    so file_already_mined() returns True on the next mine run."""
    tmpdir = tempfile.mkdtemp()
    try:
        empty = Path(tmpdir) / "empty.txt"
        empty.write_text("hi\n", encoding="utf-8")  # well under MIN_CHUNK_SIZE

        db = PalaceDB(DATABASE_URL)
        wing = "test_register_empty"
        try:
            assert db.file_already_mined(str(empty)) is False
            sentinel_id = db.register_empty_file(str(empty), wing=wing)
            assert sentinel_id is not None
            assert db.file_already_mined(str(empty)) is True
        finally:
            cur = db.conn().cursor()
            cur.execute("DELETE FROM drawers WHERE wing = %s", (wing,))
            db.close()
    finally:
        shutil.rmtree(tmpdir)


# --- Content-hash dedup (upstream PR #2050, adapted) ---


def test_mine_convos_skips_duplicate_content_under_new_filename():
    """The same conversation re-exported under a new filename must not
    duplicate every drawer under fresh file+chunk slot IDs (upstream PR
    #2050). The duplicate gets a sentinel so it isn't re-checked every run."""
    tmpdir = tempfile.mkdtemp()
    try:
        convo = (
            "> What is memory?\nMemory is persistence over time.\n\n"
            "> Why does it matter?\nIt enables continuity of thought.\n\n"
            "> How do we build it?\nWith structured vector storage.\n"
        )
        (Path(tmpdir) / "original.txt").write_text(convo, encoding="utf-8")
        (Path(tmpdir) / "re-export.txt").write_text(convo, encoding="utf-8")

        wing = "test_convo_dedup"
        mine_convos(tmpdir, palace_path=None, wing=wing)

        db = PalaceDB(DATABASE_URL)
        try:
            cur = db.conn().cursor()
            cur.execute(
                "SELECT COUNT(DISTINCT source_file) FROM drawers "
                "WHERE wing = %s AND embedding IS NOT NULL",
                (wing,),
            )
            assert cur.fetchone()[0] == 1, (
                "both files were mined — duplicate content was not detected"
            )
            # The duplicate carries a registry sentinel, not real drawers.
            cur.execute(
                "SELECT COUNT(*) FROM drawers WHERE wing = %s "
                "AND metadata->>'ingest_mode' = 'registry'",
                (wing,),
            )
            assert cur.fetchone()[0] == 1
        finally:
            cur = db.conn().cursor()
            cur.execute("DELETE FROM drawers WHERE wing = %s", (wing,))
            db.close()
    finally:
        shutil.rmtree(tmpdir)


def test_content_hash_exists_excludes_own_source_file():
    """A touch'd but unchanged file must still re-mine under its own name —
    its own rows may not satisfy the duplicate probe."""
    import hashlib as _hashlib

    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "own.txt"
        f.write_text("> q\nsome answer content here\n", encoding="utf-8")
        src = str(f)
        h = _hashlib.md5(b"probe-content").hexdigest()

        db = PalaceDB(DATABASE_URL)
        wing = "test_hash_probe"
        try:
            db.add_drawer(
                wing,
                "general",
                "probe drawer content " * 5,
                source_file=src,
                chunk_index=0,
                metadata={"file_content_hash": h},
            )
            assert db.content_hash_exists(h, src) is False
            assert db.content_hash_exists(h, "/some/other/file.txt") is True
        finally:
            cur = db.conn().cursor()
            cur.execute("DELETE FROM drawers WHERE wing = %s", (wing,))
            db.close()
    finally:
        shutil.rmtree(tmpdir)


# --- Authored timestamps (upstream cff43ad, #1890) ---


def test_extract_authored_at_takes_latest_timestamp():
    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "session.jsonl"
        f.write_text(
            '{"timestamp": "2026-07-01T10:00:00Z", "type": "user"}\n'
            '{"timestamp": "2026-07-03T09:30:00Z", "type": "assistant"}\n'
            '{"timestamp": "2026-07-02T08:00:00Z", "type": "user"}\n',
            encoding="utf-8",
        )
        assert convo_miner._extract_authored_at(f) == "2026-07-03T09:30:00Z"
    finally:
        shutil.rmtree(tmpdir)


def test_extract_authored_at_tolerates_bad_lines_and_non_string_timestamps():
    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "messy.jsonl"
        f.write_text(
            "not json at all\n"
            '{"timestamp": 1234567890}\n'
            '{"no_timestamp": true}\n'
            '{"timestamp": "2026-06-15T12:00:00Z"}\n',
            encoding="utf-8",
        )
        assert convo_miner._extract_authored_at(f) == "2026-06-15T12:00:00Z"
    finally:
        shutil.rmtree(tmpdir)


def test_extract_authored_at_none_for_non_jsonl():
    tmpdir = tempfile.mkdtemp()
    try:
        f = Path(tmpdir) / "notes.md"
        f.write_text("> hello\nworld\n", encoding="utf-8")
        assert convo_miner._extract_authored_at(f) is None
        assert convo_miner._extract_authored_at(Path(tmpdir) / "missing.jsonl") is None
    finally:
        shutil.rmtree(tmpdir)
