#!/usr/bin/env python3
"""
convo_miner.py — Mine conversations into the palace.

Ingests chat exports (Claude Code, ChatGPT, Slack, plain text transcripts).
Normalizes format, chunks by exchange pair (Q+A = one unit), files to palace.

Same palace as project mining. Different ingest strategy.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

from .db import get_db

from .normalize import normalize


# File types that might contain conversations
CONVO_EXTENSIONS = {
    ".txt",
    ".md",
    ".json",
    ".jsonl",
}

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".next",
    ".mempalace",
    "tool-results",
    "memory",
}

MIN_CHUNK_SIZE = 30
CHUNK_SIZE = 800  # chars per drawer — align with miner.py

# Hard ceiling on per-file size at scan time. Ported from upstream 1d19dfc
# (PR #252) — protects against OOM on pathological transcript files.
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


# =============================================================================
# CHUNKING — exchange pairs for conversations
# =============================================================================


def chunk_exchanges(content: str) -> list:
    """
    Chunk by exchange pair: one > turn + AI response = one unit.
    Falls back to paragraph chunking if no > markers.
    """
    lines = content.split("\n")
    quote_lines = sum(1 for line in lines if line.strip().startswith(">"))

    if quote_lines >= 3:
        chunks = _chunk_by_exchange(lines)
    else:
        chunks = _chunk_by_paragraph(content)

    # Splitting a long run of whitespace can leave a slice with no text in it.
    chunks = [chunk for chunk in chunks if chunk["content"].strip()]
    for index, chunk in enumerate(chunks):
        chunk["chunk_index"] = index
    return chunks


def _chunk_by_exchange(lines: list) -> list:
    """One user turn (>) + the AI response that follows = one or more chunks.

    Every non-blank line lands in a chunk (adapted from upstream 66a354bf,
    PR #2591). A response runs until the next user turn — a ``---`` rule
    inside it is part of the response — and any text before the first user
    turn is filed as its own unit. When a unit exceeds CHUNK_SIZE it is
    split across consecutive drawers.
    """
    chunks = []
    i = 0

    preamble = []
    while i < len(lines) and not lines[i].strip().startswith(">"):
        preamble.append(lines[i])
        i += 1
    raw_preamble = "\n".join(preamble)
    _emit_bounded(chunks, raw_preamble.strip("\n"))
    # What stood between the previous unit and the next one in the source, so
    # that a unit small enough to join a drawer is joined as it was written.
    gap = "\n" * (len(raw_preamble) - len(raw_preamble.rstrip("\n")) + 1)

    while i < len(lines):
        # Lines are kept as-is: blank lines and indentation carry meaning
        # (paragraph breaks, list/code structure) and must survive verbatim.
        unit = [lines[i]]
        i += 1
        while i < len(lines) and not lines[i].strip().startswith(">"):
            unit.append(lines[i])
            i += 1

        # Trim only the blank lines left by the loop stopping at the next turn.
        raw_unit = "\n".join(unit)
        content = raw_unit.rstrip("\n")
        _emit_bounded(chunks, content, joiner=gap)
        gap = "\n" * (len(raw_unit) - len(content) + 1)

    return chunks


def _emit_bounded(chunks: list, content: str, joiner: str = "\n") -> None:
    """Append ``content`` as one or more drawers, none exceeding CHUNK_SIZE.

    Nothing but whitespace is ever dropped. A unit whose stripped length is
    at or below MIN_CHUNK_SIZE is too small to be a useful drawer on its
    own, so it is appended to the previous drawer (joined by ``joiner``)
    when that still fits in CHUNK_SIZE, and emitted as its own drawer
    otherwise.
    """
    if not content.strip():
        return
    if len(content.strip()) <= MIN_CHUNK_SIZE and chunks:
        merged = chunks[-1]["content"] + joiner + content
        if len(merged) <= CHUNK_SIZE:
            chunks[-1]["content"] = merged
            return
    for piece in _split_bounded(content):
        chunks.append({"content": piece, "chunk_index": len(chunks)})


def _split_bounded(content: str) -> list:
    """Split ``content`` into slices of at most CHUNK_SIZE characters.

    The slices concatenate back to exactly ``content``. Each cut lands just
    after the last whitespace in the back half of its window, so words are
    not cut in two; a window with no whitespace there is cut at CHUNK_SIZE.
    Scanning one window at a time keeps this linear.
    """
    pieces = []
    start = 0
    while len(content) - start > CHUNK_SIZE:
        limit = start + CHUNK_SIZE
        floor = start + CHUNK_SIZE // 2
        cut = max(content.rfind(ws, floor, limit) for ws in (" ", "\n", "\t"))
        cut = cut + 1 if cut != -1 else limit
        pieces.append(content[start:cut])
        start = cut
    pieces.append(content[start:])
    return pieces


def _chunk_by_paragraph(content: str) -> list:
    """Fallback: chunk by paragraph breaks.

    Drawers are slices of ``content``: indentation and blank lines inside one
    stay as written, and only blank lines between two drawers are left out.
    """
    chunks = []
    body = content.strip("\n")
    # Units at even positions, the newlines that separate them at odd ones.
    parts = re.split(r"(\n{2,})", body)

    # If no paragraph breaks and long content, chunk by line groups
    if sum(1 for part in parts if part.strip()) <= 1 and body.count("\n") > 20:
        lines = body.split("\n")
        parts = []
        for i in range(0, len(lines), 25):
            parts += ["\n".join(lines[i : i + 25]), "\n"]

    # What stood between the last drawer and the next unit, so that a unit
    # small enough to join that drawer is joined as it was written.
    gap = ""
    for part in parts:
        if part.strip():
            _emit_bounded(chunks, part, joiner=gap)
            gap = ""
        else:
            gap += part

    return chunks


# =============================================================================
# ROOM DETECTION — topic-based for conversations
# =============================================================================

TOPIC_KEYWORDS = {
    "technical": [
        "code",
        "python",
        "function",
        "bug",
        "error",
        "api",
        "database",
        "server",
        "deploy",
        "git",
        "test",
        "debug",
        "refactor",
    ],
    "architecture": [
        "architecture",
        "design",
        "pattern",
        "structure",
        "schema",
        "interface",
        "module",
        "component",
        "service",
        "layer",
    ],
    "planning": [
        "plan",
        "roadmap",
        "milestone",
        "deadline",
        "priority",
        "sprint",
        "backlog",
        "scope",
        "requirement",
        "spec",
    ],
    "decisions": [
        "decided",
        "chose",
        "picked",
        "switched",
        "migrated",
        "replaced",
        "trade-off",
        "alternative",
        "option",
        "approach",
    ],
    "problems": [
        "problem",
        "issue",
        "broken",
        "failed",
        "crash",
        "stuck",
        "workaround",
        "fix",
        "solved",
        "resolved",
    ],
}


def detect_convo_room(content: str) -> str:
    """Score conversation content against topic keywords."""
    content_lower = content[:3000].lower()
    scores = {}
    for room, keywords in TOPIC_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in content_lower)
        if score > 0:
            scores[room] = score
    if scores:
        return max(scores, key=scores.get)
    return "general"


# =============================================================================
# PALACE OPERATIONS
# =============================================================================


def get_db_instance(palace_path: str = None):
    return get_db()


def _extract_authored_at(filepath):
    """Most-recent message timestamp in a transcript, used as the drawer's authored date.

    Both Claude Code and Codex JSONL transcripts carry a top-level ISO-8601
    ``timestamp`` on each line. We take the max so ``authored_at`` reflects
    when the content was actually written, independent of when it was mined
    (``filed_at``). This restores chronology: a session from days ago keeps
    its real date even when re-mined today, instead of every drawer
    collapsing to ingest time. Returns None for formats without per-line
    timestamps (e.g. plain ``.md``). Port of upstream cff43ad (#1890).
    """
    path = Path(filepath)
    if path.suffix != ".jsonl":
        return None
    latest = None
    try:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ts = json.loads(line).get("timestamp")
                except (ValueError, TypeError, AttributeError):
                    continue
                # ISO-8601 timestamps are strings; guard against a non-string
                # ``timestamp`` so a malformed line can't raise TypeError on
                # compare.
                if isinstance(ts, str) and (latest is None or ts > latest):
                    latest = ts
    except OSError:
        return None
    return latest


def file_already_mined(db, source_file: str, extract_mode: str = "exchange") -> bool:
    # Scoped to this pass's extract mode so exchange-mode and general-mode
    # drawers for the same transcript track their own freshness (see
    # PalaceDB._scope_clause, upstream PR #2089's over-match class).
    return db.file_already_mined(source_file, ingest_mode="convos", extract_mode=extract_mode)


# =============================================================================
# SCAN FOR CONVERSATION FILES
# =============================================================================


def scan_convos(convo_dir: str, include_subagents: bool = True) -> list:
    """Find all potential conversation files.

    Subagent transcripts (``<session-uuid>/subagents/agent-*.jsonl``) are
    mined by default. Upstream 5f425ba4 / a3350ec5 (PR #1217) prunes them
    as noise; this fork keeps them because they carry the agents' own
    findings and reports, and they are often the only copy left once old
    transcripts are cleaned up. Pass ``include_subagents=False`` to prune
    directories named ``subagents``. The match is case-insensitive on the whole directory name, so
    ``mysubagents`` is untouched. It lives here, not in SKIP_DIRS, because
    project mining must keep descending into a code project's own
    ``subagents/`` directories.
    """
    convo_path = Path(convo_dir).expanduser().resolve()
    files = []
    for root, dirs, filenames in os.walk(convo_path):
        dirs[:] = [
            d
            for d in dirs
            if d not in SKIP_DIRS and (include_subagents or d.lower() != "subagents")
        ]
        for filename in filenames:
            if filename.endswith(".meta.json"):
                continue
            # Workflow run state, not a conversation. Ported from upstream
            # 4e82b1ef + 9beef20b (PR #2716), that filter only.
            if (
                filename.startswith("wf_")
                and filename.endswith(".json")
                and os.path.basename(root) == "workflows"
            ):
                continue
            filepath = Path(root) / filename
            if filepath.suffix.lower() in CONVO_EXTENSIONS:
                # Skip symlinks and oversized files. Ported from upstream
                # 1d19dfc (PR #252).
                if filepath.is_symlink():
                    continue
                try:
                    if filepath.stat().st_size > MAX_FILE_SIZE:
                        continue
                except OSError:
                    continue
                files.append(filepath)
    return files


# =============================================================================
# MINE CONVERSATIONS
# =============================================================================


def mine_convos(
    convo_dir: str,
    palace_path: str,
    wing: str = None,
    agent: str = "mempalace",
    limit: int = 0,
    dry_run: bool = False,
    extract_mode: str = "exchange",
    include_subagents: bool = True,
):
    """Mine a directory of conversation files into the palace.

    extract_mode:
        "exchange" — default exchange-pair chunking (Q+A = one unit)
        "general"  — general extractor: decisions, preferences, milestones, problems, emotions

    include_subagents: mine ``subagents/`` transcripts (default True, see
    scan_convos).
    """

    convo_path = Path(convo_dir).expanduser().resolve()
    if not wing:
        wing = convo_path.name.lower().replace(" ", "_").replace("-", "_")

    files = scan_convos(convo_dir, include_subagents=include_subagents)
    if limit > 0:
        files = files[:limit]

    print(f"\n{'=' * 55}")
    print("  MemPalace Mine — Conversations")
    print(f"{'=' * 55}")
    print(f"  Wing:    {wing}")
    print(f"  Source:  {convo_path}")
    print(f"  Files:   {len(files)}")
    print("  Palace:  PostgreSQL")
    if dry_run:
        print("  DRY RUN — nothing will be filed")
    print(f"{'-' * 55}\n")

    db = get_db_instance(palace_path) if not dry_run else None

    total_drawers = 0
    files_skipped = 0
    room_counts = defaultdict(int)

    # Bulk freshness pre-fetch: one query for the whole scan instead of one
    # per transcript (see miner.mine / PalaceDB.files_already_mined).
    fresh = set()
    if not dry_run and files:
        stats = []
        for f in files:
            try:
                stats.append((str(f), f.stat().st_mtime))
            except OSError:
                continue
        fresh = db.files_already_mined(stats, ingest_mode="convos", extract_mode=extract_mode)

    for i, filepath in enumerate(files, 1):
        source_file = str(filepath)

        # Skip if already filed (bulk snapshot above)
        if not dry_run and source_file in fresh:
            files_skipped += 1
            continue

        # Capture the mtime BEFORE normalize() reads the file, so the stored
        # value is paired with the content actually chunked. Claude Code
        # session logs are appended to while being mined — a later re-stat
        # would stamp the drawers as covering the appended tail and the next
        # mine would skip it forever (upstream PR #2088's TOCTOU gap).
        try:
            source_mtime = filepath.stat().st_mtime
        except OSError:
            source_mtime = None

        # Normalize format
        try:
            content = normalize(str(filepath))
        except (OSError, ValueError):
            # Possibly transient failure: register the sentinel so the run
            # doesn't re-read the file forever, but do NOT purge existing
            # drawers — a parse hiccup must not destroy mined data
            # (upstream PR #2088's failed-purge lesson).
            if not dry_run:
                db.register_empty_file(source_file, wing, agent, source_mtime=source_mtime)
            continue

        if not content or len(content.strip()) < MIN_CHUNK_SIZE:
            # Genuinely empty content: this pass's old drawers (if any) no
            # longer have a source — purge them along with registering the
            # sentinel (upstream PR #2089: a rebuild must not leave rows
            # its own pass no longer owns).
            if not dry_run:
                db.register_empty_file(
                    source_file,
                    wing,
                    agent,
                    source_mtime=source_mtime,
                    purge_stale=True,
                    extract_mode=extract_mode,
                )
            continue

        # Content dedup (adapted from upstream PR #2050): the same
        # conversation re-exported under a new filename must not duplicate
        # every drawer under fresh file+chunk slot IDs. Hash the whole
        # normalized transcript; if another file already carries it, skip
        # this one and register the sentinel so it isn't re-checked every
        # run. The file's own rows are excluded, so a renamed-in-place or
        # touch'd file still re-mines under its own name.
        content_hash = hashlib.md5(content.encode()).hexdigest()
        if not dry_run and db.content_hash_exists(content_hash, source_file):
            db.register_empty_file(source_file, wing, agent, source_mtime=source_mtime)
            files_skipped += 1
            print(f"  = [{i:4}/{len(files)}] {filepath.name[:50]:50} duplicate content, skipped")
            continue

        # Chunk — either exchange pairs or general extraction
        if extract_mode == "general":
            from .general_extractor import extract_memories

            chunks = extract_memories(content)
            # Each chunk already has memory_type; use it as the room name
        else:
            chunks = chunk_exchanges(content)

        if not chunks:
            if not dry_run:
                db.register_empty_file(
                    source_file,
                    wing,
                    agent,
                    source_mtime=source_mtime,
                    purge_stale=True,
                    extract_mode=extract_mode,
                )
            continue

        # Detect room from content (general mode uses memory_type instead)
        if extract_mode != "general":
            room = detect_convo_room(content)
        else:
            room = None  # set per-chunk below

        if dry_run:
            if extract_mode == "general":
                from collections import Counter

                type_counts = Counter(c.get("memory_type", "general") for c in chunks)
                types_str = ", ".join(f"{t}:{n}" for t, n in type_counts.most_common())
                print(f"    [DRY RUN] {filepath.name} → {len(chunks)} memories ({types_str})")
            else:
                print(f"    [DRY RUN] {filepath.name} → room:{room} ({len(chunks)} drawers)")
            total_drawers += len(chunks)
            # Track room counts
            if extract_mode == "general":
                for c in chunks:
                    room_counts[c.get("memory_type", "general")] += 1
            else:
                room_counts[room] += 1
            continue

        if extract_mode != "general":
            room_counts[room] += 1

        # File the whole transcript through one atomic replace: stale-row
        # purge (scoped to this extract mode) and every insert commit
        # together, so a mine killed mid-file leaves the previous state
        # intact and re-chunked exchanges don't leave orphaned tail rows
        # (upstream PRs #2088/#2089, adapted — see
        # PalaceDB.replace_file_drawers).
        # Authored timestamp (upstream cff43ad #1890): the transcript's own
        # chronology, so a bulk re-mine doesn't collapse every drawer to
        # ingest time. None for formats without per-line timestamps.
        authored_at = _extract_authored_at(filepath)

        payload = []
        for chunk in chunks:
            chunk_room = chunk.get("memory_type", room) if extract_mode == "general" else room
            if extract_mode == "general":
                room_counts[chunk_room] += 1
            chunk_meta = {"file_content_hash": content_hash}
            if authored_at:
                chunk_meta["authored_at"] = authored_at
            payload.append(
                {
                    "room": chunk_room,
                    "content": chunk["content"],
                    "chunk_index": chunk["chunk_index"],
                    "metadata": chunk_meta,
                }
            )
        filed_ids = db.replace_file_drawers(
            wing,
            payload,
            source_file,
            agent=agent,
            source_mtime=source_mtime,
            ingest_mode="convos",
            extract_mode=extract_mode,
        )
        drawers_added = len(filed_ids)

        total_drawers += drawers_added
        print(f"  ✓ [{i:4}/{len(files)}] {filepath.name[:50]:50} +{drawers_added}")

    print(f"\n{'=' * 55}")
    print("  Done.")
    print(f"  Files processed: {len(files) - files_skipped}")
    print(f"  Files skipped (already filed): {files_skipped}")
    print(f"  Drawers filed: {total_drawers}")
    if room_counts:
        print("\n  By room:")
        for room, count in sorted(room_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"    {room:20} {count} files")
    print('\n  Next: mempalace search "what you\'re looking for"')
    print(f"{'=' * 55}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convo_miner.py <convo_dir> [--palace PATH] [--limit N] [--dry-run]")
        sys.exit(1)
    from .config import MempalaceConfig

    mine_convos(sys.argv[1], palace_path=MempalaceConfig().palace_path)
