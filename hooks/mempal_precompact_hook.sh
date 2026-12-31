#!/bin/bash
# MEMPALACE PRE-COMPACT HOOK — Emergency save before compaction
#
# Claude Code "PreCompact" hook. Fires RIGHT BEFORE the conversation
# gets compressed to free up context window space.
#
# This is the safety net. When compaction happens, the AI loses detailed
# context about what was discussed. This hook forces one final save of
# EVERYTHING before that happens.
#
# Unlike the save hook (which triggers every N exchanges), this mines on
# every compaction and blocks the first one of a session.
#
# === INSTALL ===
# Add to .claude/settings.local.json:
#
#   "hooks": {
#     "PreCompact": [{
#       "hooks": [{
#         "type": "command",
#         "command": "/absolute/path/to/mempal_precompact_hook.sh",
#         "timeout": 30
#       }]
#     }]
#   }
#
# For Codex CLI, add to .codex/hooks.json:
#
#   "PreCompact": [{
#     "type": "command",
#     "command": "/absolute/path/to/mempal_precompact_hook.sh",
#     "timeout": 30
#   }]
#
# === HOW IT WORKS ===
#
# Claude Code sends JSON on stdin with:
#   session_id — unique session identifier
#
# The first compaction returns decision: "block" with a reason telling the AI
# to file its diary and KG facts; the next one within an hour goes through.
#
# === MEMPALACE CLI ===
# The hook ALWAYS mines the active conversation transcript synchronously
# before compaction, routed through Docker via mine-wrapper.sh (the host
# python has none of the PG-era dependencies — see the wrapper header).
# MEMPAL_DIR is an *additional*, optional target for project files — it
# does not replace the conversation mine.

STATE_DIR="$HOME/.mempalace/hook_state"
mkdir -p "$STATE_DIR"

# Miner command. Resolves to the repo's docker wrapper next to hooks/;
# MEMPAL_MINE_CMD overrides it (used by tests to stub the docker layer).
HOOK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINE_CMD="${MEMPAL_MINE_CMD:-$HOOK_DIR/../mine-wrapper.sh}"

# Optional: project directory (code / notes / docs) to also mine before
# compaction. Mined with `--mode projects`. The conversation transcript
# is always mined regardless — this is purely additive.
# Example: MEMPAL_DIR="$HOME/projects/my_app"
MEMPAL_DIR=""

# Validate transcript path — same shape check as mempal_save_hook.sh.
is_valid_transcript_path() {
    local path="$1"
    [ -n "$path" ] || return 1
    case "$path" in
        *.json|*.jsonl) ;;
        *) return 1 ;;
    esac
    case "/$path/" in
        */../*) return 1 ;;
    esac
    return 0
}

# Read JSON input from stdin
INPUT=$(cat)

SESSION_ID=$(echo "$INPUT" | python3 -I -c "import sys,json; print(json.load(sys.stdin).get('session_id','unknown'))" 2>/dev/null)
SESSION_ID=$(echo "$SESSION_ID" | tr -cd 'a-zA-Z0-9_-')
[ -z "$SESSION_ID" ] && SESSION_ID="unknown"
TRANSCRIPT_PATH=$(echo "$INPUT" | python3 -I -c "import sys,json; print(json.load(sys.stdin).get('transcript_path',''))" 2>/dev/null)
TRANSCRIPT_PATH="${TRANSCRIPT_PATH/#\~/$HOME}"

echo "[$(date '+%H:%M:%S')] PRE-COMPACT triggered for session $SESSION_ID" >> "$STATE_DIR/hook.log"

# Run ingest synchronously so memories land before compaction. Two
# independent targets — both run if both are set:
#   1. TRANSCRIPT_PATH (from Claude Code) → parent dir, --mode convos
#   2. MEMPAL_DIR → --mode projects
# Adapted from upstream MemPalace eb4de04 (PR #1231 by @igorls).
if is_valid_transcript_path "$TRANSCRIPT_PATH" && [ -f "$TRANSCRIPT_PATH" ]; then
    "$MINE_CMD" "$(dirname "$TRANSCRIPT_PATH")" --mode convos \
        >> "$STATE_DIR/hook.log" 2>&1
elif [ -n "$TRANSCRIPT_PATH" ]; then
    echo "[$(date '+%H:%M:%S')] Skipping invalid transcript path: $TRANSCRIPT_PATH" \
        >> "$STATE_DIR/hook.log"
fi
if [ -n "$MEMPAL_DIR" ] && [ -d "$MEMPAL_DIR" ]; then
    "$MINE_CMD" "$MEMPAL_DIR" --mode projects \
        >> "$STATE_DIR/hook.log" 2>&1
fi

# Block only the first compaction of a session, so the AI can file what matters
# through the MCP tools; the next one (within MARKER_TTL) goes through.
MARKER_TTL=3600
MARKER="$STATE_DIR/blocked_${SESSION_ID}"
if [ -f "$MARKER" ]; then
    AGE=$(( $(date +%s) - $(stat -c %Y "$MARKER" 2>/dev/null || stat -f %m "$MARKER" 2>/dev/null || echo 0) ))
    rm -f "$MARKER"
    if [ "$AGE" -lt "$MARKER_TTL" ]; then
        exit 0
    fi
fi
touch "$MARKER"

cat << 'HOOKJSON'
{
  "decision": "block",
  "reason": "COMPACTION IMMINENT — mempalace est ta mémoire long-terme partagée et le transcript compacté ne la met pas à jour. Avant de laisser /compact réduire ton contexte, mets-la à jour via ses outils MCP :\n\n1) mcp__mempalace__mempalace_diary_write — résume cette session (ce qui s'est passé, ce que tu as appris, ce qui compte). Toujours.\n2) mcp__mempalace__mempalace_kg_add — pour chaque fait stable nouveau (personne, projet, décision durable, préférence), et mcp__mempalace__mempalace_kg_invalidate sur les anciens faits qui ont changé.\n\nEnsuite, redemande /compact à l'utilisateur : la prochaine compaction passera sans repasser par ce hook."
}
HOOKJSON
