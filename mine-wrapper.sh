#!/usr/bin/env bash
# Docker-routed miner for the MemPalace hooks.
#
# The hooks used to run `python3 -m mempalace mine ...` with the host
# interpreter, which has none of the PG-era dependencies (psycopg2,
# sentence-transformers) — every hook-triggered mine died on import and the
# failure only ever landed in hook.log. The only complete runtime is the
# Docker image the MCP server already uses (see mcp-wrapper.sh), so route
# hook mining through the same image.
#
# Usage: mine-wrapper.sh <host-path> --mode convos|projects
#
# Host→container path translation (mounts added per prefix):
#   $HOME/.claude/projects/...  → /transcripts/...   (~/.claude/projects ro)
#   $HOME/dev/...               → /projects/...      (same convention as compose)
#   anything else               → /mine-target       (the dir itself, ro)
#
# Mining runs on CPU (no --gpus): it's an unattended background job and must
# not reserve the dGPU out from under an interactive session. Concurrent
# invocations (Stop + SessionEnd racing, several sessions ending at once)
# serialize through a flock. By default it is non-blocking — if a mine is
# already running the new one is skipped. The background calls (Stop and
# SessionEnd hooks) set MEMPAL_MINE_LOCK_WAIT=<seconds> to queue instead:
# the next trigger only catches up for the same project, so a skipped last
# mine would be lost for a project never reopened. Ported from upstream
# e5687ce0 (PR #3148). Running a queued mine again is cheap: the miner is
# idempotent (mtime-aware file_already_mined).

set -euo pipefail

COMPOSE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="$COMPOSE_DIR/docker-compose.yml"
PROJECT="mempalace"
NETWORK="${PROJECT}_default"
IMAGE="${PROJECT}-${PROJECT}"
DB_URL="postgresql://mempalace:mempalace@postgres:5432/mempalace"
STATE_DIR="$HOME/.mempalace/hook_state"
mkdir -p "$STATE_DIR"

HOST_PATH="${1:-}"
shift || true
if [ -z "$HOST_PATH" ]; then
    echo "usage: mine-wrapper.sh <host-path> --mode convos|projects" >&2
    exit 2
fi

# ── Client workstation: the palace lives on another machine ─────────
# Mining here would fill a local database that no MCP server reads.
if [ -e "$HOME/.mempalace/no_local_mine" ]; then
    exit 0
fi

# ── Serialize concurrent mines (skip, or queue when asked) ──────────
LOCK_WAIT="${MEMPAL_MINE_LOCK_WAIT:-0}"
exec 9>"$STATE_DIR/mine.lock"
if ! flock -w "$LOCK_WAIT" 9; then
    echo "[$(date '+%H:%M:%S')] mine-wrapper: mine already running, waited ${LOCK_WAIT}s, skipping $HOST_PATH" \
        >> "$STATE_DIR/hook.log"
    exit 0
fi

# ── Host → container path translation ───────────────────────────────
extra_mounts=()
case "$HOST_PATH" in
    "$HOME/.claude/projects"*)
        CONTAINER_PATH="/transcripts${HOST_PATH#"$HOME/.claude/projects"}"
        extra_mounts+=(-v "$HOME/.claude/projects:/transcripts:ro")
        ;;
    "$HOME/dev"*)
        CONTAINER_PATH="/projects${HOST_PATH#"$HOME/dev"}"
        extra_mounts+=(-v "$HOME/dev:/projects:ro")
        ;;
    *)
        CONTAINER_PATH="/mine-target"
        extra_mounts+=(-v "$HOST_PATH:/mine-target:ro")
        ;;
esac

# ── Ensure postgres is up and the image exists ──────────────────────
docker compose -f "$COMPOSE_FILE" up -d postgres >/dev/null 2>&1
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker compose -f "$COMPOSE_FILE" build mempalace >/dev/null 2>&1
fi

# ── Persistent worker: no veth per mine ─────────────────────────────
# A `docker run` per mine creates a veth on every Stop hook, and each new
# veth makes NetworkManager drop Chrome's connections (ERR_NETWORK_CHANGED,
# Drive downloads failing with "Check internet connection"). The common
# prefixes go through one long-lived container (`docker exec`); it is only
# (re)created when missing or when the image was rebuilt.
WORKER="${PROJECT}-miner"
if [ ${#extra_mounts[@]} -gt 0 ] && [ "$CONTAINER_PATH" != "/mine-target" ]; then
    want_image=$(docker image inspect -f '{{.Id}}' "$IMAGE")
    have_image=$(docker inspect -f '{{.Image}}' "$WORKER" 2>/dev/null || true)
    running=$(docker inspect -f '{{.State.Running}}' "$WORKER" 2>/dev/null || true)
    if [ "$have_image" != "$want_image" ] || [ "$running" != "true" ]; then
        docker rm -f "$WORKER" >/dev/null 2>&1 || true
        docker run -d --name "$WORKER" \
            --restart unless-stopped \
            --network "$NETWORK" \
            -e "DATABASE_URL=$DB_URL" \
            -e "PYTHONPATH=/app" \
            -e "MEMPALACE_DEVICE=cpu" \
            -v "${PROJECT}_model-cache:/root/.cache" \
            -v "$COMPOSE_DIR/mempalace:/app/mempalace:ro" \
            -v "$HOME/.claude/projects:/transcripts:ro" \
            -v "$HOME/dev:/projects:ro" \
            --entrypoint sleep \
            "$IMAGE" infinity >/dev/null
    fi
    exec docker exec -i "$WORKER" python -m mempalace mine "$CONTAINER_PATH" "$@"
fi

exec docker run --rm -i \
    --name "mempalace-mine-$$" \
    --network "$NETWORK" \
    -e "DATABASE_URL=$DB_URL" \
    -e "PYTHONPATH=/app" \
    -e "MEMPALACE_DEVICE=cpu" \
    -v "${PROJECT}_model-cache:/root/.cache" \
    -v "$COMPOSE_DIR/mempalace:/app/mempalace:ro" \
    "${extra_mounts[@]}" \
    --entrypoint python \
    "$IMAGE" -m mempalace mine "$CONTAINER_PATH" "$@"
