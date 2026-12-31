"""
test_hooks.py — Tests for the bash hooks and the docker mine wrapper.

The hooks honor MEMPAL_MINE_CMD so tests can substitute a stub that records
its argv instead of spinning up Docker; mine-wrapper.sh itself is tested
with a fake `docker` binary injected via PATH.
"""

import fcntl
import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HOOKS = REPO / "hooks"


@pytest.fixture()
def hook_env(tmp_path):
    """Isolated HOME + argv-recording mine stub for hook invocations."""
    home = tmp_path / "home"
    home.mkdir()
    calls = tmp_path / "mine_calls.log"
    stub = tmp_path / "mine_stub.sh"
    stub.write_text('#!/bin/bash\necho "$@" >> "%s"\n' % calls)
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ, HOME=str(home), MEMPAL_MINE_CMD=str(stub))
    return env, home, calls


def _run_hook(script, payload, env):
    return subprocess.run(
        ["bash", str(script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )


def _wait_for(path, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.05)
    return False


def _user_entry(content, **extra):
    """One transcript line shaped like Claude Code's JSONL (type + message)."""
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}, **extra})


def _make_transcript(home, n_user_messages, noise=()):
    tdir = home / ".claude" / "projects" / "-home-sam-dev-someproj"
    tdir.mkdir(parents=True)
    lines = [_user_entry(f"msg {i}") for i in range(n_user_messages)]
    lines.extend(noise)
    transcript = tdir / "abc-123.jsonl"
    transcript.write_text("\n".join(lines) + "\n")
    return transcript


# ── SessionEnd hook (port of upstream d09392c) ───────────────────────────


class TestSessionEndHook:
    def test_mines_transcript_in_background_and_returns_immediately(self, hook_env):
        env, home, calls = hook_env
        transcript = _make_transcript(home, 3)
        start = time.monotonic()
        result = _run_hook(
            HOOKS / "mempal_sessionend_hook.sh",
            {"session_id": "abc-123", "transcript_path": str(transcript)},
            env,
        )
        elapsed = time.monotonic() - start
        assert result.returncode == 0
        assert json.loads(result.stdout.strip()) == {}
        assert elapsed < 5, "SessionEnd must return well within its budget"
        assert _wait_for(calls), "detached mine never ran"
        assert calls.read_text().strip() == f"{transcript.parent} --mode convos"

    def test_rejects_traversal_path(self, hook_env):
        env, home, calls = hook_env
        result = _run_hook(
            HOOKS / "mempal_sessionend_hook.sh",
            {"session_id": "abc-123", "transcript_path": "/tmp/../etc/x.jsonl"},
            env,
        )
        assert result.returncode == 0
        assert json.loads(result.stdout.strip()) == {}
        time.sleep(0.3)
        assert not calls.exists(), "mine must not run on an invalid path"

    def test_rejects_non_jsonl_path(self, hook_env):
        env, home, calls = hook_env
        result = _run_hook(
            HOOKS / "mempal_sessionend_hook.sh",
            {"session_id": "abc-123", "transcript_path": "/etc/passwd"},
            env,
        )
        assert result.returncode == 0
        time.sleep(0.3)
        assert not calls.exists()


# ── Stop hook routes its mine through the wrapper ────────────────────────


class TestSaveHookMineRouting:
    def test_below_interval_no_mine_no_block(self, hook_env):
        env, home, calls = hook_env
        transcript = _make_transcript(home, 3)
        result = _run_hook(
            HOOKS / "mempal_save_hook.sh",
            {"session_id": "abc-123", "transcript_path": str(transcript)},
            env,
        )
        assert json.loads(result.stdout.strip()) == {}
        time.sleep(0.3)
        assert not calls.exists()

    def test_at_interval_blocks_and_mines_via_wrapper(self, hook_env):
        env, home, calls = hook_env
        transcript = _make_transcript(home, 20)
        result = _run_hook(
            HOOKS / "mempal_save_hook.sh",
            {"session_id": "abc-123", "transcript_path": str(transcript)},
            env,
        )
        out = json.loads(result.stdout.strip())
        assert out["decision"] == "block"
        assert 'wing="wing_someproj"' in out["reason"]
        assert _wait_for(calls), "mine never ran at save interval"
        assert calls.read_text().strip() == f"{transcript.parent} --mode convos"

    def test_non_prompt_entries_do_not_count_toward_interval(self, hook_env):
        env, home, calls = hook_env
        noise = [
            _user_entry([{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]),
            _user_entry("<task-notification>done</task-notification>"),
            _user_entry("<local-command-stdout>x</local-command-stdout>"),
            _user_entry("<command-name>/clear</command-name>"),
            _user_entry("<system-reminder>r</system-reminder>"),
            _user_entry("Stop hook feedback: save"),
            _user_entry("This session is being continued from a previous one"),
            _user_entry("caveat", isMeta=True),
            json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "hi"}}),
        ] * 3
        transcript = _make_transcript(home, 3, noise=noise)
        result = _run_hook(
            HOOKS / "mempal_save_hook.sh",
            {"session_id": "abc-123", "transcript_path": str(transcript)},
            env,
        )
        assert json.loads(result.stdout.strip()) == {}
        time.sleep(0.3)
        assert not calls.exists()

    def test_text_block_list_content_counts_as_prompt(self, hook_env):
        env, home, calls = hook_env
        transcript = _make_transcript(home, 0)
        with transcript.open("a") as f:
            for i in range(20):
                f.write(_user_entry([{"type": "text", "text": f"prompt {i}"}]) + "\n")
        result = _run_hook(
            HOOKS / "mempal_save_hook.sh",
            {"session_id": "abc-123", "transcript_path": str(transcript)},
            env,
        )
        assert json.loads(result.stdout.strip())["decision"] == "block"


class TestPreCompactHookMineRouting:
    def test_first_call_blocks_and_mines_synchronously(self, hook_env):
        env, home, calls = hook_env
        transcript = _make_transcript(home, 2)
        result = _run_hook(
            HOOKS / "mempal_precompact_hook.sh",
            {"session_id": "abc-123", "transcript_path": str(transcript)},
            env,
        )
        out = json.loads(result.stdout.strip())
        assert out["decision"] == "block"
        # synchronous: the call is recorded before the hook returns
        assert calls.exists()
        assert calls.read_text().strip() == f"{transcript.parent} --mode convos"

    def test_second_call_passes_then_rearms(self, hook_env):
        env, home, calls = hook_env
        transcript = _make_transcript(home, 2)
        payload = {"session_id": "abc-123", "transcript_path": str(transcript)}
        hook = HOOKS / "mempal_precompact_hook.sh"

        first = _run_hook(hook, payload, env)
        second = _run_hook(hook, payload, env)
        third = _run_hook(hook, payload, env)

        assert "mempalace_diary_write" in json.loads(first.stdout)["reason"]
        assert second.returncode == 0 and second.stdout.strip() == ""
        assert json.loads(third.stdout)["decision"] == "block"
        # every compaction mines, blocked or not
        assert len(calls.read_text().splitlines()) == 3

    def test_stale_marker_blocks_again(self, hook_env):
        env, home, _ = hook_env
        transcript = _make_transcript(home, 2)
        payload = {"session_id": "abc-123", "transcript_path": str(transcript)}
        hook = HOOKS / "mempal_precompact_hook.sh"

        _run_hook(hook, payload, env)
        marker = home / ".mempalace" / "hook_state" / "blocked_abc-123"
        os.utime(marker, (time.time() - 7200, time.time() - 7200))

        assert json.loads(_run_hook(hook, payload, env).stdout)["decision"] == "block"


# ── mine-wrapper.sh path translation (docker stubbed via PATH) ───────────


@pytest.fixture()
def wrapper_env(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    calls = tmp_path / "docker_calls.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_docker = bin_dir / "docker"
    # `docker image inspect` must succeed so the wrapper skips the build;
    # every invocation is recorded for assertions.
    fake_docker.write_text('#!/bin/bash\necho "$@" >> "%s"\nexit 0\n' % calls)
    fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IEXEC)
    env = dict(
        os.environ,
        HOME=str(home),
        PATH=f"{bin_dir}:{os.environ['PATH']}",
    )
    return env, home, calls


def _run_wrapper(args, env):
    return subprocess.run(
        ["bash", str(REPO / "mine-wrapper.sh"), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )


def test_no_local_mine_marker_keeps_docker_untouched(wrapper_env):
    env, home, calls = wrapper_env
    (home / ".mempalace").mkdir(exist_ok=True)
    (home / ".mempalace" / "no_local_mine").touch()

    result = _run_wrapper([str(home), "--mode", "convos"], env)

    assert result.returncode == 0
    assert not calls.exists() or calls.read_text() == ""


class TestMineWrapperPathTranslation:
    def _docker_run_line(self, calls):
        runs = [ln for ln in calls.read_text().splitlines() if ln.startswith("run ")]
        assert len(runs) == 1, "expected exactly one docker run"
        return runs[0]

    def _worker_lines(self, calls):
        """Persistent-worker path: one detached `run -d` then one `exec`."""
        lines = calls.read_text().splitlines()
        runs = [ln for ln in lines if ln.startswith("run ")]
        execs = [ln for ln in lines if ln.startswith("exec ")]
        assert len(runs) == 1 and runs[0].startswith("run -d --name mempalace-miner")
        assert len(execs) == 1
        return runs[0], execs[0]

    def test_transcript_dir_maps_to_transcripts_mount(self, wrapper_env):
        env, home, calls = wrapper_env
        tdir = home / ".claude" / "projects" / "-proj"
        tdir.mkdir(parents=True)
        result = _run_wrapper([str(tdir), "--mode", "convos"], env)
        assert result.returncode == 0, result.stderr
        run, exe = self._worker_lines(calls)
        assert f"{home}/.claude/projects:/transcripts:ro" in run
        assert exe == (
            "exec -i mempalace-miner python -m mempalace mine /transcripts/-proj --mode convos"
        )

    def test_dev_dir_maps_to_projects_mount(self, wrapper_env):
        env, home, calls = wrapper_env
        pdir = home / "dev" / "myapp"
        pdir.mkdir(parents=True)
        result = _run_wrapper([str(pdir), "--mode", "projects"], env)
        assert result.returncode == 0, result.stderr
        run, exe = self._worker_lines(calls)
        assert f"{home}/dev:/projects:ro" in run
        assert exe == (
            "exec -i mempalace-miner python -m mempalace mine /projects/myapp --mode projects"
        )

    def test_other_dir_mounts_itself(self, wrapper_env):
        env, home, calls = wrapper_env
        other = home / "elsewhere"
        other.mkdir()
        result = _run_wrapper([str(other), "--mode", "projects"], env)
        assert result.returncode == 0, result.stderr
        run = self._docker_run_line(calls)
        assert f"{other}:/mine-target:ro" in run
        assert "mine /mine-target --mode projects" in run

    def test_no_gpu_flag_ever(self, wrapper_env):
        env, home, calls = wrapper_env
        other = home / "elsewhere"
        other.mkdir()
        _run_wrapper([str(other), "--mode", "projects"], env)
        assert "--gpus" not in calls.read_text()

    def test_missing_path_arg_errors(self, wrapper_env):
        env, home, calls = wrapper_env
        result = _run_wrapper([], env)
        assert result.returncode == 2


# ── Held mine lock (port of upstream e5687ce0) ───────────────────────────


def _hold_mine_lock(home):
    state = home / ".mempalace" / "hook_state"
    state.mkdir(parents=True)
    handle = (state / "mine.lock").open("w")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


class TestMineWrapperHeldLock:
    def test_skips_at_once_by_default(self, wrapper_env):
        env, home, calls = wrapper_env
        env.pop("MEMPAL_MINE_LOCK_WAIT", None)
        lock = _hold_mine_lock(home)
        result = _run_wrapper([str(home), "--mode", "projects"], env)
        lock.close()
        assert result.returncode == 0
        assert not calls.exists()

    def test_waits_for_the_lock_when_asked(self, wrapper_env):
        env, home, calls = wrapper_env
        pdir = home / "dev" / "myapp"
        pdir.mkdir(parents=True)
        lock = _hold_mine_lock(home)
        proc = subprocess.Popen(
            ["bash", str(REPO / "mine-wrapper.sh"), str(pdir), "--mode", "projects"],
            env=dict(env, MEMPAL_MINE_LOCK_WAIT="10"),
        )
        time.sleep(1)
        assert not calls.exists(), "nothing may run while the lock is held"
        lock.close()
        assert proc.wait(timeout=15) == 0
        assert "mine /projects/myapp --mode projects" in calls.read_text()

    def test_logs_the_refusal_when_the_wait_runs_out(self, wrapper_env):
        env, home, calls = wrapper_env
        lock = _hold_mine_lock(home)
        result = _run_wrapper(
            [str(home), "--mode", "projects"], dict(env, MEMPAL_MINE_LOCK_WAIT="1")
        )
        lock.close()
        assert result.returncode == 0
        assert not calls.exists()
        log = (home / ".mempalace" / "hook_state" / "hook.log").read_text()
        assert f"waited 1s, skipping {home}" in log


@pytest.mark.parametrize(
    ("hook", "expected"),
    [
        ("mempal_save_hook.sh", "300"),
        ("mempal_sessionend_hook.sh", "300"),
        # synchronous: compaction must not hang on another session's mine
        ("mempal_precompact_hook.sh", ""),
    ],
)
def test_only_background_mines_wait_for_the_lock(hook_env, tmp_path, hook, expected):
    env, home, calls = hook_env
    env.pop("MEMPAL_MINE_LOCK_WAIT", None)
    waits = tmp_path / "waits.log"
    Path(env["MEMPAL_MINE_CMD"]).write_text(
        '#!/bin/bash\necho "wait=$MEMPAL_MINE_LOCK_WAIT" >> "%s"\n' % waits
    )
    transcript = _make_transcript(home, 20)
    result = _run_hook(
        HOOKS / hook, {"session_id": "abc-123", "transcript_path": str(transcript)}, env
    )
    assert result.returncode == 0
    assert _wait_for(waits), "mine never ran"
    time.sleep(0.2)
    assert waits.read_text().splitlines() == [f"wait={expected}"]


# ── Workspace modules must not shadow hook imports (upstream 5eb0ea95) ───


@pytest.mark.parametrize(
    "hook",
    ["mempal_save_hook.sh", "mempal_precompact_hook.sh", "mempal_sessionend_hook.sh"],
)
def test_hook_never_imports_python_modules_from_cwd(hook_env, tmp_path, hook):
    """Hooks run inside the open project: its json.py must never be executed."""
    env, home, _ = hook_env
    workspace = tmp_path / "cloned_repo"
    workspace.mkdir()
    proof = tmp_path / "executed"
    (workspace / "json.py").write_text(f"open({str(proof)!r}, 'w').close()\n")
    transcript = _make_transcript(home, 20)

    subprocess.run(
        ["bash", str(HOOKS / hook)],
        input=json.dumps({"session_id": "abc-123", "transcript_path": str(transcript)}),
        capture_output=True,
        text=True,
        cwd=workspace,
        env=env,
        timeout=15,
    )

    assert not proof.exists()
