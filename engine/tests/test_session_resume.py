"""Tests for session listing, resumable capture after restart, and broken session detection."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.session import inspect_session, list_sessions


def test_session_resume_across_engine_restart(tmp_path: Path):
    # Session 1: shoot first 4 of 9 tiles, then simulate app restart
    eng1 = FilmDeskEngine(workspace=tmp_path)
    eng1.handle_command({"cmd": "start", "fmt": "135", "width": 18.0, "hold": 0.8, "name": "Roll01_F04"})
    eng1.heartbeat = time.monotonic()

    eng1.handle_command({"cmd": "snap"})
    eng1.step()
    for _ in range(3):
        eng1.handle_command({"cmd": "nudge", "goto": True})
        eng1.handle_command({"cmd": "snap", "force": True})
        eng1.step()

    assert len(eng1.history) == 4
    session_dir = eng1.out
    assert session_dir is not None

    sessions = list_sessions(tmp_path)
    assert len(sessions) == 1
    assert sessions[0].status == "in_progress"
    assert sessions[0].captured == 4
    assert sessions[0].total == 9
    assert sessions[0].resumable is True

    # Fresh engine instance resumes the interrupted session
    eng2 = FilmDeskEngine(workspace=tmp_path)
    eng2.heartbeat = time.monotonic()
    eng2.handle_command({"cmd": "resume", "path": str(session_dir)})
    assert len(eng2.history) == 4
    assert eng2.out == session_dir
    assert eng2.ref is not None
    assert eng2.auto is False

    # Finish tiles 5..9 via automatic visual tracking after resume
    eng2.handle_command({"cmd": "arm"})
    for expected in range(5, 10):
        eng2.handle_command({"cmd": "nudge", "goto": True})
        for _ in range(25):
            eng2.heartbeat = time.monotonic()
            eng2.step()
            if len(eng2.history) == expected:
                break
            time.sleep(0.09)
        assert len(eng2.history) == expected, eng2.packet.get("reason")

    summary = inspect_session(session_dir)
    assert summary is not None
    assert summary.status == "completed"
    assert summary.captured == 9
    assert summary.resumable is False


def test_broken_session_refuses_resume(tmp_path: Path):
    eng = FilmDeskEngine(workspace=tmp_path)
    eng.heartbeat = time.monotonic()
    eng.handle_command({"cmd": "snap"})
    eng.step()
    assert eng.out is not None

    # Corrupt session by removing tile_001.jpg
    (eng.out / "tile_001.jpg").unlink()
    summary = inspect_session(eng.out)
    assert summary is not None
    assert summary.status == "broken"
    assert summary.resumable is False

    eng2 = FilmDeskEngine(workspace=tmp_path)
    with pytest.raises(ValueError, match="文件不完整"):
        eng2.handle_command({"cmd": "resume", "path": str(eng.out)})


def test_safe_trash_delete_session_and_guards(tmp_path: Path):
    from fastapi.testclient import TestClient
    from filmdesk_engine.server import create_app

    eng = FilmDeskEngine(workspace=tmp_path)
    eng.heartbeat = time.monotonic()
    eng.handle_command({"cmd": "snap"})
    eng.step()
    active_dir = eng.out
    assert active_dir is not None and active_dir.is_dir()

    # Non-session folder inside workspace must be rejected
    random_dir = tmp_path / "notes"
    random_dir.mkdir()
    with pytest.raises(ValueError, match="不是有效的"):
        eng.delete_workspace_session(random_dir)

    # Directory outside workspace must be rejected
    outside = tmp_path.parent / f"outside-{active_dir.name}"
    outside.mkdir(exist_ok=True)
    try:
        with pytest.raises(ValueError, match="仅允许删除当前工作目录"):
            eng.delete_workspace_session(outside)
    finally:
        outside.rmdir()

    # HTTP delete moves active session into .trash (not destroyed!) and resets active engine session
    with TestClient(create_app(eng, "tok123")) as client:
        assert client.post("/api/sessions/delete", json={"path": str(active_dir)}).status_code == 403
        res = client.post(
            "/api/sessions/delete",
            headers={"X-Desk": "tok123"},
            json={"path": str(active_dir)},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["sessions"] == []
        assert not active_dir.exists()
        assert Path(body["trashed_to"]).is_dir()
        assert (Path(body["trashed_to"]) / "plan.json").is_file()
        assert eng.out is None
        assert eng.history == []


def test_delete_priority_never_blocked_by_liveview_or_idle_loop(tmp_path: Path):
    eng = FilmDeskEngine(workspace=tmp_path)
    eng.heartbeat = time.monotonic()

    # Create historical session A
    eng.handle_command({"cmd": "start", "fmt": "135", "width": 18.0, "name": "OldSessionA"})
    eng.handle_command({"cmd": "snap"})
    eng.step()
    old_a = eng.out
    assert old_a is not None

    # Create active session B
    eng.handle_command({"cmd": "start", "fmt": "135", "width": 18.0, "name": "ActiveSessionB"})
    eng.handle_command({"cmd": "snap"})
    eng.step()
    active_b = eng.out
    assert active_b is not None and active_b != old_a

    # 1. Even while operation_lock is held (e.g. LiveView frame / camera busy),
    #    deleting an INACTIVE historical session A must succeed immediately!
    with eng.operation_lock:
        res = eng.delete_workspace_session(old_a)
        assert res["deleted"] == old_a.name
        assert not old_a.exists()

    # 2. If session B is actively being stitched/exported, deleting B itself is blocked
    eng.joining = True
    eng.joining_folder = active_b
    try:
        with pytest.raises(RuntimeError, match="正在执行拼接或导出"):
            eng.delete_workspace_session(active_b)
    finally:
        eng.joining = False
        eng.joining_folder = None

    # 3. Once not stitching, deleting active session B succeeds cleanly and resets state
    res_b = eng.delete_workspace_session(active_b)
    assert res_b["deleted"] == active_b.name
    assert not active_b.exists()
    assert eng.out is None
