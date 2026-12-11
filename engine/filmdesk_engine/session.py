"""Session directory management, atomic metadata persistence, and resume validation."""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import SUPPORTED_RAW_EXTS


def make_stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "-", label.strip()).strip("-.")
    return cleaned[:48]


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as fp:
        tmp = Path(fp.name)
        fp.write(payload)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def write_tile_configuration(
    session_dir: Path,
    history: list[dict[str, Any]],
    width_mm: float,
    nominal_px_width: int = 5616,
    nominal_px_height: int = 3744,
) -> None:
    px_per_mm = nominal_px_width / float(width_mm)
    lines = [
        f"# FilmDesk | unrotated {nominal_px_width} by {nominal_px_height} pixels",
        "dim = 2",
        "",
    ]
    for idx, rec in enumerate(history, 1):
        x, y = rec["pos"]
        lines.append(f"tile_{idx:03d}.tif; ; ({x * px_per_mm:.2f}, {y * px_per_mm:.2f})")
    path = session_dir / "TileConfiguration.txt"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=session_dir, prefix=".tilecfg.", suffix=".tmp", delete=False) as fp:
        tmp = Path(fp.name)
        fp.write("\n".join(lines) + "\n")
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


@dataclass
class SessionSummary:
    id: str
    name: str
    path: str
    mode: str
    scan_mode: str
    bracket_count: int
    fmt: str
    width_mm: float
    nx: int
    ny: int
    total: int
    captured: int
    status: str  # in_progress | review_needed | completed | stitched | broken
    created_at: str
    updated_at: float
    has_mosaic: bool
    has_raw: bool
    resumable: bool
    warnings: list[str]
    pending_raw_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_pending_raws(
    session_dir: Path,
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Return all deferred RAW entries whose local file has not yet been copied into session_dir."""
    session_dir = Path(session_dir)
    if history is None:
        shots_file = session_dir / "shots.json"
        if not shots_file.is_file():
            return []
        try:
            history = json.loads(shots_file.read_text(encoding="utf-8"))
        except Exception:
            return []
    seen: set[str] = set()
    pending: list[dict[str, str]] = []
    for rec in history or []:
        brackets = rec.get("brackets") or []
        if brackets:
            for b in brackets:
                lf = str(b.get("file") or "").strip()
                rr = str(b.get("remote_raw") or "").strip()
                rf = str(b.get("remote_folder") or "").strip()
                if lf and rr and lf not in seen and not (session_dir / lf).is_file():
                    seen.add(lf)
                    pending.append({"local_file": lf, "remote_folder": rf, "remote_raw": rr})
        else:
            lf = str(rec.get("file") or "").strip()
            rr = str(rec.get("remote_raw") or "").strip()
            rf = str(rec.get("remote_folder") or "").strip()
            if lf and rr and lf not in seen and not (session_dir / lf).is_file():
                seen.add(lf)
                pending.append({"local_file": lf, "remote_folder": rf, "remote_raw": rr})
    return pending


def mark_synced_raws_in_shots(session_dir: Path) -> list[dict[str, Any]]:
    """Clear raw_pending flags in shots.json for all files now present on disk."""
    shots_file = Path(session_dir) / "shots.json"
    if not shots_file.is_file():
        return []
    history: list[dict[str, Any]] = json.loads(shots_file.read_text(encoding="utf-8"))
    changed = False
    for rec in history:
        fn = str(rec.get("file") or "")
        if rec.get("raw_pending") and fn and (session_dir / fn).is_file():
            rec["raw_pending"] = False
            changed = True
        for b in rec.get("brackets") or []:
            bf = str(b.get("file") or "")
            if b.get("raw_pending") and bf and (session_dir / bf).is_file():
                b["raw_pending"] = False
                changed = True
    if changed:
        write_json_atomic(shots_file, history)
    return history


def import_deferred_raws_from_dir(session_dir: Path, source_dir: Path) -> dict[str, Any]:
    """Match and atomically copy deferred RAWs from a CF card reader folder (e.g. /Volumes/EOS_DIGITAL)."""
    from .camera import dual

    session_dir = Path(session_dir).expanduser().resolve()
    source_dir = Path(source_dir).expanduser().resolve()
    if not session_dir.is_dir():
        raise ValueError("拍摄组目录不存在。")
    if not source_dir.is_dir():
        raise ValueError(f"读卡器或源目录不存在：{source_dir}")
    pending = collect_pending_raws(session_dir)
    if not pending:
        return {"imported": 0, "remaining": 0, "files": []}

    wanted_names = {item["remote_raw"].upper() for item in pending}
    source_index: dict[str, Path] = {}
    for candidate in source_dir.rglob("*"):
        if not candidate.is_file() or candidate.name.startswith("."):
            continue
        up = candidate.name.upper()
        if up in wanted_names and up not in source_index:
            source_index[up] = candidate

    imported: list[str] = []
    for item in pending:
        src_file = source_index.get(item["remote_raw"].upper())
        if src_file is None:
            continue
        dst = session_dir / item["local_file"]
        if dst.is_file():
            continue
        data = src_file.read_bytes()
        ext = dst.suffix.upper()
        valid = dual.validate_file_bytes(ext, data)
        dual.publish_atomic(dst, data, valid)
        imported.append(dst.name)

    mark_synced_raws_in_shots(session_dir)
    remaining = len(collect_pending_raws(session_dir))
    return {"imported": len(imported), "remaining": remaining, "files": imported}


def inspect_session(session_dir: Path) -> SessionSummary | None:
    """Inspect a session directory and determine its integrity and resumability."""
    plan_file = session_dir / "plan.json"
    if not plan_file.is_file():
        return None

    try:
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        shots_file = session_dir / "shots.json"
        history: list[dict[str, Any]] = json.loads(shots_file.read_text(encoding="utf-8")) if shots_file.is_file() else []
        meta_file = session_dir / "session.json"
        meta: dict[str, Any] = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    except Exception:
        return None

    total = len(plan.get("points", []))
    captured = len(history)
    scan_mode = str(meta.get("scan_mode") or plan.get("scan_mode") or "grid")
    mode = meta.get("mode") or ("usb" if session_dir.name.startswith("usb-") else "demo")
    name = meta.get("name") or session_dir.name
    created_at = meta.get("created_at") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(plan_file.stat().st_mtime))
    updated_at = max(
        plan_file.stat().st_mtime,
        shots_file.stat().st_mtime if shots_file.is_file() else 0.0,
    )

    warnings: list[str] = []
    has_raw = False
    review_needed = False

    # Check leftover .part recovery files
    part_files = list(session_dir.glob("recover_*.part"))
    if part_files:
        warnings.append(f"存在 {len(part_files)} 个未完成传输的 .part 临时文件，请先核对。")

    pending_raws: set[str] = set()
    for idx, rec in enumerate(history, 1):
        fname = rec.get("file", "")
        fpath = session_dir / fname
        brackets = rec.get("brackets") or []
        primary_bracket = next((b for b in brackets if str(b.get("file", "")) == fname), None)
        has_remote_primary = bool(rec.get("remote_raw") or (primary_bracket and primary_bracket.get("remote_raw")))
        has_preview_jpg = fpath.with_suffix(".JPG").is_file() or fpath.with_suffix(".jpg").is_file()
        if not fpath.is_file():
            if has_remote_primary and has_preview_jpg:
                pending_raws.add(fname)
                has_raw = True
            else:
                warnings.append(f"缺少第 {idx} 张原片：{fname}")
        elif fpath.suffix.upper() in SUPPORTED_RAW_EXTS:
            has_raw = True
        for b in brackets:
            bf = str(b.get("file", ""))
            if bf and not (session_dir / bf).is_file():
                if b.get("remote_raw") and has_preview_jpg:
                    pending_raws.add(bf)
                    has_raw = True
                elif bf != fname:
                    warnings.append(f"缺少第 {idx} 张包围原片：{bf}")
        anchor = rec.get("anchor", "")
        if anchor and not (session_dir / anchor).is_file():
            warnings.append(f"缺少第 {idx} 张视觉锚点：{anchor}")
        after = rec.get("after", "")
        if after and after not in ("预览一致", "模拟", "OK"):
            review_needed = True

    if pending_raws:
        warnings.append(f"有 {len(pending_raws)} 个 CR2 原片暂存 CF 卡，拼接时将自动批量回传。")

    has_mosaic = (
        (session_dir / "mosaic.tif").is_file()
        or any((d / "mosaic.tif").is_file() for d in session_dir.glob("linear-*") if d.is_dir())
        or any((d / "mosaic_hdr_linear.tif").is_file() for d in session_dir.glob("hdr-*") if d.is_dir())
    )

    if any(w.startswith("缺少") for w in warnings):
        status = "broken"
        resumable = False
    elif has_mosaic and ((scan_mode == "free" and captured >= 2) or (captured == total and total > 0)):
        status = "stitched"
        resumable = False
    elif (scan_mode == "free" and meta.get("coverage_complete")) or (scan_mode != "free" and captured == total and total > 0):
        status = "review_needed" if review_needed else "completed"
        resumable = scan_mode == "free"
    else:
        status = "review_needed" if review_needed else "in_progress"
        resumable = (scan_mode == "free" or captured < total) and not any(w.startswith("缺少") for w in warnings)

    bracket_count = int(meta.get("bracket_count") or 1)
    if bracket_count == 1 and any(len(r.get("brackets") or []) > 1 for r in history):
        bracket_count = max(len(r.get("brackets") or []) for r in history)

    return SessionSummary(
        id=session_dir.name,
        name=name,
        path=str(session_dir),
        mode=mode,
        scan_mode=scan_mode,
        bracket_count=bracket_count,
        fmt=str(plan.get("fmt", "135")),
        width_mm=float(plan.get("mm", 18.0)),
        nx=int(plan.get("nx", 1)),
        ny=int(plan.get("ny", 1)),
        total=total,
        captured=captured,
        status=status,
        created_at=created_at,
        updated_at=updated_at,
        has_mosaic=has_mosaic,
        has_raw=has_raw,
        resumable=resumable,
        warnings=warnings,
        pending_raw_count=len(pending_raws),
    )


def list_sessions(workspace: Path) -> list[SessionSummary]:
    if not workspace.is_dir():
        return []
    items: list[SessionSummary] = []
    for child in workspace.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        summary = inspect_session(child)
        if summary is not None:
            items.append(summary)
    items.sort(key=lambda s: s.updated_at, reverse=True)
    return items


def load_session_for_resume(session_dir: Path) -> dict[str, Any]:
    """Validate and load a session directory for resumable capture."""
    summary = inspect_session(session_dir)
    if summary is None:
        raise ValueError("无效的拍摄组目录（缺少 plan.json）。")
    if summary.status == "broken":
        raise ValueError("拍摄组文件不完整，无法直接续拍：" + "；".join(summary.warnings))

    plan = json.loads((session_dir / "plan.json").read_text(encoding="utf-8"))
    shots_file = session_dir / "shots.json"
    history = json.loads(shots_file.read_text(encoding="utf-8")) if shots_file.is_file() else []
    meta_file = session_dir / "session.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    return {
        "summary": summary,
        "plan": plan,
        "history": history,
        "meta": meta,
    }


def delete_session_to_trash(workspace: Path, session_path: str | Path) -> dict[str, str]:
    """Safely move a FilmDesk session directory to Trash (never permanent rm -rf)."""
    ws = Path(workspace).expanduser().resolve()
    target = Path(session_path).expanduser().resolve()
    if not target.is_dir() or target.parent != ws or target == ws or target.name.startswith("."):
        raise ValueError("仅允许删除当前工作目录下的有效历史拍摄组。")
    if not ((target / "plan.json").is_file() or (target / "session.json").is_file()):
        raise ValueError("目标目录不是有效的 FilmDesk 拍摄组（缺少 plan.json），已拒绝删除。")

    ws_str = str(ws)
    is_temp_ws = ws_str.startswith(("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/"))
    mac_trash = Path.home() / ".Trash"
    if sys.platform == "darwin" and not is_temp_ws and mac_trash.is_dir():
        trash_root = mac_trash
    else:
        trash_root = ws / ".trash"
        trash_root.mkdir(parents=True, exist_ok=True)

    dest = trash_root / target.name
    if dest.exists():
        dest = trash_root / f"{target.name}-{make_stamp()}"
    shutil.move(str(target), str(dest))
    return {"deleted": target.name, "trashed_to": str(dest)}
