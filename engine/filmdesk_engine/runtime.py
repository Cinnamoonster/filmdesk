"""Single-owner camera capture runtime with safety guardrails and resumable sessions."""
from __future__ import annotations

import base64
import json
import math
import queue
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from .camera.base import CameraBackend
from .camera.demo import DemoCamera
from .camera.gphoto import GPhotoCamera, list_usb_cameras
from .camera.shutter import parse_shutter_seconds
from .color import (
    FILM_STOCK_PRESETS,
    SCANNER_PROFILES,
    detect_darktable,
    estimate_dmin_from_file,
    export_xdr_pq_png,
    generate_quick_negative_preview,
    render_fast_adjusted_preview,
    grade_with_darktable_preset,
    open_in_darktable,
)
from .color.calibration import (
    evaluate_calibration_patches,
    file_sha256,
    fit_calibration_profile,
    format_calibration_report_md,
    load_calibration_profile,
    profile_sha256,
    resolve_calibration_dmin,
    sample_colorchecker_patches,
    sample_film_base_roi,
    save_calibration_profile,
)
from .color.colorimetry import list_builtin_colorchecker_references, load_colorchecker_reference
from .color.density_engine import clamp_adjustments, extract_roll_recipe
from .color.spectral_prior import (
    blend_unmix_matrix,
    compute_optical_diagnostics,
    compute_spectral_unmix_prior,
    list_camera_ssfs,
    list_illuminants,
    match_camera_ssf,
)
from .color.xdr import _validate_luminance
from .config import TOLERANCE_PRESETS, VisionThresholds, default_workspace_dir, lookup_profile
from .session import (
    collect_pending_raws,
    delete_session_to_trash,
    import_deferred_raws_from_dir,
    inspect_session,
    list_sessions,
    load_session_for_resume,
    make_stamp,
    mark_synced_raws_in_shots,
    sanitize_label,
    write_json_atomic,
    write_tile_configuration,
)
from .stitch import process_linear_stitch, stitch_tiff_folder, process_hdr_stitch
from .stitch.linear import build_flat_field, load_flat_field
from .vision import (
    CoverageMap,
    StillnessDetector,
    analyze_jpeg,
    analyze_live_exposure,
    build_plan,
    detect_perforations,
    extract_features,
    focus_scores,
    match_features,
    raw_channel_stats,
    recommend_shutter_from_raw,
    to_tracking_gray,
)


def encode_thumb_b64(bgr: np.ndarray, max_w: int = 240) -> str:
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv.resize(bgr, (max_w, max(1, round(max_w * h / w))), interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, 74])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def encode_preview_jpg(bgr: np.ndarray, quality: int = 84) -> bytes:
    ok, buf = cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("预览 JPEG 编码失败")
    return buf.tobytes()


def decode_preview_bgr(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv.imdecode(arr, cv.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("USB 预览并非可解码的 JPEG")
    return bgr


class FilmDeskEngine:
    """Core state machine running in one dedicated worker thread."""

    def __init__(
        self,
        workspace: Path | None = None,
        initial_mode: str = "demo",
        auto_usb: bool = False,
        default_scan_mode: str = "grid",
        bracket_count: int = 1,
        bracket_step_ev: float = 2.0,
    ):
        self.workspace: Path = (workspace or default_workspace_dir()).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

        self._flat_field_hash_cache: tuple[str, int, int, int, int, str, bool] | None = None
        self._calib_file_cache: tuple[str, int, int, int, int, str, dict[str, Any] | None, str] | None = None
        self._detect_flat_field()
        self.tolerance_preset = "comfort"
        self.thresholds = VisionThresholds()
        self.scan_mode: str = default_scan_mode if default_scan_mode in ("free", "grid") else "grid"
        self.demo = DemoCamera()
        self.cam: CameraBackend | None = None
        self.mode: str = initial_mode if initial_mode in ("idle", "demo") else "idle"

        self.done = False
        self.joining = False
        self.joining_folder: Path | None = None
        self.stitch_progress = ""
        self.last_mosaic_path: str = ""
        self.last_hdr_mosaic: str = ""
        self.active_mosaic_path: str = ""
        self.last_xdr_png: str = ""
        self.last_xdr_avif: str = ""
        self.bracket_count, self.bracket_step_ev = self._validate_brackets(bracket_count, bracket_step_ev)
        self.last_preview_path: str = ""
        self.last_graded_path: str = ""
        self.last_dmin_rgb: list[float] | None = None
        self.darktable_preset: str = "auto_color"
        self.scanner_profile: str = "noritsu_hs1800"
        self.flip_horizontal: bool = False
        self.exposure_ev = self.warmth = self.tint = 0.0
        self.auto_crop = False
        self.locked_dmin_rgb: list[float] | None = None
        self.locked_dmin_source: str = ""
        self.neutralize_highlights: bool = True
        self.roll_lock_mode: str = "off"
        self.locked_roll_recipe: dict[str, Any] | None = None
        self.roll_lock_exposure: dict[str, Any] | None = None
        self.roll_capture_guard: bool = True
        self.spectral_prior_enabled: bool = False
        self.spectral_prior_camera_id: str = ""
        self.spectral_prior_backlight: str = "LED-B5"
        self.spectral_prior_strength: float = 0.35
        self.calibration_profile_path: str = ""
        self.calibration_profile_sha256: str = ""
        self.calibration_profile_summary: dict[str, Any] | None = None
        self.calibration_profile_warning: str = ""
        self.preview_stale: bool = False
        self.locked_dmin_capture_meta: dict[str, Any] | None = None
        self.auto_grade_darktable: bool = True
        self.auto_open_darktable: bool = False
        self.defer_raw: bool = True
        self.q: queue.Queue[dict[str, Any]] = queue.Queue(16)

        self.disabled = threading.Event()
        self.disabled.set()
        self.heartbeat = time.monotonic()

        self.lock = threading.Lock()
        # The camera loop owns capture/session mutations; HTTP export claims its
        # processing state under the same lock before doing work off-thread.
        self.operation_lock = threading.Lock()
        self.latest_frame_jpg: bytes = b""
        self.latest_frame_seq: int = 0
        self.packet: dict[str, Any] = {}

        self.meta: dict[str, Any] = self.demo.info() if self.mode == "demo" else {}
        self.session_name: str = ""
        self.out: Path | None = None
        self.plan: dict[str, Any] = {}
        self.pitch: float = 4.75
        self.hold: float = 1.2
        self.history: list[dict[str, Any]] = []
        self.calib: dict[str, Any] | None = None
        self.stats: dict[str, Any] = {}
        self.jpeg: dict[str, Any] | None = None
        self.lastfile: str = ""
        self.note: str = (
            "演示模式已就绪。第一张请手动确认。"
            if self.mode == "demo"
            else "等待连接 USB 相机。请确认 5D2 已开机、M 档并直连 USB。"
        )

        self.ref = None
        self.refpos: tuple[float, float] = (0.0, 0.0)
        self.rot: float = 0.0
        self.scale: float = 1.0
        self.tile_anchors: list[tuple[Any, tuple[float, float], float, float]] = []
        self.tile_thumbs: list[str] = []
        self.coverage_map: CoverageMap | None = None
        self.last_coverage: dict[str, Any] | None = None
        self.auto: bool = False
        self.blind: bool = False
        self.pending: str | bool = False

        self.still = StillnessDetector(self.thresholds)
        self.streak: int = 0
        self.around: float = 0.0
        self.prev_gray: np.ndarray | None = None
        self.viewshape: tuple[int, ...] | None = None
        self.last_change: float = 0.0
        self.last_time: float | None = None
        self._last_usb_keepalive: float = 0.0
        self.fps: float = 0.0

        self.reset_session("135", 18.0, 4.75, 1.2, scan_mode=self.scan_mode)
        self._load_roll_state()
        if auto_usb:
            self._try_auto_connect_usb()
        self.publish(reason="未连接相机" if self.mode == "idle" else "正在初始化…")

    def _try_auto_connect_usb(self) -> None:
        """Attempt non-fatal USB camera auto-connect on desktop startup."""
        devices = list_usb_cameras()
        if not devices:
            self.mode = "idle"
            self.meta = {}
            self.note = "未检测到 USB 相机。请开启相机电源并直连 USB 后点击「连接 USB 相机」。"
            return
        try:
            self.handle_command({"cmd": "usb", "port": devices[0].port})
        except Exception as exc:
            self.mode = "idle"
            self.meta = {}
            self.note = f"检测到 {devices[0].model}，自动连接失败：{exc}"

    @property
    def sensor_width_mm(self) -> float:
        return float(self.meta.get("sensor_width_mm") or 36.0)

    def _nominal_raw_dims(self) -> tuple[int, int]:
        prof = lookup_profile(self.meta.get("model"))
        w = prof.nominal_raw_width or 5616
        h = prof.nominal_raw_height or 3744
        return w, h

    @staticmethod
    def _validate_brackets(count: int, step: float) -> tuple[int, float]:
        if isinstance(count, bool) or count not in (1, 3, 5):
            raise ValueError("包围张数仅支持 1、3、5。")
        step = float(step)
        if not math.isfinite(step) or not 0.5 <= step <= 3.5:
            raise ValueError("包围步长需在 0.5 到 3.5 EV 之间。")
        return int(count), step

    def reset_session(
        self,
        fmt: str,
        width: float,
        pitch: float,
        hold: float,
        name: str = "",
        custom_film_w: float | None = None,
        custom_film_h: float | None = None,
        scan_mode: str | None = None,
    ) -> None:
        if scan_mode in ("free", "grid"):
            self.scan_mode = scan_mode
        self.plan = build_plan(
            fmt,
            width,
            custom_film_w=custom_film_w,
            custom_film_h=custom_film_h,
        )
        self.plan["scan_mode"] = self.scan_mode
        self.coverage_map = CoverageMap(
            film_w=self.plan["film_w"],
            film_h=self.plan["film_h"],
            pad_x=self.plan["pad"],
            pad_y=self.plan["ym"],
            fov_w=self.plan["mm"],
            fov_h=self.plan["height_mm"],
        )
        self.pitch = pitch if pitch in (4.74, 4.75) else 4.75
        self.hold = max(0.8, min(5.0, float(hold)))
        self.session_name = name.strip()
        self.history = []
        self.tile_anchors = []
        self.tile_thumbs = []
        self.last_coverage = self.coverage_map.analyze([])
        self.ref = None
        self.refpos = (0.0, 0.0)
        self.rot = 0.0
        self.scale = 1.0
        self.auto = False
        self.still.clear()
        self.last_time = None
        self.streak = 0
        self.around = 0.0
        self.blind = False
        self.out = None
        self.lastfile = ""
        self.last_mosaic_path = ""
        self.last_hdr_mosaic = ""
        self.active_mosaic_path = ""
        self.last_xdr_png = ""
        self.last_xdr_avif = ""
        self.last_preview_path = ""
        self.last_dmin_rgb = None
        self.stats = {}
        self.calib_shots: list[dict[str, Any]] = []
        self.calib = None
        self.jpeg = None
        self.pending = False
        self.prev_gray = None
        self.viewshape = None
        self.last_change = 0.0
        self.fps = 0.0
        self.disabled.set()
        if self.mode == "demo":
            self.demo.x = 0.0
            self.demo.y = 0.0
            self.demo.holes = False

    def ensure_session_dir(self) -> Path:
        if self.out is None or not self.out.is_dir():
            if self.out is None:
                slug = sanitize_label(self.session_name)
                folder_name = f"{self.mode}-{make_stamp()}" + (f"-{slug}" if slug else "")
                self.out = self.workspace / folder_name
            self.out.mkdir(parents=True, exist_ok=True)
            if self.mode == "usb":
                write_json_atomic(self.out / "camera.json", self.meta)
            write_json_atomic(self.out / "plan.json", self.plan)
            write_json_atomic(
                self.out / "session.json",
                {
                    "name": self.session_name or self.out.name,
                    "mode": self.mode,
                    "scan_mode": self.scan_mode,
                    "pitch": self.pitch,
                    "hold": self.hold,
                    "bracket_count": self.bracket_count,
                    "bracket_step_ev": self.bracket_step_ev,
                    "coverage_complete": bool(self.last_coverage and self.last_coverage.get("complete")),
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "camera_model": self.meta.get("model", ""),
                },
            )
        return self.out

    def target(self) -> list[float] | None:
        if self.scan_mode == "free":
            # In free mode we allow capturing up to 120 tiles (or until user finishes)
            if len(self.history) >= 120:
                return None
            if not self.history:
                return [0.0, 0.0]
            if self.last_coverage and self.last_coverage.get("next_aim"):
                return list(self.last_coverage["next_aim"])
            return [0.0, 0.0]
        i = len(self.history)
        pts = self.plan.get("points", [])
        return pts[i] if i < len(pts) else None

    def disarm(self, note: str | None = None) -> None:
        self.disabled.set()
        self.auto = False
        self.streak = 0
        self.still.clear()
        if note:
            self.note = note

    def close_camera(self) -> None:
        if self.cam is not None:
            try:
                self.cam.close()
            finally:
                self.cam = None

    def save_logs(self) -> None:
        if self.out is None:
            return
        write_json_atomic(self.out / "shots.json", self.history)
        nw, nh = self._nominal_raw_dims()
        write_tile_configuration(self.out, self.history, self.plan["mm"], nw, nh)
        meta_path = self.out / "session.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            meta["scan_mode"] = self.scan_mode
            meta["bracket_count"] = self.bracket_count
            meta["bracket_step_ev"] = self.bracket_step_ev
            meta["coverage_complete"] = bool(self.last_coverage and self.last_coverage.get("complete"))
            write_json_atomic(meta_path, meta)

    def publish(self, frame_jpg: bytes | None = None, **extra: Any) -> None:
        state_name = self._derive_state_name(extra.get("busy", False), extra.get("near", False))
        pkt = {
            "mode": self.mode,
            "scan_mode": self.scan_mode,
            "state": state_name,
            "plan": self.plan,
            "coverage": self.last_coverage,
            "pitch": self.pitch,
            "hold": self.hold,
            "bracket_count": self.bracket_count,
            "bracket_step_ev": self.bracket_step_ev,
            "index": len(self.history),
            "history": [
                {
                    "file": h["file"],
                    "pos": h["pos"],
                    "target": h.get("target"),
                    "method": h.get("method"),
                    "after": h.get("after"),
                    "rotation": round(float(h.get("rotation", 0.0)), 3),
                    "scale": round(float(h.get("scale", 1.0)), 4),
                    "jpeg": h.get("jpeg"),
                    "brackets": h.get("brackets", []),
                    "thumb": self.tile_thumbs[i] if i < len(self.tile_thumbs) else "",
                }
                for i, h in enumerate(self.history)
            ],
            "auto": self.auto,
            "blind": self.blind,
            "note": self.note,
            "last": self.lastfile,
            "session_id": self.out.name if self.out else None,
            "session_name": self.session_name,
            "where": str(self.out or self.workspace),
            "workspace": str(self.workspace),
            "flat_field_active": self._flat_field_is_valid(),
            "flat_field_path": self.flat_field_path,
            "fps": round(self.fps, 1),
            "model": self.meta,
            "cal": self.calib,
            "stats": self.stats,
            "jpeg": self.jpeg,
            "joining": self.joining,
            "stitch_progress": self.stitch_progress,
            "last_mosaic": self.last_mosaic_path,
            "last_hdr_mosaic": self.last_hdr_mosaic,
            "active_mosaic": self._resolve_active_mosaic(),
            "last_xdr_png": self.last_xdr_png,
            "last_xdr_avif": self.last_xdr_avif,
            "last_preview": self.last_preview_path,
            "preview_stale": self.preview_stale,
            "last_graded": self.last_graded_path,
            "last_dmin_rgb": self.last_dmin_rgb,
            "darktable_preset": self.darktable_preset,
            "scanner_profile": self.scanner_profile,
            "flip_horizontal": self.flip_horizontal,
            **self._grade_adjustments(),
            "locked_dmin_rgb": self.locked_dmin_rgb,
            "locked_dmin_source": self.locked_dmin_source,
            "locked_dmin_capture_meta": self.locked_dmin_capture_meta,
            "roll_lock_mode": self.roll_lock_mode,
            "locked_roll_recipe": self.locked_roll_recipe,
            "roll_lock_exposure": self.roll_lock_exposure,
            "roll_capture_guard": self.roll_capture_guard,
            "roll_lock_warning": self._compute_roll_lock_warning(),
            "neutralize_highlights": self.neutralize_highlights,
            "spectral_prior_enabled": self.spectral_prior_enabled,
            "spectral_prior_camera_id": self._effective_spectral_camera_id(),
            "spectral_prior_backlight": self.spectral_prior_backlight,
            "spectral_prior_strength": self.spectral_prior_strength,
            "optical_diagnostics": self._current_optical_diagnostics(),
            "calibration_profile_path": self.calibration_profile_path,
            "calibration_profile_sha256": self.calibration_profile_sha256,
            "calibration_profile_summary": self.calibration_profile_summary,
            "calibration_profile_warning": self._current_calibration_warning(),
            "calibration_dmin_status": self._current_calibration_dmin_status(),
            "auto_grade_darktable": self.auto_grade_darktable,
            "auto_open_darktable": self.auto_open_darktable,
            "defer_raw": self.defer_raw,
            "pending_raw_count": len(collect_pending_raws(self.out, self.history)) if self.out is not None else 0,
            "tolerance_preset": self.tolerance_preset,
            "thresholds": self.thresholds.to_dict(),
            **extra,
        }
        with self.lock:
            if frame_jpg is not None:
                self.latest_frame_jpg = frame_jpg
                self.latest_frame_seq += 1
            pkt["frame_seq"] = self.latest_frame_seq
            self.packet = pkt

    def _derive_state_name(self, busy: bool, near: bool) -> str:
        if self.mode == "idle":
            return "IDLE"
        if self.joining:
            return "STITCHING"
        if busy:
            return "CAPTURING"
        if not self.target():
            return "COMPLETED"
        if self.blind:
            return "PAUSED_REVIEW"
        if not self.history:
            return "READY_FIRST"
        if near:
            return "HOLDING"
        return "TRACKING"

    def get_packet(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.packet)

    snapshot = get_packet

    def get_frame_jpg(self) -> tuple[int, bytes]:
        with self.lock:
            return self.latest_frame_seq, self.latest_frame_jpg

    def resume_session(self, folder: Path) -> None:
        if self.joining:
            raise ValueError("拼接进行中，请稍等。")
        self.disarm()
        loaded = load_session_for_resume(folder)
        bracket_settings = self._validate_brackets(
            loaded['meta'].get('bracket_count', 1), loaded['meta'].get('bracket_step_ev', 2.0))
        summary = loaded["summary"]
        is_view_only = summary.status in ("completed", "stitched")
        if summary.mode == "usb" and self.mode != "usb" and not is_view_only:
            raise ValueError("该拍摄组为 USB 实拍组，请先连接相机后再续拍（已完成的组可离线查看和调色）。")

        self.out = folder.resolve()
        self.plan = loaded["plan"]
        self.history = loaded["history"]
        meta = loaded["meta"]
        self.bracket_count, self.bracket_step_ev = bracket_settings
        self.scan_mode = str(meta.get("scan_mode") or self.plan.get("scan_mode") or "grid")
        self.plan["scan_mode"] = self.scan_mode
        self.coverage_map = CoverageMap(
            film_w=float(self.plan.get("film_w", 36.0)),
            film_h=float(self.plan.get("film_h", 24.0)),
            pad_x=float(self.plan.get("pad", 1.0)),
            pad_y=float(self.plan.get("ym", 1.0)),
            fov_w=float(self.plan.get("mm", 18.0)),
            fov_h=float(self.plan.get("height_mm", float(self.plan.get("mm", 18.0)) / 1.5)),
        )
        self.session_name = meta.get("name", folder.name)
        self.pitch = float(meta.get("pitch", 4.75))
        self.hold = float(meta.get("hold", 1.2))
        self.calib = None
        self.stats = {}
        self.pending = False
        self.prev_gray = None
        self.viewshape = None
        self.blind = False
        self.lastfile = self.history[-1]["file"] if self.history else ""
        self.jpeg = self.history[-1].get("jpeg") if self.history else None

        self._rebuild_anchors_and_coverage()
        if self.history:
            if self.mode == "demo":
                self.demo.x, self.demo.y = self.refpos
                self.demo.holes = False
            pct = self.last_coverage["coverage_pct"] if self.last_coverage else 0.0
            self.note = (
                f"已恢复自由拼图组（已拍 {len(self.history)} 张，覆盖 {pct:.1f}%）。请移回已拍重叠区继续。"
                if self.scan_mode == "free"
                else f"已恢复拍摄组（已完成 {len(self.history)}/{len(self.plan['points'])} 张）。请移回上一格重叠区继续。"
            )
        else:
            self.note = "已恢复空白拍摄组。对准左上角后手动拍第一张。"

    def _rebuild_anchors_and_coverage(self) -> None:
        self.tile_anchors = []
        self.tile_thumbs = []
        self.ref = None
        self.refpos = (0.0, 0.0)
        self.rot = 0.0
        self.scale = 1.0
        self.last_hdr_mosaic = ""
        self.last_xdr_png = ""
        self.last_xdr_avif = ""
        if self.out is not None:
            hdrs = sorted(self.out.glob('hdr-*/mosaic_hdr_linear.tif'),
                          key=lambda p: p.stat().st_mtime, reverse=True)
            if hdrs:
                self.last_hdr_mosaic = str(hdrs[0])
                for suffix, field in (('png', 'last_xdr_png'), ('avif', 'last_xdr_avif')):
                    path = hdrs[0].with_name(f'mosaic_xdr_pq.{suffix}')
                    if path.is_file():
                        setattr(self, field, str(path))
            mosaics = sorted(
                [p for p in [self.out / "mosaic.tif", *self.out.glob("linear-*/mosaic.tif")] if p.is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            self.last_mosaic_path = str(mosaics[0]) if mosaics else ""
            all_masters = sorted(
                [*hdrs, *mosaics],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if all_masters:
                master = all_masters[0]
                self.active_mosaic_path = str(master)
                graded_tifs = sorted(
                    master.parent.glob("graded_*.tif"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                self.last_graded_path = str(graded_tifs[0]) if graded_tifs else ""
                graded_prevs = sorted(
                    (p for p in master.parent.glob("graded_*_preview.jpg") if p.name != "graded_live_preview.jpg"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                prev_jpg = graded_prevs[0] if graded_prevs else master.with_name("preview_positive.jpg")
                self.last_preview_path = str(prev_jpg) if prev_jpg.is_file() else ""
            else:
                self.active_mosaic_path = ""
                self.last_graded_path = ""
                self.last_preview_path = ""
            for rec in self.history:
                anchor_path = self.out / rec["anchor"]
                gray = np.load(anchor_path, allow_pickle=False)
                feat = extract_features(gray)
                pos = (float(rec["pos"][0]), float(rec["pos"][1]))
                rot = float(rec.get("rotation", 0.0))
                scale = float(rec.get("scale", 1.0))
                self.tile_anchors.append((feat, pos, rot, scale))
                # Prefer sidecar JPG thumb if present, fallback to grayscale anchor
                jpg_side = (self.out / rec["file"]).with_suffix(".JPG")
                thumb_bgr = cv.imread(str(jpg_side)) if jpg_side.is_file() else cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
                self.tile_thumbs.append(encode_thumb_b64(thumb_bgr) if thumb_bgr is not None else "")
        if self.tile_anchors:
            self.ref, self.refpos, self.rot, self.scale = self.tile_anchors[-1]
        if self.coverage_map is not None:
            positions = [(float(h["pos"][0]), float(h["pos"][1])) for h in self.history]
            self.last_coverage = self.coverage_map.analyze(positions)

    def _match_any_anchor(self, cur_feat) -> dict[str, Any] | None:
        """Match current frame against active reference first, then fall back across all captured tiles."""
        th = self.thresholds
        if self.ref is not None:
            m = match_features(self.ref, cur_feat, thresholds=th)
            if m is not None:
                return m
        # Relocalize against any previously captured tile (newest first)
        for feat, pos, rot, scale in reversed(self.tile_anchors):
            if feat is self.ref:
                continue
            m = match_features(feat, cur_feat, thresholds=th)
            if m is not None:
                self.ref = feat
                self.refpos = pos
                self.rot = rot
                self.scale = scale
                return m
        return None

    def _sync_pending_raws_blocking(self, folder: Path, notify) -> int:
        """If folder has deferred CR2 files still on the CF card, pull them cleanly over USB."""
        pending = collect_pending_raws(folder)
        if not pending:
            return 0
        if self.mode != "usb" or self.cam is None or not hasattr(self.cam, "download_deferred_raws"):
            raise RuntimeError(
                f"本组尚有 {len(pending)} 个 CR2 原片暂存于相机 CF 卡：请先连接 USB 相机自动回传，或点击「从读卡器目录导入 CR2」。"
            )
        with self.operation_lock:
            downloaded = self.cam.download_deferred_raws(pending, folder, on_progress=notify)
        updated_hist = mark_synced_raws_in_shots(folder)
        if self.out is not None and self.out.resolve() == folder.resolve() and updated_hist:
            self.history = updated_hist
        remaining = collect_pending_raws(folder)
        if remaining:
            raise RuntimeError(f"仍有 {len(remaining)} 个 CR2 原片未回传成功（如 {remaining[0]['local_file']}）。")
        return len(downloaded)

    def start_sync_deferred_raws(self, folder_path: str | Path | None = None) -> dict[str, Any]:
        """Start background USB batch download of deferred CR2 files for the target session."""
        folder = Path(folder_path).expanduser().resolve() if folder_path else self.out
        if folder is None or not folder.is_dir():
            raise ValueError("请先选择有效的拍摄组目录。")
        pending = collect_pending_raws(folder)
        if not pending:
            self.note = "本组全部 CR2 原片均已就绪，无需回传。"
            self.publish()
            return {"started": False, "pending": 0}
        if self.mode != "usb" or self.cam is None or not hasattr(self.cam, "download_deferred_raws"):
            raise RuntimeError("请先连接 USB 相机，或使用「从读卡器目录导入 CR2」。")

        def worker() -> None:
            try:
                def on_progress(msg: str) -> None:
                    self.stitch_progress = msg
                    self.note = msg
                    self.publish()

                cnt = self._sync_pending_raws_blocking(folder, on_progress)
                self.stitch_progress = f"已从 CF 卡回传全部 {cnt} 个 CR2 原片，可随时执行拼接！"
                self.note = self.stitch_progress
            except Exception as exc:
                self.stitch_progress = f"CR2 回传中断：{exc}"
                self.note = self.stitch_progress
            finally:
                self.joining = False
                self.joining_folder = None
                self.publish()

        with self.lock:
            if self.joining or self.packet.get("busy"):
                raise RuntimeError("当前正在拍摄、回传或拼接，请稍等。")
            self.joining = True
            self.joining_folder = folder
        self.disarm()
        self.pending = False
        self.stitch_progress = f"准备从 CF 卡批量回传 {len(pending)} 个 CR2 原片…"
        self.note = self.stitch_progress
        self.publish()
        threading.Thread(target=worker, daemon=False).start()
        return {"started": True, "pending": len(pending)}

    def import_deferred_raws(self, source_dir: str | Path, folder_path: str | Path | None = None) -> dict[str, Any]:
        """Import deferred CR2 files from a mounted CF card reader folder (e.g. /Volumes/EOS_DIGITAL)."""
        folder = Path(folder_path).expanduser().resolve() if folder_path else self.out
        if folder is None or not folder.is_dir():
            raise ValueError("请先选择有效的拍摄组目录。")
        res = import_deferred_raws_from_dir(folder, Path(source_dir))
        if self.out is not None and self.out.resolve() == folder.resolve():
            shots_file = folder / "shots.json"
            if shots_file.is_file():
                self.history = json.loads(shots_file.read_text(encoding="utf-8"))
        if res["remaining"] == 0 and res["imported"] > 0:
            self.note = f"✓ 已从读卡器秒拷导入全部 {res['imported']} 个 CR2 原片，可直接开始拼接！"
        elif res["imported"] > 0:
            self.note = f"已从该目录导入 {res['imported']} 个 CR2，尚差 {res['remaining']} 个未找到。"
        else:
            self.note = f"未在该目录下匹配到待回传的 CR2（尚待导入 {res['remaining']} 个）。"
        self.publish()
        return res

    def _run_stitch_async(self, kind: str, folder: Path, peak_nits: float = 1000.0) -> None:
        def worker() -> None:
            try:
                def on_progress(msg: str) -> None:
                    self.stitch_progress = msg
                    self.note = msg
                    self.publish()

                if kind in ("hdr_stitch", "linear"):
                    self._sync_pending_raws_blocking(folder, on_progress)

                if kind == "hdr_stitch":
                    prior_mat_hdr, prior_meta_hdr = self._active_spectral_prior_matrix()
                    export_pq = not bool(self.calibration_profile_path)
                    result = process_hdr_stitch(
                        folder,
                        notify=on_progress,
                        peak_nits=peak_nits,
                        preset_id=self.darktable_preset,
                        scanner_profile=self.scanner_profile,
                        flip_horizontal=self.flip_horizontal,
                        locked_dmin=self.locked_dmin_rgb,
                        flat_field_path=self.flat_field_path if self._flat_field_is_valid() else None,
                        neutralize_highlights=self.neutralize_highlights,
                        locked_recipe=self._active_locked_recipe(),
                        export_pq=export_pq,
                        spectral_prior_matrix=prior_mat_hdr if export_pq else None,
                        spectral_prior_meta=prior_meta_hdr if export_pq else None,
                        capture_binding=self._current_capture_binding(folder),
                        **self._grade_adjustments(),
                    )
                    self.last_hdr_mosaic = result['hdr_mosaic']
                    self.active_mosaic_path = result['hdr_mosaic']
                    self.last_xdr_png = result['xdr_png']
                    self.last_xdr_avif = result['xdr_avif']
                    out_file = Path(result['hdr_mosaic'])
                    if not out_file.is_file():
                        self.note = self.stitch_progress = "32-bit HDR 拼接完成。"
                        return
                    rel = out_file.relative_to(folder) if folder in out_file.parents else Path(out_file.name)
                elif kind == "linear":
                    out_file = process_linear_stitch(
                        folder,
                        notify=on_progress,
                        flat_field_path=self.flat_field_path if self._flat_field_is_valid() else None,
                    )
                    rel = out_file.relative_to(folder)
                    self.last_mosaic_path = str(out_file)
                    self.active_mosaic_path = str(out_file)
                else:
                    out_file = stitch_tiff_folder(folder, notify=on_progress)
                    rel = out_file.relative_to(folder)
                    self.last_mosaic_path = str(out_file)
                    self.active_mosaic_path = str(out_file)
                dt_info = detect_darktable()
                graded_ok = False
                if self.auto_grade_darktable:
                    preset_label = FILM_STOCK_PRESETS.get(self.darktable_preset, {}).get("short_label", self.darktable_preset)
                    scanner_label = SCANNER_PROFILES.get(self.scanner_profile, {}).get("short_label", self.scanner_profile)
                    self.stitch_progress = f"已完成 {rel}，正在用 {scanner_label} · {preset_label} 物理密度引擎出片…"
                    self.note = self.stitch_progress
                    self.publish()
                    try:
                        prior_mat, prior_meta = self._active_spectral_prior_matrix()
                        grade_res = grade_with_darktable_preset(
                            out_file,
                            preset_id=self.darktable_preset,
                            output_format="tiff16",
                            scanner_profile=self.scanner_profile,
                            flip_horizontal=self.flip_horizontal,
                            locked_dmin=self.locked_dmin_rgb,
                            neutralize_highlights=self.neutralize_highlights,
                            locked_recipe=self._active_locked_recipe(),
                            calibration_profile=self.calibration_profile_path or None,
                            spectral_prior_matrix=prior_mat,
                            spectral_prior_meta=prior_meta,
                            capture_binding=self._current_capture_binding(out_file),
                            **self._grade_adjustments(),
                        )
                        self.last_graded_path = grade_res["output"]
                        self.last_preview_path = grade_res["preview_path"]
                        self.preview_stale = False
                        self.last_dmin_rgb = grade_res["dmin_rgb"]
                        graded_ok = True
                        self.stitch_progress = f"已完成：{rel} · {scanner_label}（{preset_label}）16-bit 去色罩成片已就绪"
                        self.note = self.stitch_progress
                    except Exception as dt_err:
                        self.stitch_progress = f"已完成 {rel}（自动出片跳过：{dt_err}），生成快速预览…"
                if not graded_ok:
                    self.stitch_progress = f"已完成 {rel}，正在生成去橙罩正片预览…"
                    try:
                        prior_mat, _ = self._active_spectral_prior_matrix()
                        prev_info = render_fast_adjusted_preview(
                            out_file, preset_id=self.darktable_preset, scanner_profile=self.scanner_profile,
                            flip_horizontal=self.flip_horizontal, locked_dmin=self.locked_dmin_rgb,
                            neutralize_highlights=self.neutralize_highlights,
                            locked_recipe=self._active_locked_recipe(),
                            calibration_profile=self.calibration_profile_path or None,
                            spectral_prior_matrix=prior_mat,
                            **self._grade_adjustments(),
                        )
                        self.last_preview_path = prev_info["preview_path"]
                        self.last_dmin_rgb = prev_info["dmin_rgb"]
                    except Exception:
                        self.last_preview_path = ""
                    self.stitch_progress = f"已完成：{rel}"
                    self.note = f"拼接完成：{rel}（可一键选择胶卷预设全自动去色罩）"
                if self.auto_open_darktable and dt_info.get("gui"):
                    try:
                        open_in_darktable(out_file)
                        self.stitch_progress = f"已完成：{rel}（已自动在 Darktable 打开）"
                        self.note = f"拼接完成并已送入 Darktable：{rel}"
                    except Exception as dt_exc:
                        self.stitch_progress = f"已完成：{rel}（Darktable 打开失败：{dt_exc}）"
                        self.note = f"拼接完成：{rel}"
            except Exception as exc:
                self.stitch_progress = f"未完成：{exc}"
                self.note = f"拼接未完成 · {exc}"
            finally:
                self.joining = False
                self.joining_folder = None
                self.publish()

        with self.lock:
            if self.joining:
                raise ValueError("已有拼接或 XDR 导出正在运行。")
            self.joining = True
            self.joining_folder = folder.resolve()
        self.disarm()
        self.pending = False
        self.stitch_progress = "正在初始化拼接任务…"
        self.note = "正在后台拼接，请勿关闭程序。"
        threading.Thread(target=worker, daemon=False).start()

    def export_current_xdr(
        self,
        peak_nits: float = 1000.0,
        negative: bool = True,
        mosaic_path: str | None = None,
    ) -> dict:
        """Serialize HTTP re-exports with stitching and session changes."""
        _validate_luminance(peak_nits)
        if negative and self.calibration_profile_path:
            raise ValueError(
                "当前已启用 SDR 色卡标定配置，XDR PQ 导出暂不支持该标定模型；请先清除标定配置后再导出 XDR。"
            )
        if not self.operation_lock.acquire(timeout=0.35):
            raise RuntimeError("相机正在执行操作，请稍等。")
        try:
            with self.lock:
                if self.joining or self.packet.get('busy'):
                    raise RuntimeError("当前正在拍摄、拼接或导出，请稍等。")
                target = mosaic_path or self._resolve_active_mosaic()
                if not target:
                    raise ValueError("当前没有可导出的线性拼接 TIFF。")
                self.joining = True
                self.joining_folder = Path(target).expanduser().resolve().parent
            self.disarm()
            self.pending = False
        finally:
            self.operation_lock.release()
        try:
            prior_mat, prior_meta = self._active_spectral_prior_matrix() if negative else (None, None)
            result = export_xdr_pq_png(
                target,
                peak_nits=peak_nits,
                negative=negative,
                preset_id=self.darktable_preset if negative else None,
                scanner_profile=self.scanner_profile,
                flip_horizontal=self.flip_horizontal,
                locked_dmin=self.locked_dmin_rgb if negative else None,
                neutralize_highlights=self.neutralize_highlights,
                locked_recipe=self._active_locked_recipe() if negative else None,
                spectral_prior_matrix=prior_mat,
                spectral_prior_meta=prior_meta,
                capture_binding=self._current_capture_binding(target),
                **self._grade_adjustments(),
            )
            self.last_xdr_png, self.last_xdr_avif = result['xdr_png'], result['xdr_avif']
            return result
        finally:
            self.joining = False
            self.joining_folder = None
            self.publish()

    def _grade_adjustments(self) -> dict[str, Any]:
        return {
            "exposure_ev": self.exposure_ev, "warmth": self.warmth, "tint": self.tint,
            "auto_crop": self.auto_crop,
        }

    def preview_adjust(
        self, exposure_ev: float | None = None, warmth: float | None = None,
        tint: float | None = None, *, auto_crop: bool | None = None, require_mosaic: bool = True,
    ) -> dict[str, Any]:
        """Commit controls only after the preview for this session has been published."""
        with self.operation_lock:
            if self.joining or self.packet.get("busy"):
                raise RuntimeError("当前正在拍摄、拼接或导出，请稍等。")
            target = self._resolve_active_mosaic()
            if not target and require_mosaic:
                raise ValueError("请先完成线性拼接。")
            controls = clamp_adjustments(
                self.exposure_ev if exposure_ev is None else exposure_ev,
                self.warmth if warmth is None else warmth,
                self.tint if tint is None else tint,
            )
            crop = self.auto_crop if auto_crop is None else auto_crop
            if target:
                prior_mat, _ = self._active_spectral_prior_matrix()
                result = render_fast_adjusted_preview(
                    target, preset_id=self.darktable_preset, scanner_profile=self.scanner_profile,
                    flip_horizontal=self.flip_horizontal, locked_dmin=self.locked_dmin_rgb,
                    neutralize_highlights=self.neutralize_highlights,
                    locked_recipe=self._active_locked_recipe(),
                    calibration_profile=self.calibration_profile_path or None,
                    spectral_prior_matrix=prior_mat,
                    auto_crop=crop, **controls,
                )
                self.last_preview_path = result["preview_path"]
                self.last_dmin_rgb = result["dmin_rgb"]
            self.exposure_ev = controls["exposure_ev"]
            self.warmth = controls["warmth"]
            self.tint = controls["tint"]
            self.auto_crop = crop
            self.publish()
            return {"ok": True, "preview_path": self.last_preview_path, **self._grade_adjustments()}

    def _detect_flat_field(self) -> None:
        self._flat_field_hash_cache = None
        path = self.workspace / "flat_field.npy"
        self.flat_field_path = str(path) if load_flat_field(path) is not None else ""

    def _inspect_flat_field(self, *, force_rehash: bool = False) -> tuple[bool, str]:
        """Return (is_valid, sha256) using a (path, dev, ino, size, mtime_ns) stat cache."""
        if not self.flat_field_path:
            self._flat_field_hash_cache = None
            return False, ""
        p = Path(self.flat_field_path)
        try:
            st = p.stat()
        except OSError:
            self._flat_field_hash_cache = None
            return False, ""
        key = (str(p), int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
        if not force_rehash and self._flat_field_hash_cache is not None and self._flat_field_hash_cache[:5] == key:
            return self._flat_field_hash_cache[6], self._flat_field_hash_cache[5]
        is_valid = load_flat_field(p) is not None
        digest = ""
        if is_valid:
            try:
                digest = file_sha256(p)
            except OSError:
                is_valid = False
        self._flat_field_hash_cache = (*key, digest, is_valid)
        return is_valid, digest

    def _flat_field_is_valid(self) -> bool:
        ok, _ = self._inspect_flat_field(force_rehash=False)
        return ok

    def build_flat_field(self, source_path: str | None = None) -> dict[str, Any]:
        with self.operation_lock:
            if self.joining or self.auto or self.pending or self.packet.get("busy"):
                raise RuntimeError("请先暂停拍摄并等待拼接完成。")
            if source_path:
                source = Path(source_path).expanduser().resolve()
            else:
                checks = self.out.glob("check_*.CR2") if self.out else ()
                source = max((p for p in checks if p.is_file() and not p.is_symlink()),
                             key=lambda p: p.stat().st_mtime_ns, default=None)
            if source is None or not source.is_file():
                raise ValueError("找不到平场原片，请先移除底片并对空白灯板拍一张校准 RAW。")
            dst = self.workspace / "flat_field.npy"
            build_flat_field(source, dst)
            self.flat_field_path = str(dst)
            self._inspect_flat_field(force_rehash=True)
            self.publish()
            return {"ok": True, "flat_field_active": True, "flat_field_path": str(dst)}

    def clear_flat_field(self) -> dict[str, Any]:
        with self.operation_lock:
            if self.joining:
                raise RuntimeError("拼接期间无法清除平场。")
            if self.flat_field_path:
                (self.workspace / "flat_field.npy").unlink(missing_ok=True)
            self.flat_field_path = ""
            self._flat_field_hash_cache = None
            self.publish()
            return {"ok": True, "flat_field_active": False, "flat_field_path": ""}

    def set_scanner_profile(self, profile_id: str) -> dict[str, Any]:
        if profile_id not in SCANNER_PROFILES:
            raise ValueError(f"不支持的扫描仪色彩内核：{profile_id}")
        self.scanner_profile = profile_id
        self._save_roll_state()
        self.publish()
        return {"ok": True, "scanner_profile": self.scanner_profile}

    def set_flip_horizontal(self, enabled: bool) -> dict[str, Any]:
        self.flip_horizontal = bool(enabled)
        self._save_roll_state()
        self.publish()
        return {"ok": True, "flip_horizontal": self.flip_horizontal}

    def _resolve_active_mosaic(self) -> str:
        """Return the active linear master, preferring explicit active_mosaic_path or the newest existing master."""
        if self.active_mosaic_path and Path(self.active_mosaic_path).is_file():
            return self.active_mosaic_path
        cands: list[tuple[float, str]] = []
        for p in (self.last_hdr_mosaic, self.last_mosaic_path):
            if p and Path(p).is_file():
                try:
                    cands.append((Path(p).stat().st_mtime, p))
                except OSError:
                    pass
        if cands:
            cands.sort(key=lambda item: item[0], reverse=True)
            return cands[0][1]
        return self.last_hdr_mosaic or self.last_mosaic_path or ""

    def _read_meta_field(self, key: str) -> str:
        """Read camera setting from real gphoto.py nested meta['fields'][key]['value'] or flat fallback."""
        fields = self.meta.get("fields")
        if isinstance(fields, dict):
            entry = fields.get(key)
            if isinstance(entry, dict) and entry.get("value") is not None:
                return str(entry["value"]).strip()
            if entry is not None and not isinstance(entry, dict):
                return str(entry).strip()
        val = self.meta.get(key)
        return str(val).strip() if val is not None else ""

    def _flat_field_sha256(self, *, force_rehash: bool = False) -> str:
        ok, digest = self._inspect_flat_field(force_rehash=force_rehash)
        return digest if ok else ""

    def _current_capture_binding(self, master_path: str | Path | None = None) -> dict[str, Any]:
        flat_ok, flat_hash = self._inspect_flat_field(force_rehash=False)
        return {
            "camera_model": str(self.meta.get("model") or ""),
            "shutter": self._read_meta_field("shutterspeed"),
            "iso": self._read_meta_field("iso"),
            "aperture": self._read_meta_field("aperture"),
            "flat_field_active": flat_ok,
            "flat_field_sha256": flat_hash,
            "roll_lock_mode": self.roll_lock_mode,
            "locked_dmin_source": self.locked_dmin_source,
            "master_path": str(master_path) if master_path is not None else "",
        }

    def _inspect_active_calibration_profile(self) -> tuple[dict[str, Any] | None, str]:
        """Inspect active calibration file on disk using a stat cache; warn if replaced or corrupted."""
        if not self.calibration_profile_path:
            self._calib_file_cache = None
            return None, self.calibration_profile_warning
        p = Path(self.calibration_profile_path)
        try:
            st = p.stat()
        except OSError:
            self._calib_file_cache = None
            warn = f"已激活的标定配置文件已缺失（{p.name}），请重新加载或清除标定配置。"
            self.calibration_profile_warning = warn
            return None, warn
        key = (str(p), int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
        if self._calib_file_cache is not None and self._calib_file_cache[:5] == key:
            cached_digest, cached_data, cached_err = self._calib_file_cache[5], self._calib_file_cache[6], self._calib_file_cache[7]
            if cached_err:
                self.calibration_profile_warning = cached_err
                return None, cached_err
            if self.calibration_profile_sha256 and cached_digest != self.calibration_profile_sha256:
                warn = "已激活的标定配置文件在磁盘上已被替换（SHA-256 变更），请确认是否为预期配置。"
                self.calibration_profile_warning = warn
                return cached_data, warn
            return cached_data, self.calibration_profile_warning

        try:
            cdata = load_calibration_profile(p)
            digest = profile_sha256(cdata)
            warn = ""
            if self.calibration_profile_sha256 and digest != self.calibration_profile_sha256:
                warn = "已激活的标定配置文件在磁盘上已被替换（SHA-256 变更），摘要已同步更新，请确认是否为预期配置。"
                self.calibration_profile_summary = {
                    "source": str(p),
                    "profile_sha256": digest,
                    "model": cdata["model"],
                    "dmin": cdata["dmin"],
                    "loocv_mean_de00": cdata.get("loocv_mean_de00"),
                    "train_metrics": cdata.get("train_metrics"),
                    "validation_metrics": cdata.get("validation_metrics"),
                    "metadata": cdata.get("metadata"),
                }
            self.calibration_profile_warning = warn
            self._calib_file_cache = (*key, digest, cdata, "")
            return cdata, warn
        except Exception as exc:
            err = f"已激活的标定配置文件已损坏（{p.name}：{exc}），请重新加载或清除标定配置。"
            self.calibration_profile_warning = err
            self._calib_file_cache = (*key, "", None, err)
            return None, err

    def _current_calibration_warning(self) -> str:
        _, warn = self._inspect_active_calibration_profile()
        return warn

    def _current_calibration_dmin_status(self) -> dict[str, Any] | None:
        cdata, _ = self._inspect_active_calibration_profile()
        if cdata is None:
            return None
        return resolve_calibration_dmin(cdata, current_roll_dmin=self.locked_dmin_rgb)

    def _active_locked_recipe(self) -> dict[str, Any] | None:
        return self.locked_roll_recipe if self.roll_lock_mode == "full" else None

    def _roll_state_path(self) -> Path:
        return self.workspace / "roll_state.json"

    def _save_roll_state(self) -> None:
        """Persist roll-lock, anti-drift binding, scanner/stock presets, spectral prior & calibration across restarts."""
        resolved_cam = self.spectral_prior_camera_id or (
            self._effective_spectral_camera_id() if self.spectral_prior_enabled else ""
        )
        payload = {
            "schema_version": 2,
            "locked_dmin_rgb": self.locked_dmin_rgb,
            "locked_dmin_source": self.locked_dmin_source,
            "locked_dmin_capture_meta": self.locked_dmin_capture_meta,
            "roll_lock_mode": self.roll_lock_mode,
            "locked_roll_recipe": self.locked_roll_recipe,
            "roll_lock_exposure": self.roll_lock_exposure,
            "roll_capture_guard": self.roll_capture_guard,
            "neutralize_highlights": self.neutralize_highlights,
            "scanner_profile": self.scanner_profile,
            "darktable_preset": self.darktable_preset,
            "flip_horizontal": self.flip_horizontal,
            "spectral_prior_enabled": self.spectral_prior_enabled,
            "spectral_prior_camera_id": resolved_cam,
            "spectral_prior_backlight": self.spectral_prior_backlight,
            "spectral_prior_strength": self.spectral_prior_strength,
            "calibration_profile_path": self.calibration_profile_path,
            "calibration_profile_sha256": self.calibration_profile_sha256,
        }
        try:
            write_json_atomic(self._roll_state_path(), payload)
        except OSError:
            pass

    def _load_roll_state(self) -> None:
        """Restore persisted roll settings for the current workspace safely."""
        self.locked_dmin_rgb = None
        self.locked_dmin_source = ""
        self.locked_dmin_capture_meta = None
        self.roll_lock_mode = "off"
        self.locked_roll_recipe = None
        self.roll_lock_exposure = None
        self.roll_capture_guard = True
        self.neutralize_highlights = True
        self.scanner_profile = "noritsu_hs1800"
        self.darktable_preset = "auto_color"
        self.flip_horizontal = False
        self.spectral_prior_enabled = False
        self.spectral_prior_camera_id = ""
        self.spectral_prior_backlight = "LED-B5"
        self.spectral_prior_strength = 0.35
        self.calibration_profile_path = ""
        self.calibration_profile_sha256 = ""
        self.calibration_profile_summary = None
        self.calibration_profile_warning = ""
        self._calib_file_cache = None

        path = self._roll_state_path()
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        dmin = data.get("locked_dmin_rgb")
        if isinstance(dmin, list) and len(dmin) == 3 and all(isinstance(v, (int, float)) and v > 1e-5 for v in dmin):
            self.locked_dmin_rgb = [float(v) for v in dmin]
        self.locked_dmin_source = str(data.get("locked_dmin_source") or "")
        if isinstance(data.get("locked_dmin_capture_meta"), dict):
            self.locked_dmin_capture_meta = data["locked_dmin_capture_meta"]
        mode = str(data.get("roll_lock_mode") or "off")
        self.roll_lock_mode = mode if mode in ("off", "dmin", "full") else "off"
        if isinstance(data.get("locked_roll_recipe"), dict):
            self.locked_roll_recipe = data["locked_roll_recipe"]
        if isinstance(data.get("roll_lock_exposure"), dict):
            self.roll_lock_exposure = data["roll_lock_exposure"]
        if "roll_capture_guard" in data:
            self.roll_capture_guard = bool(data["roll_capture_guard"])
        if "neutralize_highlights" in data:
            self.neutralize_highlights = bool(data["neutralize_highlights"])

        sp = str(data.get("scanner_profile") or "")
        if not sp and isinstance(self.locked_roll_recipe, dict):
            sp = str(self.locked_roll_recipe.get("scanner_profile") or "")
        if sp in SCANNER_PROFILES:
            self.scanner_profile = sp

        dp = str(data.get("darktable_preset") or "")
        if not dp and isinstance(self.locked_roll_recipe, dict):
            dp = str(self.locked_roll_recipe.get("preset_id") or "")
        if dp in FILM_STOCK_PRESETS:
            self.darktable_preset = dp

        if "flip_horizontal" in data:
            self.flip_horizontal = bool(data["flip_horizontal"])

        self.spectral_prior_enabled = bool(data.get("spectral_prior_enabled", False))
        self.spectral_prior_camera_id = str(data.get("spectral_prior_camera_id") or "")
        bl = str(data.get("spectral_prior_backlight") or "LED-B5")
        if bl in {x["id"] for x in list_illuminants()}:
            self.spectral_prior_backlight = bl
        try:
            self.spectral_prior_strength = float(np.clip(float(data.get("spectral_prior_strength", 0.35)), 0.0, 1.0))
        except (TypeError, ValueError):
            self.spectral_prior_strength = 0.35

        cpath = str(data.get("calibration_profile_path") or "")
        saved_digest = str(data.get("calibration_profile_sha256") or "")
        if cpath:
            resolved = str(Path(cpath).expanduser().resolve())
            self.calibration_profile_path = resolved
            self.calibration_profile_sha256 = saved_digest
            if Path(resolved).is_file():
                try:
                    cdata = load_calibration_profile(resolved)
                    digest = profile_sha256(cdata)
                    if saved_digest and digest != saved_digest:
                        self.calibration_profile_warning = (
                            "上次激活的标定配置文件在重启前已被修改（SHA-256 变更），已按最新文件加载，请核对。"
                        )
                    self.calibration_profile_sha256 = digest
                    self.calibration_profile_summary = {
                        "source": resolved,
                        "profile_sha256": digest,
                        "model": cdata["model"],
                        "dmin": cdata["dmin"],
                        "loocv_mean_de00": cdata.get("loocv_mean_de00"),
                        "train_metrics": cdata.get("train_metrics"),
                        "validation_metrics": cdata.get("validation_metrics"),
                        "metadata": cdata.get("metadata"),
                    }
                except Exception as exc:
                    self.calibration_profile_warning = (
                        f"上次激活的标定配置文件已损坏（{Path(resolved).name}：{exc}），请重新加载或清除后再导出。"
                    )
            else:
                self.calibration_profile_warning = (
                    f"上次激活的标定配置文件不存在（{Path(resolved).name}），请重新加载或清除后再导出。"
                )

    def _effective_spectral_camera_id(self) -> str:
        if self.spectral_prior_camera_id:
            return match_camera_ssf(self.spectral_prior_camera_id) or ""
        return match_camera_ssf(str(self.meta.get("model") or "")) or ""

    def _current_optical_diagnostics(self) -> dict[str, Any]:
        query = self.spectral_prior_camera_id or str(self.meta.get("model") or "")
        return compute_optical_diagnostics(query, self.spectral_prior_backlight)

    def _active_spectral_prior_matrix(self) -> tuple[list[list[float]] | None, dict[str, Any] | None]:
        if not self.spectral_prior_enabled or self.calibration_profile_path:
            return None, None
        cam_id = self._effective_spectral_camera_id()
        if not cam_id:
            return None, None
        prior = compute_spectral_unmix_prior(cam_id, self.spectral_prior_backlight)
        blended = blend_unmix_matrix(prior["density_matrix"], self.spectral_prior_strength)
        meta = {
            "kind": "theoretical_prior",
            "calibrated_on_real_film": False,
            "camera_id": prior["camera_id"],
            "camera_label": prior["camera_label"],
            "camera_source": prior["camera_source"],
            "backlight_id": prior["backlight_id"],
            "backlight_label": prior["backlight_label"],
            "strength": round(float(self.spectral_prior_strength), 4),
        }
        return blended, meta

    def get_color_priors(self) -> dict[str, Any]:
        return {
            "cameras": list_camera_ssfs(),
            "illuminants": list_illuminants(),
            "colorchecker_references": list_builtin_colorchecker_references(),
            "matched_camera_id": self._effective_spectral_camera_id(),
            "backlight_id": self.spectral_prior_backlight,
            "spectral_prior_enabled": self.spectral_prior_enabled,
            "spectral_prior_camera_id": self.spectral_prior_camera_id,
            "spectral_prior_strength": self.spectral_prior_strength,
            "diagnostics": self._current_optical_diagnostics(),
        }

    def set_spectral_prior(
        self,
        *,
        enabled: bool | None = None,
        backlight_id: str | None = None,
        camera_id: str | None = None,
        camera_id_provided: bool = False,
        strength: float | None = None,
    ) -> dict[str, Any]:
        if backlight_id is not None:
            valid_ills = {x["id"] for x in list_illuminants()}
            if backlight_id not in valid_ills:
                raise ValueError(f"不支持的标准光源：{backlight_id}")
            self.spectral_prior_backlight = backlight_id
        if camera_id_provided:
            if not camera_id:
                self.spectral_prior_camera_id = ""
            else:
                matched = match_camera_ssf(camera_id)
                if matched is None:
                    raise ValueError(f"内置 52 款相机光谱库中找不到：{camera_id}")
                self.spectral_prior_camera_id = matched
        if strength is not None:
            val = float(strength)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError("光谱先验强度必须在 0.0–1.0 之间。")
            self.spectral_prior_strength = round(val, 4)
        if enabled is not None:
            eff_cam = self._effective_spectral_camera_id()
            if enabled and not eff_cam:
                raise ValueError("启用相机光谱先验前请先连接已内置 SSF 的相机，或手动选择一台相机型号。")
            self.spectral_prior_enabled = bool(enabled)
            if self.spectral_prior_enabled and not self.spectral_prior_camera_id and eff_cam:
                self.spectral_prior_camera_id = eff_cam

        self._save_roll_state()
        target = self._resolve_active_mosaic()
        if target and not self.joining:
            try:
                prior_mat, _ = self._active_spectral_prior_matrix()
                prev = render_fast_adjusted_preview(
                    target,
                    preset_id=self.darktable_preset,
                    scanner_profile=self.scanner_profile,
                    flip_horizontal=self.flip_horizontal,
                    locked_dmin=self.locked_dmin_rgb,
                    neutralize_highlights=self.neutralize_highlights,
                    locked_recipe=self._active_locked_recipe(),
                    calibration_profile=self.calibration_profile_path or None,
                    spectral_prior_matrix=prior_mat,
                    **self._grade_adjustments(),
                )
                self.last_preview_path = prev["preview_path"]
            except Exception:
                pass
        self.publish()
        mat, meta = self._active_spectral_prior_matrix()
        return {
            "ok": True,
            "spectral_prior_enabled": self.spectral_prior_enabled,
            "spectral_prior_camera_id": self._effective_spectral_camera_id(),
            "spectral_prior_backlight": self.spectral_prior_backlight,
            "spectral_prior_strength": self.spectral_prior_strength,
            "density_matrix": mat,
            "spectral_prior": meta,
            "diagnostics": self._current_optical_diagnostics(),
        }

    def set_roll_capture_guard(self, enabled: bool) -> dict[str, Any]:
        self.roll_capture_guard = bool(enabled)
        self._save_roll_state()
        self.note = (
            "已开启拍摄期防漂移硬拦截护栏：锁卷后禁止修改快门/ISO/光圈，拨盘漂移自动急停。"
            if self.roll_capture_guard
            else "已关闭拍摄期防漂移硬拦截（发生参数偏离时仍会显示警告）。"
        )
        self.publish()
        return {"ok": True, "roll_capture_guard": self.roll_capture_guard}

    def render_chart_preview(
        self,
        chart_path: str,
        *,
        slot: str = "train",
        flip_horizontal: bool = False,
        rotation_deg: int = 0,
    ) -> dict[str, Any]:
        src = Path(chart_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"找不到色卡线性 TIFF：{src}")
        slot_clean = "val" if str(slot).lower().strip() == "val" else "train"
        dst = self.workspace / f".chart_preview_{slot_clean}.jpg"
        info = generate_quick_negative_preview(
            src,
            out_jpg=dst,
            max_width=1600,
            flip_horizontal=bool(flip_horizontal),
            rotation_deg=int(rotation_deg),
        )
        w, h = info["mosaic_size"]
        return {
            "ok": True,
            "slot": slot_clean,
            "preview_path": str(dst),
            "width": int(w),
            "height": int(h),
            "flip_horizontal": bool(flip_horizontal),
            "rotation_deg": int(rotation_deg) % 360,
        }

    def fit_colorchecker_chart(
        self,
        *,
        base_path: str,
        chart_path: str,
        corners: list[list[float]] | list[tuple[float, float]],
        val_chart_path: str | None = None,
        val_corners: list[list[float]] | list[tuple[float, float]] | None = None,
        val_ev: float = 0.0,
        reference_id: str = "cc24_after2014",
        model: str = "poly2",
        film_stock: str = "",
        camera_model: str = "",
        scene_illuminant: str = "",
        scan_backlight: str = "",
        flip_horizontal: bool = False,
        rotation_deg: int = 0,
        output_path: str | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        base_src = Path(base_path).expanduser().resolve()
        chart_src = Path(chart_path).expanduser().resolve()
        chart_hash = file_sha256(chart_src)
        val_hash = None
        if val_chart_path:
            val_src = Path(val_chart_path).expanduser().resolve()
            val_hash = file_sha256(val_src)
            if val_hash == chart_hash:
                raise ValueError("验证色卡与训练色卡文件内容完全相同（SHA-256 一致），不能用同一帧兼作训练与独立验证。")
            if not val_corners or len(val_corners) != 4:
                raise ValueError(
                    "提供独立验证色卡时必须单独标注验证帧的 4 个角点（val_corners），禁止直接复用训练帧角点。"
                )
        else:
            val_src = None

        ref = load_colorchecker_reference(reference_id)
        base_info = sample_film_base_roi(base_src)
        train_pts = [(float(p[0]), float(p[1])) for p in corners]
        train_patches, _ = sample_colorchecker_patches(
            chart_src,
            train_pts,
            flip_horizontal=bool(flip_horizontal),
            rotation_deg=int(rotation_deg),
        )

        profile = fit_calibration_profile(
            train_patches,
            base_info["dmin"],
            model=model,
            film_stock=film_stock,
            camera_model=camera_model or str(self.meta.get("model") or ""),
            scene_illuminant=scene_illuminant,
            scan_backlight=scan_backlight or self.spectral_prior_backlight,
            reference=ref,
            capture_conditions={
                **self._current_capture_binding(chart_src),
                "base_source": str(base_src),
                "flip_horizontal": bool(flip_horizontal),
                "rotation_deg": int(rotation_deg) % 360,
            },
        )
        profile["inputs"] = {
            "base_sha256": file_sha256(base_src),
            "train_chart_sha256": chart_hash,
            "val_chart_sha256": val_hash,
        }
        train_eval = evaluate_calibration_patches(train_patches, profile, reference=ref)
        val_eval = None
        if val_src is not None:
            assert val_corners is not None
            v_pts = [(float(p[0]), float(p[1])) for p in val_corners]
            val_patches, _ = sample_colorchecker_patches(
                val_src,
                v_pts,
                flip_horizontal=bool(flip_horizontal),
                rotation_deg=int(rotation_deg),
            )
            val_eval = evaluate_calibration_patches(
                val_patches,
                profile,
                exposure_ev_offset=float(val_ev),
                exposure_source="recorded",
                reference=ref,
            )
            profile["validation_metrics"] = {k: v for k, v in val_eval.items() if k != "per_patch"}

        if output_path:
            dst = Path(output_path).expanduser().resolve()
        else:
            slug = sanitize_label(film_stock or "film") or "film"
            cal_dir = self.workspace / "calibrations"
            cal_dir.mkdir(parents=True, exist_ok=True)
            dst = cal_dir / f"{slug}_{make_stamp()}.filmdesk_calib.json"
        saved = save_calibration_profile(profile, dst)
        report_path = saved.with_name(f"{saved.stem}_report.md")
        report_path.write_text(format_calibration_report_md(profile, train_eval, val_eval), encoding="utf-8")

        activated = False
        if activate:
            self.set_calibration_profile(str(saved))
            activated = True

        return {
            "ok": True,
            "calibration_file": str(saved),
            "profile_sha256": profile_sha256(profile),
            "report_file": str(report_path),
            "model": profile["model"],
            "ridge": profile["ridge"],
            "loocv_mean_de00": profile["loocv_mean_de00"],
            "dmin": profile["dmin"],
            "train_metrics": profile["train_metrics"],
            "validation_metrics": profile.get("validation_metrics"),
            "activated": activated,
        }

    def _compute_roll_lock_warning(self, *, force_flat_rehash: bool = False) -> str:
        diffs: list[str] = []
        flat_ok, cur_hash = self._inspect_flat_field(force_rehash=force_flat_rehash)
        if self.flat_field_path and not flat_ok:
            diffs.append("平场文件已缺失或损坏（请重新采集或清除平场）")
        if self.roll_lock_mode == "off" or not self.roll_lock_exposure:
            return f"平场异常：{'；'.join(diffs)}。" if diffs else ""
        locked_shutter = str(self.roll_lock_exposure.get("shutter") or "")
        cur_shutter = self._read_meta_field("shutterspeed")
        if locked_shutter and cur_shutter and locked_shutter != cur_shutter:
            diffs.append(f"快门 {locked_shutter} → {cur_shutter}")
        elif bool(locked_shutter) != bool(cur_shutter):
            diffs.append(f"快门 {locked_shutter or '未知'} → {cur_shutter or '未知'}")
        locked_iso = str(self.roll_lock_exposure.get("iso") or "")
        cur_iso = self._read_meta_field("iso")
        if locked_iso and cur_iso and locked_iso != cur_iso:
            diffs.append(f"ISO {locked_iso} → {cur_iso}")
        elif bool(locked_iso) != bool(cur_iso):
            diffs.append(f"ISO {locked_iso or '未知'} → {cur_iso or '未知'}")
        locked_ap = str(self.roll_lock_exposure.get("aperture") or "")
        cur_ap = self._read_meta_field("aperture")
        if locked_ap and cur_ap and locked_ap != cur_ap:
            diffs.append(f"光圈 {locked_ap} → {cur_ap}")
        elif bool(locked_ap) != bool(cur_ap):
            diffs.append(f"光圈 {locked_ap or '未知'} → {cur_ap or '未知'}")
        locked_flat = bool(self.roll_lock_exposure.get("flat_field_active", False))
        if locked_flat != flat_ok:
            if not (self.flat_field_path and not flat_ok):
                diffs.append(f"平场 {'开' if locked_flat else '关'} → {'开' if flat_ok else '关'}")
        elif locked_flat and flat_ok:
            locked_hash = str(self.roll_lock_exposure.get("flat_field_sha256") or "")
            if locked_hash and cur_hash and locked_hash != cur_hash:
                diffs.append("平场增益文件已更换（SHA-256 变更）")
        if diffs:
            return f"当前翻拍条件与锁卷基准不一致（{'；'.join(diffs)}），跨格片基与密度可能发生偏移。"
        return ""

    def _refresh_live_preview_after_mode_change(self) -> None:
        target = self._resolve_active_mosaic()
        if not target or self.joining:
            self.preview_stale = False
            return
        try:
            prior_mat, _ = self._active_spectral_prior_matrix()
            prev = render_fast_adjusted_preview(
                target,
                preset_id=self.darktable_preset,
                scanner_profile=self.scanner_profile,
                flip_horizontal=self.flip_horizontal,
                locked_dmin=self.locked_dmin_rgb,
                neutralize_highlights=self.neutralize_highlights,
                locked_recipe=self._active_locked_recipe(),
                calibration_profile=self.calibration_profile_path or None,
                spectral_prior_matrix=prior_mat,
                **self._grade_adjustments(),
            )
            self.last_preview_path = prev["preview_path"]
            self.last_dmin_rgb = prev["dmin_rgb"]
            self.preview_stale = False
        except Exception:
            self.preview_stale = True

    def set_calibration_profile(self, path: str | None) -> dict[str, Any]:
        """Load and strictly validate a measured .filmdesk_calib.json profile (or clear when empty)."""
        if not path:
            self.calibration_profile_path = ""
            self.calibration_profile_sha256 = ""
            self.calibration_profile_summary = None
            self.calibration_profile_warning = ""
            self._calib_file_cache = None
            self._save_roll_state()
            self._refresh_live_preview_after_mode_change()
            self.note = "已清除实测标定配置，恢复默认密度引擎。"
            self.publish()
            return {
                "ok": True,
                "calibration_profile_path": "",
                "calibration_profile_sha256": "",
                "calibration_profile_summary": None,
                "calibration_dmin_status": None,
                "preview_path": self.last_preview_path,
            }
        resolved = str(Path(path).expanduser().resolve())
        data = load_calibration_profile(resolved)
        digest = profile_sha256(data)
        summary = {
            "source": resolved,
            "profile_sha256": digest,
            "model": data["model"],
            "dmin": data["dmin"],
            "loocv_mean_de00": data.get("loocv_mean_de00"),
            "train_metrics": data.get("train_metrics"),
            "validation_metrics": data.get("validation_metrics"),
            "metadata": data.get("metadata"),
        }
        self.calibration_profile_path = resolved
        self.calibration_profile_sha256 = digest
        self.calibration_profile_summary = summary
        self.calibration_profile_warning = ""
        self._calib_file_cache = None
        self._save_roll_state()
        self._refresh_live_preview_after_mode_change()
        dmin_status = resolve_calibration_dmin(data, current_roll_dmin=self.locked_dmin_rgb)
        film = (data.get("metadata") or {}).get("film_stock") or Path(resolved).name
        self.note = f"已加载实测标定配置（{film} · {data['model']}），预览与 SDR 导出已切换为 calibrated 引擎。"
        self.publish()
        return {
            "ok": True,
            "calibration_profile_path": self.calibration_profile_path,
            "calibration_profile_sha256": self.calibration_profile_sha256,
            "calibration_profile_summary": self.calibration_profile_summary,
            "calibration_dmin_status": dmin_status,
            "preview_path": self.last_preview_path,
        }

    def _read_photo_capture_meta(self, target_path: Path) -> dict[str, Any]:
        """Extract capture-time exposure/flat-field metadata recorded alongside a check RAW or TIFF."""
        meta: dict[str, Any] = {}
        try:
            st = target_path.stat()
            meta["captured_at"] = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
        except OSError:
            pass
        sidecar = target_path.with_suffix(".json")
        if sidecar.is_file():
            try:
                raw_sc = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(raw_sc, dict):
                    cm = raw_sc.get("capture_meta")
                    if isinstance(cm, dict):
                        meta.update({k: v for k, v in cm.items() if v not in (None, "")})
                    sh = raw_sc.get("measured_shutter") or raw_sc.get("exif_shutter")
                    if sh and not meta.get("shutter"):
                        meta["shutter"] = str(sh).strip()
                    if raw_sc.get("exif_iso") and not meta.get("iso"):
                        meta["iso"] = str(raw_sc["exif_iso"]).strip()
            except Exception:
                pass
        return meta

    def set_neutralize_highlights(self, enabled: bool) -> dict[str, Any]:
        self.neutralize_highlights = bool(enabled)
        self._save_roll_state()
        self.note = (
            "已开启高光自动中和（默认中性白平衡策略）。"
            if self.neutralize_highlights
            else "已关闭高光自动中和（保留通道斜率为 1，配合独立实测片基可更好保留环境色偏）。"
        )
        self.publish()
        return {"ok": True, "neutralize_highlights": self.neutralize_highlights}

    def lock_roll_dmin(self, source_path: str | None = None, mode: str = "full") -> dict[str, Any]:
        """Lock film-base Dmin or full density recipe for the entire roll."""
        if mode not in ("dmin", "full"):
            raise ValueError(f"不支持的锁卷模式：{mode}（可选：dmin / full）")

        target_path: Path | None = None
        source_label = ""
        if source_path:
            target_path = Path(source_path).expanduser().resolve()
            source_label = target_path.name
        else:
            active_master = self._resolve_active_mosaic()
            if active_master:
                target_path = Path(active_master).expanduser().resolve()
                source_label = f"拼接母版（{self.session_name or target_path.parent.name}）"
            elif self.out is not None:
                checks = sorted(self.out.glob("check_*.CR2"), key=lambda p: p.stat().st_mtime, reverse=True)
                if not checks:
                    checks = sorted(self.out.glob("tile_*.CR2"), key=lambda p: p.stat().st_mtime, reverse=True)
                if checks:
                    target_path = checks[0]
                    source_label = f"原片 {target_path.name}"

        capture_binding = {
            "shutter": self._read_meta_field("shutterspeed"),
            "iso": self._read_meta_field("iso"),
            "aperture": self._read_meta_field("aperture"),
            "flat_field_active": self._flat_field_is_valid(),
            "flat_field_sha256": self._flat_field_sha256(force_rehash=True),
            "master_path": str(target_path) if target_path is not None else "",
        }

        if target_path is None or not target_path.is_file():
            if self.last_dmin_rgb and len(self.last_dmin_rgb) == 3:
                self.locked_dmin_rgb = [round(float(x), 5) for x in self.last_dmin_rgb]
                self.locked_dmin_source = "当前组测算片基"
                self.locked_dmin_capture_meta = capture_binding
                self.roll_lock_mode = "dmin"
                self.locked_roll_recipe = None
                self.roll_lock_exposure = capture_binding
                self._save_roll_state()
                self.publish()
                return {
                    "ok": True,
                    "roll_lock_mode": self.roll_lock_mode,
                    "locked_dmin_rgb": self.locked_dmin_rgb,
                    "locked_dmin_source": self.locked_dmin_source,
                    "locked_roll_recipe": None,
                }
            raise ValueError("当前没有可供采样片基的拼接母版或 RAW 原片，请先拍一张测光片头或完成拼接。")

        photo_meta = self._read_photo_capture_meta(target_path)

        if mode == "full" and target_path.suffix.lower() in (".tif", ".tiff"):
            # Preserve previously measured film-base Dmin and its original capture binding when upgrading dmin -> full.
            preserved_dmin = list(self.locked_dmin_rgb) if (self.locked_dmin_rgb and len(self.locked_dmin_rgb) == 3) else None
            dmin_source = self.locked_dmin_source if preserved_dmin is not None else source_label
            effective_binding = (
                dict(self.roll_lock_exposure)
                if (preserved_dmin is not None and isinstance(self.roll_lock_exposure, dict))
                else capture_binding
            )
            recipe = extract_roll_recipe(
                target_path,
                scanner_profile=self.scanner_profile,
                preset_id=self.darktable_preset,
                neutralize_highlights=self.neutralize_highlights,
                locked_dmin=preserved_dmin,
            )
            recipe["dmin_source"] = dmin_source
            recipe["dmin_captured_at"] = (self.locked_dmin_capture_meta or {}).get("captured_at") or photo_meta.get("captured_at", "")
            recipe["tone_source"] = source_label
            recipe["tone_captured_at"] = photo_meta.get("captured_at", "")
            recipe["capture_binding"] = effective_binding
            self.locked_roll_recipe = recipe
            self.roll_lock_mode = "full"
            self.roll_lock_exposure = effective_binding
            self.locked_dmin_rgb = [round(float(x), 5) for x in recipe["dmin"]]
            self.locked_dmin_source = dmin_source
            if preserved_dmin is None:
                self.locked_dmin_capture_meta = {**capture_binding, **photo_meta}
            self.last_dmin_rgb = self.locked_dmin_rgb
            self._save_roll_state()
            self.note = (
                f"已锁定整卷全套参数（片基：{dmin_source}；阶调参考：{source_label}），同卷跨格将零漂移一致出片。"
            )
            self.publish()
            return {
                "ok": True,
                "roll_lock_mode": self.roll_lock_mode,
                "locked_dmin_rgb": self.locked_dmin_rgb,
                "locked_dmin_source": self.locked_dmin_source,
                "locked_roll_recipe": self.locked_roll_recipe,
            }

        # Verify photo-time exposure matches current camera setting before locking Dmin
        photo_shutter = str(photo_meta.get("shutter") or "")
        cur_shutter = str(capture_binding.get("shutter") or "")
        if photo_shutter and cur_shutter and photo_shutter != cur_shutter:
            raise ValueError(
                f"片基照片（{target_path.name}）拍摄快门为 {photo_shutter}，但当前相机快门已改为 {cur_shutter}，禁止误配锁定；"
                f"请将相机调回 {photo_shutter} 或在 {cur_shutter} 下重新拍摄一张空白片基。"
            )
        photo_iso = str(photo_meta.get("iso") or "")
        cur_iso = str(capture_binding.get("iso") or "")
        if photo_iso and cur_iso and photo_iso != cur_iso:
            raise ValueError(
                f"片基照片（{target_path.name}）拍摄 ISO 为 {photo_iso}，但当前相机 ISO 已改为 {cur_iso}，禁止误配锁定；"
                "请恢复一致参数或重新拍摄空白片基。"
            )

        bound_meta = {
            **capture_binding,
            **({k: v for k, v in photo_meta.items() if v not in (None, "")}),
            "master_path": str(target_path),
        }
        dmin = estimate_dmin_from_file(
            target_path,
            flat_field_path=self.flat_field_path if self._flat_field_is_valid() else None,
        )
        self.locked_dmin_rgb = dmin
        self.locked_dmin_source = source_label
        self.locked_dmin_capture_meta = bound_meta
        self.roll_lock_mode = "dmin"
        self.locked_roll_recipe = None
        self.roll_lock_exposure = bound_meta
        self.last_dmin_rgb = dmin
        self._save_roll_state()
        self.note = f"已锁定整卷片基 Dmin（{' / '.join(f'{v:.3f}' for v in dmin)}），后续同卷画格将沿用同一片基。"
        self.publish()
        return {
            "ok": True,
            "roll_lock_mode": self.roll_lock_mode,
            "locked_dmin_rgb": self.locked_dmin_rgb,
            "locked_dmin_source": self.locked_dmin_source,
            "locked_dmin_capture_meta": self.locked_dmin_capture_meta,
            "locked_roll_recipe": None,
        }

    def clear_roll_dmin(self) -> dict[str, Any]:
        self.locked_dmin_rgb = None
        self.locked_dmin_source = ""
        self.locked_dmin_capture_meta = None
        self.roll_lock_mode = "off"
        self.locked_roll_recipe = None
        self.roll_lock_exposure = None
        self._save_roll_state()
        self.note = "已解除整卷锁定，恢复逐格自动测算。"
        self.publish()
        return {
            "ok": True,
            "roll_lock_mode": "off",
            "locked_dmin_rgb": None,
            "locked_dmin_source": "",
            "locked_roll_recipe": None,
        }

    def grade_current_with_darktable(
        self,
        preset_id: str = "auto_color",
        output_format: str = "tiff16",
        mosaic_path: str | None = None,
        scanner_profile: str | None = None,
        flip_horizontal: bool | None = None,
        calibration_profile: str | None = None,
    ) -> dict[str, Any]:
        """Serialize physical density-domain or calibrated grading with stitching/capture."""
        if preset_id not in FILM_STOCK_PRESETS:
            raise ValueError(f"不支持的胶卷预设：{preset_id}")
        prof = scanner_profile or self.scanner_profile
        if prof not in SCANNER_PROFILES:
            raise ValueError(f"不支持的扫描仪色彩内核：{prof}")
        flip = self.flip_horizontal if flip_horizontal is None else bool(flip_horizontal)
        active_calib = calibration_profile if calibration_profile is not None else (self.calibration_profile_path or None)
        if active_calib is not None:
            # Strict validation before claiming lock so missing/corrupt profiles never silently fall back.
            load_calibration_profile(active_calib)
        if not self.operation_lock.acquire(timeout=2.0):
            raise RuntimeError("相机正在执行操作，请稍等。")
        try:
            with self.lock:
                if self.joining or self.packet.get("busy"):
                    raise RuntimeError("当前正在拍摄、拼接或导出，请稍等。")
                target = mosaic_path or self._resolve_active_mosaic()
                if not target:
                    raise ValueError("当前没有可去色罩的线性拼接 TIFF，请先完成拼接。")
                self.joining = True
                self.joining_folder = Path(target).expanduser().resolve().parent
            self.disarm()
            self.pending = False
            self.darktable_preset = preset_id
            self.scanner_profile = prof
            self.flip_horizontal = flip
            self._save_roll_state()
            label = FILM_STOCK_PRESETS[preset_id]["short_label"]
            scanner_label = SCANNER_PROFILES[prof]["short_label"]
            self.stitch_progress = (
                "正在使用实测标定配置（calibrated）出片…"
                if active_calib is not None
                else f"正在使用 {scanner_label} · {label} 物理密度引擎出片…"
            )
            self.note = self.stitch_progress
            self.publish()
        finally:
            self.operation_lock.release()
        try:
            prior_mat, prior_meta = self._active_spectral_prior_matrix()
            res = grade_with_darktable_preset(
                target,
                preset_id=preset_id,
                output_format=output_format,
                scanner_profile=prof,
                flip_horizontal=flip,
                locked_dmin=self.locked_dmin_rgb,
                neutralize_highlights=self.neutralize_highlights,
                locked_recipe=self._active_locked_recipe(),
                calibration_profile=active_calib,
                spectral_prior_matrix=prior_mat if active_calib is None else None,
                spectral_prior_meta=prior_meta if active_calib is None else None,
                capture_binding=self._current_capture_binding(target),
                **self._grade_adjustments(),
            )
            self.last_graded_path = res["output"]
            self.last_preview_path = res["preview_path"]
            self.preview_stale = False
            self.last_dmin_rgb = res["dmin_rgb"]
            self.stitch_progress = f"{scanner_label} 出片完成（{label}）：{Path(res['output']).name}"
            self.note = self.stitch_progress
            return res
        except Exception as exc:
            self.stitch_progress = f"去色罩出片失败：{exc}"
            self.note = self.stitch_progress
            raise
        finally:
            self.joining = False
            self.joining_folder = None
            self.publish()

    def handle_command(self, cmd: dict[str, Any]) -> None:
        action = cmd["cmd"]
        if self.joining and action not in ('halt', 'shutdown'):
            raise ValueError("拼接或 XDR 导出进行中，请稍等。")

        if action == "halt":
            self.disarm("自动快门已暂停，可继续手动拍摄。")
            return
        if action == "shutdown":
            self.disarm()
            self.done = True
            return
        if action == "set_workspace":
            if self.joining:
                raise ValueError("拼接进行中，暂不可切换工作目录。")
            new_ws = Path(cmd["path"]).expanduser().resolve()
            new_ws.mkdir(parents=True, exist_ok=True)
            self.workspace = new_ws
            # Clear stale session/master references from previous workspace
            self.out = None
            self.session_name = ""
            self.active_mosaic_path = ""
            self.last_mosaic_path = ""
            self.last_hdr_mosaic = ""
            self.last_preview_path = ""
            self.preview_stale = False
            self.last_graded_path = ""
            self.last_xdr_png = ""
            self.last_xdr_avif = ""
            self.last_dmin_rgb = None
            self._detect_flat_field()
            self._load_roll_state()
            self.note = f"已切换工作目录至 {self.workspace}"
            return
        if action == "set_thresholds":
            updated = {**self.thresholds.to_dict(), **(cmd.get("thresholds") or {})}
            self.thresholds = VisionThresholds.from_dict(updated)
            self.still.thresholds = self.thresholds
            self.tolerance_preset = "custom"
            self.note = "已更新自定义视觉与验收门限参数。"
            return
        if action == "set_preset":
            preset = str(cmd.get("preset", "comfort"))
            if preset not in TOLERANCE_PRESETS:
                raise ValueError(f"不支持的容错预设：{preset}")
            self.tolerance_preset = preset
            self.thresholds = VisionThresholds.from_dict(TOLERANCE_PRESETS[preset])
            self.still.thresholds = self.thresholds
            labels = {"strict": "精密导轨 (±0.35 mm)", "comfort": "手推舒适 (±0.90 mm)", "loose": "宽松自由 (±1.60 mm)"}
            self.note = f"已切换容错模式：{labels[preset]}。"
            return
        if action == "set_auto_darktable":
            self.auto_open_darktable = bool(cmd.get("enabled", False))
            self.note = "已开启拼接后自动在 Darktable 打开。" if self.auto_open_darktable else "已关闭自动打开 Darktable。"
            return
        if action == "set_defer_raw":
            self.defer_raw = bool(cmd.get("enabled", True))
            self.note = (
                "已开启极速防卡模式：拍时仅传预览 JPG，CR2 原片暂存 CF 卡并在拼接前统一批量拉取。"
                if self.defer_raw
                else "已切换为逐张实时回传 CR2+JPG 模式。"
            )
            return
        if action == "sync_raws":
            self.start_sync_deferred_raws(cmd.get("path"))
            return
        if action == "set_auto_grade_darktable":
            self.auto_grade_darktable = bool(cmd.get("enabled", True))
            self.note = (
                "已开启拼接完成后全自动 Darktable 去色罩出片。"
                if self.auto_grade_darktable
                else "已关闭拼接后自动去色罩出片（仍可随时手动一键出片）。"
            )
            return
        if action == "set_darktable_preset":
            pid = str(cmd.get("preset_id", "auto_color"))
            if pid not in FILM_STOCK_PRESETS:
                raise ValueError(f"不支持的胶卷预设：{pid}")
            self.darktable_preset = pid
            self._save_roll_state()
            self.note = f"已选择胶卷去色罩预设：{FILM_STOCK_PRESETS[pid]['label']}。"
            return
        if action == "set_brackets":
            if self.history:
                raise ValueError("第一张拍下后已锁定本组包围曝光档位，请另起新组后再调整。")
            if self.joining:
                raise ValueError("拼接进行中，请稍等。")
            self.bracket_count, self.bracket_step_ev = self._validate_brackets(
                cmd.get("bracket_count", self.bracket_count),
                cmd.get("bracket_step_ev", self.bracket_step_ev),
            )
            if self.out and (self.out / "session.json").is_file():
                try:
                    sess = json.loads((self.out / "session.json").read_text(encoding="utf-8"))
                    sess["bracket_count"] = self.bracket_count
                    sess["bracket_step_ev"] = self.bracket_step_ev
                    write_json_atomic(self.out / "session.json", sess)
                except Exception:
                    pass
            rec = self._refresh_exposure_recommendation()
            label = "单张快门" if self.bracket_count == 1 else f"HDR {self.bracket_count}×±{self.bracket_step_ev:g} EV"
            self.note = rec["message"] if rec else f"已切换曝光模式：{label}。"
            return
        if action == "resume":
            target_dir = Path(cmd["path"]).expanduser().resolve()
            self.resume_session(target_dir)
            return
        if action in ("join", "linear", "hdr_stitch"):
            if self.joining:
                raise ValueError("已有拼接任务正在运行，请稍等。")
            folder = Path(cmd["path"]).expanduser().resolve() if cmd.get("path") else self.out
            if folder is None or not folder.is_dir():
                raise ValueError("请先完成实拍或选择有效的拍摄组目录。")
            peak_nits = float(cmd.get('peak_nits', 1000.0))
            if action == 'hdr_stitch':
                _validate_luminance(peak_nits)
            if action in ("linear", "hdr_stitch"):
                summary = inspect_session(folder)
                source_plan = json.loads((folder / 'plan.json').read_text(encoding='utf-8'))
                ready_for_stitch = summary is not None and summary.has_raw and (
                    (source_plan.get('scan_mode') == "free" and summary.captured >= 2)
                    or (summary.captured == summary.total and summary.total >= 2)
                    or (summary.status in ("completed", "stitched") and summary.captured >= 2)
                )
                if not ready_for_stitch:
                    raise ValueError("线性试拼需要至少 2 张已完成的 RAW 实拍图（网格模式需拍完全部格位）。")
            self._run_stitch_async(action, folder, peak_nits=peak_nits)
            return

        if action in ("start", "demo", "usb", "disconnect"):
            if self.joining:
                raise ValueError("拼接进行中，请稍等。")
            self.disarm()
            if action == "disconnect":
                self.close_camera()
                self.mode = "idle"
                self.meta = {}
                with self.lock:
                    self.latest_frame_jpg = b""
                self.reset_session(
                    str(self.plan.get("fmt", "135")),
                    float(self.plan.get("mm", 18.0)),
                    self.pitch,
                    self.hold,
                )
                self.note = "已断开相机。需要时可重新点击「连接 USB 相机」。"
                return
            new_mode = action if action != "start" else self.mode
            if new_mode == "idle":
                raise ValueError("尚未连接相机。请先连接 USB 相机，或手动进入模拟演示。")
            width = 18.0 if new_mode == "demo" else float(cmd.get("width", self.plan.get("mm", 18.0)))
            fmt = str(cmd.get("fmt", self.plan.get("fmt", "135")))
            pitch = float(cmd.get("pitch", self.pitch))
            hold = float(cmd.get("hold", self.hold))
            name = str(cmd.get("name", ""))
            custom_w = cmd.get("custom_film_w")
            custom_h = cmd.get("custom_film_h")
            if not math.isfinite(hold) or pitch not in (4.74, 4.75):
                raise ValueError("请检查齿孔节距（4.74 / 4.75）与停稳时间。")
            # Validate plan before touching camera state
            bracket_settings = self._validate_brackets(
                cmd.get('bracket_count', self.bracket_count), cmd.get('bracket_step_ev', self.bracket_step_ev))
            build_plan(fmt, width, custom_film_w=custom_w, custom_film_h=custom_h)

            if action == "usb":
                if self.cam is None or cmd.get("port"):
                    self.close_camera()
                    cam = GPhotoCamera(dual_timeout=self.thresholds.dual_pair_timeout_s)
                    try:
                        cam.open(port=cmd.get("port"))
                        self.meta = cam.info()
                    except Exception:
                        try:
                            cam.close()
                        except Exception:
                            pass
                        raise
                    self.cam = cam
                self.mode = "usb"
            elif action == "demo":
                self.close_camera()
                self.mode = "demo"
                self.meta = self.demo.info()

            keep_pre_shot_calib = action == "start" and not self.history
            prev_stats = dict(self.stats) if keep_pre_shot_calib and self.stats else {}
            prev_calib_shots = list(self.calib_shots) if keep_pre_shot_calib and getattr(self, "calib_shots", None) else []
            prev_calib = dict(self.calib) if keep_pre_shot_calib and self.calib else None

            self.bracket_count, self.bracket_step_ev = bracket_settings
            self.reset_session(
                fmt,
                width,
                pitch,
                hold,
                name=name,
                custom_film_w=custom_w,
                custom_film_h=custom_h,
                scan_mode=cmd.get("scan_mode") or self.scan_mode,
            )
            if prev_calib_shots:
                self.calib_shots = prev_calib_shots
            if prev_stats:
                self.stats = prev_stats
                self._refresh_exposure_recommendation()
            if prev_calib:
                self.calib = prev_calib
            mode_tip = "自由边拍边拼模式：拍完首张后随手推片，缺口自动标红提示。" if self.scan_mode == "free" else "固定网格模式：对准左上角虚线，先手动拍第一张。"
            if self.mode == "usb":
                cert_tag = "" if self.meta.get("certified") else "（实验性兼容机型）"
                self.note = f"已建新组{cert_tag} · {mode_tip}"
            else:
                self.note = f"演示模式 · {mode_tip}"
            return

        if action in ("set", "refresh"):
            if not self.cam:
                raise ValueError("请先连接 USB 相机。")
            if self.history and action == "set":
                raise ValueError("第一张拍下后已锁定本组相机参数，请另起新组后再调整。")
            self.disarm()
            actual_val = ""
            field_name = str(cmd.get("name", ""))
            if (
                action == "set"
                and self.roll_lock_mode != "off"
                and self.roll_capture_guard
                and field_name in ("shutterspeed", "iso", "aperture")
                and not cmd.get("force")
            ):
                raise ValueError(
                    f"当前已启用整卷防漂移锁，禁止修改 {field_name} 以免同卷曝光漂移；请先解除锁卷或关闭防漂移护栏。"
                )
            if action == "set":
                actual_val = self.cam.set_value(field_name, str(cmd["value"]))
                if field_name == "iso":
                    # Changing ISO invalidates previous shutter-based RAW exposure measurements
                    self.calib_shots = []
                    self.stats = {}
            self.meta = self.cam.info()
            rec = self._refresh_exposure_recommendation()
            if action == "set" and field_name == "shutterspeed":
                sec = parse_shutter_seconds(actual_val)
                sec_str = f"（{sec:.3g}s）" if sec else ""
                tail = f" · {rec['message']}" if rec else "（提示：5D2 实时取景下快门声包含反光板/快门帘复位动作，真实曝光时长以下次 CR2 EXIF 核实为准）"
                self.note = f"✓ 机身快门已写入并回读确认：{actual_val}{sec_str}{tail}"
            elif action == "set":
                self.note = f"✓ 机身 {field_name} 已写入并回读确认：{actual_val}。"
            else:
                self.note = "已从机身重新读取参数。"
            return

        if action == "cal":
            if self.history:
                raise ValueError("请在拍摄第一张之前执行定标。")
            self.disarm()
            if self.mode == "demo":
                self.demo.holes = True
            pitch = float(cmd.get("pitch", self.pitch))
            self.pitch = pitch if pitch in (4.74, 4.75) else 4.75
            self.pending = "cal"
            return

        if action == "test":
            if self.history or not self.cam:
                raise ValueError("实拍校准 RAW 仅在连接相机且未拍首张时可用。")
            self.disarm()
            pitch = float(cmd.get("pitch", self.pitch))
            self.pitch = pitch if pitch in (4.74, 4.75) else 4.75
            self.pending = "test"
            return

        if action == "arm":
            if not self.history or not self.target():
                raise ValueError("请先手动拍摄第一张。")
            if self.blind:
                raise ValueError("上一张尚未复核或已失锁，请先在有纹理位置手动拍摄或退回补拍。")
            self.streak = 0
            self.disabled.clear()
            self.still.clear()
            self.auto = True
            self.note = "自动快门待命。手推到位后松手，听到完成提示音再移动。"
            return

        if action == "snap":
            if not self.target():
                raise ValueError("本组已全部拍完。")
            self.disarm()
            if self.mode == "demo" and self.demo.holes:
                raise ValueError("请先应用定标或切换回底片画面。")
            self.pending = "forced" if cmd.get("force") else "manual"
            return

        if action == "undo":
            if self.joining:
                raise ValueError("拼接进行中，请稍等。")
            self.disarm()
            if not self.history or self.out is None:
                return
            rec = self.history.pop()
            p = self.out / rec["file"]
            prefix = f"retake-{make_stamp()}-"
            candidates = [p, self.out / rec["anchor"]]
            for bracket in rec.get('brackets') or []:
                for key in ('file', 'jpeg'):
                    name = bracket.get(key)
                    if name and Path(name).name == name:
                        candidate = self.out / name
                        candidates.append(candidate)
            # Recorded spelling first: on case-insensitive macOS volumes a guessed
            # .JPG path may also open a .jpg file and otherwise rename its casing.
            for candidate in list(candidates):
                if candidate.suffix.lower() != '.npy':
                    candidates.extend([candidate.with_suffix('.JPG'), candidate.with_suffix('.jpg')])
            for item in dict.fromkeys(candidates):
                if item.exists():
                    item.rename(self.out / (prefix + item.name))
            self.jpeg = self.history[-1].get("jpeg") if self.history else None
            self.blind = False
            if self.tile_anchors:
                self.tile_anchors.pop()
            if self.tile_thumbs:
                self.tile_thumbs.pop()
            if self.tile_anchors:
                self.ref, self.refpos, self.rot, self.scale = self.tile_anchors[-1]
            else:
                self.ref = None
                self.refpos = (0.0, 0.0)
                self.rot = 0.0
                self.scale = 1.0
            if self.coverage_map is not None:
                positions = [(float(h["pos"][0]), float(h["pos"][1])) for h in self.history]
                self.last_coverage = self.coverage_map.analyze(positions)
            self.lastfile = self.history[-1]["file"] if self.history else ""
            self.save_logs()
            self.note = "已退回上一张。原片已重命名留底，请核对位置后补拍。"
            return

        if action == "nudge" and self.mode == "demo" and self.target():
            self.demo.holes = False
            goal = self.target()
            if cmd.get("goto") and goal is not None:
                self.demo.x, self.demo.y = float(goal[0]), float(goal[1])
            else:
                self.demo.x = float(np.clip(self.demo.x - float(cmd.get("x", 0.0)), -4.0, 48.0))
                self.demo.y = float(np.clip(self.demo.y - float(cmd.get("y", 0.0)), -4.0, 52.0))
            self.still.clear()
            return

        raise ValueError(f"未知命令：{action}")

    def _review_jpeg(self, primary_path: Path, prev_jpg: Path | None = None) -> None:
        side = primary_path.with_suffix(".JPG")
        if not side.exists():
            side = primary_path.with_suffix(".jpg")
        self.jpeg = None
        if not side.exists() or side == primary_path:
            return
        try:
            qa = analyze_jpeg(
                side,
                pitch=self.pitch,
                previous=prev_jpg,
                width_mm=self.plan["mm"],
                sensor_width_mm=self.sensor_width_mm,
                thresholds=self.thresholds,
            )
            qa["file"] = side.name
            self.jpeg = qa
        except Exception as exc:
            self.jpeg = {"file": side.name, "error": str(exc)}

    def _refresh_exposure_recommendation(self) -> dict[str, Any] | None:
        if not self.stats or not self.stats.get("channels"):
            return None
        fields = self.meta.get("fields") or {}
        shutter_field = fields.get("shutterspeed") or {}
        cur_shutter = str(shutter_field.get("value", ""))
        choices = list(shutter_field.get("choices") or [])
        rec = recommend_shutter_from_raw(
            self.stats,
            cur_shutter,
            choices,
            measured_shutter=self.stats.get("measured_shutter"),
            bracket_count=self.bracket_count,
            bracket_step_ev=self.bracket_step_ev,
            prior_calib_shots=getattr(self, "calib_shots", None),
        )
        if rec:
            self.stats["recommendation"] = rec
        return rec

    def _inspect_calibration_shot(self, frame_bgr: np.ndarray) -> None:
        assert self.cam is not None
        pf = self.cam.preflight_capture() if hasattr(self.cam, "preflight_capture") else None
        out = self.ensure_session_dir()
        stem = out / f"check_{make_stamp()}"
        self.publish(frame_jpg=encode_preview_jpg(frame_bgr), busy=True)
        res = self.cam.capture(stem, preflight_result=pf) if pf is not None else self.cam.capture(stem)
        self.lastfile = res.primary_path.name
        self.note = "校准 RAW 已保存，正在分析 Bayer 通道与 EXIF…"
        self._review_jpeg(res.primary_path)
        self.stats = raw_channel_stats(res.primary_path, pitch=self.pitch, sensor_width_mm=self.sensor_width_mm)
        fields = self.meta.get("fields") or {}
        shutter_field = fields.get("shutterspeed") or {}
        meas_lbl = str(self.stats.get("exif_shutter") or shutter_field.get("value", ""))
        self.stats["measured_shutter"] = meas_lbl
        self.stats["capture_meta"] = {
            "shutter": meas_lbl,
            "iso": self._read_meta_field("iso"),
            "aperture": self._read_meta_field("aperture"),
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "flat_field_active": self._flat_field_is_valid(),
            "flat_field_sha256": self._flat_field_sha256(force_rehash=False),
        }
        chs = self.stats.get("channels") or {}
        meas_sec = self.stats.get("exif_exposure_sec") or parse_shutter_seconds(meas_lbl)
        if chs and meas_sec:
            p92_list = [float(c["p92"]) for c in chs.values() if isinstance(c.get("p92"), (int, float))]
            self.calib_shots.append(
                {
                    "shutter": meas_lbl,
                    "sec": float(meas_sec),
                    "clip_pct": max(float(c["clip_pct"]) for c in chs.values()),
                    "p999": max(float(c["p999"]) for c in chs.values()),
                    "p92": max(p92_list) if p92_list else None,
                }
            )
        rec = self._refresh_exposure_recommendation()
        if self.jpeg:
            self.stats["jpeg"] = self.jpeg
        self.calib = self.stats.get("perfs")
        if not self.calib and self.jpeg and self.jpeg.get("perfs"):
            self.calib = {**self.jpeg["perfs"], "src": "jpeg"}
        elif self.calib:
            self.calib = {**self.calib, "src": "raw"}
        write_json_atomic(res.primary_path.with_suffix(".json"), self.stats)
        if rec:
            self.note = rec["message"]
        else:
            self.note = "校准照已存，请查看 RAW 通道统计。" if not self.calib else "已从校准照识别齿孔，请核对后采用。"

    def _shoot(
        self,
        frame_bgr: np.ndarray,
        gray: np.ndarray,
        cur_feat,
        pos: tuple[float, float],
        angle: float,
        scale: float,
        quality: dict[str, Any] | None,
        src: str,
    ) -> None:
        if self.joining:
            raise ValueError("拼接或导出期间不可拍摄。")
        if self.roll_lock_mode != "off" and self.roll_capture_guard:
            # Refresh camera fields before EVERY USB shot (including tile #2+ and retries) and fail closed on read error.
            if self.mode == "usb" and self.cam is not None:
                try:
                    self.meta = self.cam.info()
                except Exception as exc:
                    msg = f"拍摄前无法读取相机曝光参数（{exc}），已急停以防跨格漂移。"
                    self.disarm(f"防漂移拦截 · {msg}")
                    raise RuntimeError(f"防漂移拦截：{msg}") from exc
            drift_warn = self._compute_roll_lock_warning(force_flat_rehash=True)
            if drift_warn:
                self.disarm(f"防漂移拦截 · {drift_warn}")
                raise RuntimeError(f"防漂移拦截：{drift_warn}")
        pf = None
        if self.mode == "usb" and self.cam is not None and hasattr(self.cam, "preflight_capture"):
            cached_f = (self.meta.get("fields") or None) if (self.history and not (self.roll_lock_mode != "off" and self.roll_capture_guard)) else None
            try:
                pf = self.cam.preflight_capture(cached_fields=cached_f)
            except TypeError:
                pf = self.cam.preflight_capture()
            if isinstance(pf, dict) and isinstance(pf.get("fields"), dict):
                self.meta = {**self.meta, "fields": pf["fields"]}
                if self.roll_lock_mode != "off" and self.roll_capture_guard:
                    drift_warn_pf = self._compute_roll_lock_warning(force_flat_rehash=False)
                    if drift_warn_pf:
                        self.disarm(f"防漂移拦截 · {drift_warn_pf}")
                        raise RuntimeError(f"防漂移拦截：{drift_warn_pf}")
        out = self.ensure_session_dir()
        if shutil.disk_usage(out).free < 100_000_000:
            raise OSError("可用磁盘空间不足 100 MB，停止采集。")
        idx = len(self.history) + 1
        stem = out / f"tile_{idx:03d}"

        if src == "auto" and (self.disabled.is_set() or time.monotonic() - self.heartbeat > 1.2):
            self.disarm("自动快门已暂停。")
            return

        # Quarantine any unrecorded partial files for this tile_NNN left behind by a previously
        # interrupted/force-quit bracket sequence so zero files are deleted AND capture isn't blocked.
        recorded_files = {
            str(h.get("file", ""))
            for h in self.history
        } | {
            str(b.get(k, ""))
            for h in self.history
            for b in (h.get("brackets") or [])
            for k in ("file", "jpeg")
        }
        orphan_stamp = make_stamp()
        for orphan in sorted(out.glob(f"{stem.name}*")):
            if orphan.is_file() and orphan.name not in recorded_files and (
                orphan.stem == stem.name or orphan.stem.startswith(f"{stem.name}_ev")
            ):
                try:
                    orphan.rename(out / f"incomplete-{orphan_stamp}-{orphan.name}")
                except OSError:
                    pass

        self.note = "正在拍摄和保存，请保持静止…"
        self.publish(frame_jpg=encode_preview_jpg(frame_bgr), busy=True)

        brackets = []
        if self.bracket_count > 1:
            camera = self.cam if self.mode == 'usb' else self.demo
            assert camera is not None

            def on_step(index, total, step, stage: str = ""):
                sh = getattr(step, "shutter", "")
                sh_part = f" ({sh}s)" if sh else ""
                stage_tail = f" · {stage}" if stage else ""
                self.note = f"包围曝光 {index}/{total} · {step.target_ev:+.1f} EV{sh_part}{stage_tail}，请保持静止…"
                self.publish(busy=True)

            self.note = f"正在采集 {self.bracket_count} 档包围曝光，请保持静止…"
            self.publish(busy=True)
            kwargs: dict[str, Any] = {'preflight_result': pf} if pf is not None else {}
            if self.mode == 'usb':
                kwargs['defer_raw'] = self.defer_raw
            try:
                res, brackets = camera.capture_bracket(
                    stem, bracket_count=self.bracket_count, step_ev=self.bracket_step_ev,
                    on_step=on_step, **kwargs)
            except TypeError:
                kwargs.pop('defer_raw', None)
                res, brackets = camera.capture_bracket(
                    stem, bracket_count=self.bracket_count, step_ev=self.bracket_step_ev,
                    on_step=on_step, **kwargs)
            if self.mode == "usb" and self.cam is not None and self.roll_lock_mode != "off" and self.roll_capture_guard:
                try:
                    self.meta = self.cam.info()
                    post_warn = self._compute_roll_lock_warning()
                    if post_warn:
                        self.disarm(f"包围后快门未回位 · {post_warn}")
                except Exception:
                    pass
        elif self.mode == "usb":
            assert self.cam is not None
            try:
                res = (
                    self.cam.capture(stem, preflight_result=pf, defer_raw=self.defer_raw)
                    if pf is not None
                    else self.cam.capture(stem, defer_raw=self.defer_raw)
                )
            except TypeError:
                res = self.cam.capture(stem, preflight_result=pf) if pf is not None else self.cam.capture(stem)
        else:
            res = self.demo.capture(stem)

        anchor_name = f"{stem.name}.npy"
        np.save(out / anchor_name, gray, allow_pickle=False)
        rec_entry: dict[str, Any] = {
            "file": res.primary_path.name,
            "pos": [round(float(pos[0]), 5), round(float(pos[1]), 5)],
            "rotation": float(angle),
            "scale": float(scale),
            "anchor": anchor_name,
            "target": self.target(),
            "method": src,
            "match": quality,
            "after": "待检查",
            **({'brackets': brackets} if brackets else {}),
        }
        if getattr(res, "raw_pending", False):
            rec_entry.update(
                {
                    "raw_pending": True,
                    "remote_folder": res.remote_folder,
                    "remote_raw": res.remote_raw,
                    "remote_jpeg": res.remote_jpeg,
                }
            )
        self.history.append(rec_entry)
        matched_refpos = self.refpos
        self.ref = cur_feat
        self.refpos = (float(pos[0]), float(pos[1]))
        self.rot = float(angle)
        self.scale = float(scale)
        self.tile_anchors.append((cur_feat, self.refpos, self.rot, self.scale))
        self.tile_thumbs.append(encode_thumb_b64(frame_bgr))
        if self.coverage_map is not None:
            positions = [(float(h["pos"][0]), float(h["pos"][1])) for h in self.history]
            self.last_coverage = self.coverage_map.analyze(positions, current_pos=self.refpos)
        self.lastfile = res.primary_path.name
        self.still.clear()
        self.streak = 0
        self.last_time = None
        self.save_logs()
        if getattr(res, "raw_pending", False):
            self.note = f"已保存预览 {stem.name}.JPG（CR2 已存 CF 卡）"
        else:
            self.note = f"已保存 {res.primary_path.name}"
        self.blind = False

        if self.mode == "usb":
            assert self.cam is not None
            self.blind = True
            prev_rec: dict[str, Any] | None = None
            if len(self.history) > 1:
                prior = self.history[:-1]
                if quality is not None:
                    # Compare against the exact reference anchor tile that live tracking matched
                    prev_rec = min(
                        prior,
                        key=lambda r: math.hypot(
                            float(r["pos"][0]) - matched_refpos[0],
                            float(r["pos"][1]) - matched_refpos[1],
                        ),
                    )
                elif self.scan_mode != "free":
                    prev_rec = prior[-1]
                else:
                    # Forced shot in free mode: only compare if an earlier tile actually overlaps >=20%
                    fov_w = float(self.plan["mm"])
                    fov_h = float(self.plan.get("height_mm") or fov_w / 1.5)
                    best = min(
                        prior,
                        key=lambda r: max(
                            abs(float(r["pos"][0]) - pos[0]) / max(fov_w, 1e-3),
                            abs(float(r["pos"][1]) - pos[1]) / max(fov_h, 1e-3),
                        ),
                    )
                    if (
                        abs(float(best["pos"][0]) - pos[0]) <= 0.80 * fov_w
                        and abs(float(best["pos"][1]) - pos[1]) <= 0.80 * fov_h
                    ):
                        prev_rec = best
            prev_jpg = (out / prev_rec["file"]).with_suffix(".JPG") if prev_rec else None
            if prev_jpg and not prev_jpg.exists():
                prev_jpg = prev_jpg.with_suffix(".jpg") if prev_jpg.with_suffix(".jpg").exists() else None
            self._review_jpeg(res.primary_path, prev_jpg)

            concern: str | None = None
            th = self.thresholds
            if self.jpeg:
                q = self.jpeg
                self.history[-1]["jpeg"] = q
                if q.get("error"):
                    concern = "JPEG 解码异常"
                elif prev_rec and not q.get("match"):
                    concern = "拍后 JPEG 匹配不足"
                elif prev_rec and q.get("view_delta_mm"):
                    dxy = q["view_delta_mm"]
                    ds = math.hypot(*(pos[j] - prev_rec["pos"][j] - dxy[j] for j in (0, 1)))
                    q["preview_difference_mm"] = round(ds, 4)
                    if (
                        ds > th.jpeg_preview_diff_mm
                        or abs(q["match"]["rot"]) > th.jpeg_rot_deg
                        or abs(q["match"]["scale"] - 1.0) > th.jpeg_scale_diff
                    ):
                        concern = "JPEG 与预览位移或姿态超阈需复核"
                self.save_logs()

            time.sleep(0.35)
            decode_preview_bgr(self.cam.preview_jpeg())
            after_gray = to_tracking_gray(decode_preview_bgr(self.cam.preview_jpeg()))
            after_match = match_features(cur_feat, extract_features(after_gray), thresholds=th)
            if (
                after_match is None
                or math.hypot(*after_match["shift"]) > th.post_shift_frac
                or abs(after_match["rot"]) > th.post_rot_deg
                or abs(after_match["scale"] - 1.0) > th.post_scale_diff
            ):
                self.blind = True
                self.disarm("已保存，但快门前后画面一致性未通过。请核对原片，可退回补拍或手动继续。")
                self.history[-1]["after"] = "需复核"
            else:
                self.history[-1]["after"] = "预览一致"
                self.blind = False

            if concern:
                self.history[-1]["after"] = concern
                self.disarm(f"已保存 · {concern}。请检查原片，按需退回补拍。")
        else:
            self.history[-1]["after"] = "模拟"

        self.save_logs()
        if self.scan_mode == "free":
            if self.last_coverage and self.last_coverage.get("complete"):
                self.disarm(f"{self.note} · 画幅已 100% 完整覆盖（共 {len(self.history)} 张），可直接执行 16-bit 拼接！")
            elif self.last_coverage:
                gap_cnt = len(self.last_coverage.get("gaps", []))
                nxt = self.last_coverage.get("next_region") or ""
                self.note = f"{self.note} · 覆盖 {self.last_coverage['coverage_pct']:.1f}%（剩 {gap_cnt} 处缺口，建议往「{nxt}」推）"
        elif not self.target():
            self.disarm(f"{self.note} · 本组已全部拍完，请核对覆盖并执行拼接。")

    def step(self) -> None:
        now = time.monotonic()
        if self.auto and (self.disabled.is_set() or now - self.heartbeat > 1.2):
            self.disarm("控制界面失去活跃响应，已停用自动快门。")

        if self.mode == "idle":
            self.publish(size=None, focus=[], reason="未连接 USB 相机")
            return

        if self.joining:
            self.publish()
            return

        if self.mode == "usb" and not self.target():
            # Keep Canon EOS awake (sends PTP KeepDeviceOn 0x911d via wait_for_event) when AutoPowerOff=60s
            if self.cam is not None and now - self._last_usb_keepalive > 15.0:
                self._last_usb_keepalive = now
                if hasattr(self.cam, "_drain_events"):
                    try:
                        self.cam._drain_events(2, timeout_ms=5)
                    except Exception:
                        pass
            self.publish()
            return

        if self.mode == "usb":
            assert self.cam is not None
            raw_jpg = self.cam.preview_jpeg()
            frame_bgr = decode_preview_bgr(raw_jpg)
        else:
            frame_bgr = self.demo.frame_bgr()
            raw_jpg = encode_preview_jpg(frame_bgr)

        if frame_bgr.shape[1] <= frame_bgr.shape[0]:
            raise ValueError("请保持横向全画面取景预览。")
        if self.viewshape and self.viewshape != frame_bgr.shape and self.history:
            raise ValueError("预览分辨率发生变化，请关闭局部放大并恢复全幅取景。")
        self.viewshape = frame_bgr.shape

        t_now = time.monotonic()
        if self.last_time:
            inst_fps = 1.0 / max(0.001, t_now - self.last_time)
            self.fps = 0.78 * self.fps + 0.22 * inst_fps if self.fps else inst_fps
        self.last_time = t_now

        todo = self.pending
        self.pending = False

        if todo == "cal":
            cal = detect_perforations(
                cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY),
                pitch=self.pitch,
                sensor_width_mm=self.sensor_width_mm,
            )
            if cal:
                marked = frame_bgr.copy()
                for x, y in cal["centers"]:
                    cv.drawMarker(marked, (round(x), round(y)), (76, 231, 255), cv.MARKER_CROSS, 32, 3)
                cal["preview"] = base64.b64encode(encode_preview_jpg(marked, 88)).decode("ascii")
                cal["src"] = "preview"
                self.calib = cal
                self.note = "已检出完整齿孔，请核对十字标记并按需采用。"
            else:
                self.calib = None
                self.note = "未检出至少三个等距完整齿孔，请移动片边重试或用标尺手填视野宽。"
        elif todo == "test":
            self._inspect_calibration_shot(frame_bgr)
            return

        gray = to_tracking_gray(frame_bgr)
        cur_feat = extract_features(gray)
        th = self.thresholds

        frozen = False
        if self.mode == "usb":
            if self.prev_gray is None or not np.array_equal(self.prev_gray, gray):
                self.last_change = t_now
            self.prev_gray = gray
            frozen = (t_now - self.last_change) >= th.frozen_frame_timeout_s
            if frozen:
                self.disarm("预览帧持续重复（流冻结），自动快门已停。请检查取景更新。")

        goal = self.target()
        m = self._match_any_anchor(cur_feat) if (self.history and goal is not None) else None
        w_mm = float(self.plan["mm"])
        aspect = float(self.plan.get("aspect", 1.5))
        hold_sec = self.still.add(gray)

        angle = self.rot
        scale = self.scale
        pos: tuple[float, float] | None = None
        diff: list[float] | None = None
        reason = "已拍完"

        if m and goal is not None:
            angle += m["rot"]
            scale *= m["scale"]
            pos = (self.refpos[0] - m["shift"][0] * w_mm, self.refpos[1] - m["shift"][1] * w_mm / aspect)
            diff = [pos[0] - goal[0], pos[1] - goal[1]]

        existing_positions = [(float(h["pos"][0]), float(h["pos"][1])) for h in self.history]
        if self.coverage_map is not None:
            self.last_coverage = self.coverage_map.analyze(existing_positions, current_pos=pos)

        near = False
        overlap_ratio = 0.0
        novel_ratio = 0.0
        if goal is not None:
            if not self.history:
                reason = "对准画幅左上角 · 手动首拍"
            elif not m or pos is None:
                reason = "未锁定重叠 · 推回已拍区域"
            elif abs(angle) > th.max_total_rot_deg or abs(m["rot"]) > th.max_step_rot_deg:
                reason = "角度偏移 · 扶正片框"
            elif abs(scale - 1.0) > th.max_total_scale_diff or abs(m["scale"] - 1.0) > th.max_step_scale_diff:
                reason = "倍率变化 · 检查片面平整"
            elif self.scan_mode == "free" and self.coverage_map is not None:
                cov_mask = self.coverage_map.build_mask(existing_positions)
                overlap_ratio = self.coverage_map.max_overlap_ratio(pos, existing_positions)
                novel_ratio = self.coverage_map.novel_target_fraction(pos, cov_mask)
                gaps = self.last_coverage.get("gaps", []) if self.last_coverage else []
                patches_gap = self.coverage_map.covers_gap_patch(pos, cov_mask, gaps)
                min_dist_mm = min(
                    (math.hypot(pos[0] - ex, pos[1] - ey) for ex, ey in existing_positions),
                    default=999.0,
                )
                if self.last_coverage and self.last_coverage.get("next_aim"):
                    aim = self.last_coverage["next_aim"]
                    diff = [pos[0] - aim[0], pos[1] - aim[1]]
                if overlap_ratio < 0.20:
                    reason = "推太远了 · 略微回退保持重叠"
                elif novel_ratio < 0.06 and not (patches_gap and min_dist_mm >= 1.2):
                    nxt = self.last_coverage.get("next_region") if self.last_coverage else None
                    reason = (
                        "画幅已 100% 覆盖 · 可直接拼接"
                        if (self.last_coverage and self.last_coverage.get("complete"))
                        else f"此处已拍过 · 推向「{nxt or '红色缺口'}」"
                    )
                else:
                    near = True
                    label_pct = max(1, round(novel_ratio * 100))
                    reason = f"补缺口到位 (+{label_pct}%) · 松手拍" if novel_ratio < 0.06 else f"新区域到位 (+{label_pct}%) · 松手拍"
            elif diff is None or max(abs(diff[0]), abs(diff[1])) > th.max_pos_err_mm:
                reason = "按箭头移动画面"
            else:
                near = True
                reason = "到位停稳 · 请松手"

        if frozen:
            near = False
            reason = "重复帧 · 检查 USB"
        elif self.mode == "usb" and self.fps > 0 and self.fps < th.min_live_fps and goal is not None and self.history:
            near = False
            reason = f"预览帧率过低（{self.fps:.1f} fps）"

        if not near:
            self.streak = 0
        else:
            if self.streak == 0:
                self.around = t_now
            self.streak += 1

        held = min(hold_sec, t_now - self.around) if near else 0.0
        ready = near and self.streak >= th.still_min_frames and held >= self.hold
        if ready:
            reason = "已停稳 · 可曝光"

        if todo == "manual" and self.history and not (ready or near):
            self.note = "尚未进入目标范围。请推入靶圈后再拍，或点击「手动接管」。"
        elif (
            todo == "forced"
            or (todo == "manual" and (not self.history or ready or near))
            or (ready and self.auto and not self.disabled.is_set() and not self.blind and todo is False)
        ):
            forced = todo == "forced"
            use_pos = (float(goal[0]), float(goal[1])) if (forced or pos is None) and goal is not None else pos
            use_angle = 0.0 if (forced or pos is None) else angle
            use_scale = 1.0 if (forced or pos is None) else scale
            assert use_pos is not None
            self._shoot(frame_bgr, gray, cur_feat, use_pos, use_angle, use_scale, m, str(todo or "auto"))
            self.publish(frame_jpg=raw_jpg)
            return

        self.publish(
            frame_jpg=raw_jpg,
            size=[int(frame_bgr.shape[1]), int(frame_bgr.shape[0])],
            focus=focus_scores(gray),
            live_exposure=analyze_live_exposure(
                frame_bgr,
                bracket_count=self.bracket_count,
                bracket_step_ev=self.bracket_step_ev,
            ),
            match=m,
            delta=diff,
            current_pos=[round(pos[0], 3), round(pos[1], 3)] if pos is not None else None,
            overlap_pct=round(overlap_ratio * 100, 1),
            novel_pct=round(novel_ratio * 100, 1),
            angle=angle,
            scale=scale,
            held=round(held, 2),
            near=near,
            ready=ready,
            reason=reason,
        )

    def run_loop(self) -> None:
        failures = 0
        try:
            while not self.done:
                loop_start = time.monotonic()
                try:
                    cmd = self.q.get(timeout=0.02 if loop_start - self.heartbeat < 2.0 else 0.15)
                    with self.operation_lock:
                        self.handle_command(cmd)
                except queue.Empty:
                    pass
                except Exception as exc:
                    self.pending = False
                    self.disarm(str(exc))
                    self.publish(error=True)
                    continue

                if self.done:
                    break

                if time.monotonic() - self.heartbeat > 2.5:
                    if self.auto:
                        self.disarm("控制界面未激活，已停用自动快门。")
                    self.pending = False
                    # Keep serving occasional state updates without spinning CPU
                    time.sleep(0.08)
                    continue

                try:
                    with self.operation_lock:
                        self.step()
                    failures = 0
                except Exception as exc:
                    self.pending = False
                    failures += 1
                    self.disarm(f"已暂停 · {exc}")
                    self.publish(error=True)
                    time.sleep(min(0.25 * failures, 2.0))

                elapsed = time.monotonic() - loop_start
                min_cycle = 0.15 if self.mode == "idle" else 0.08
                time.sleep(max(0.0, min_cycle - elapsed))
        finally:
            self.close_camera()

    def list_workspace_sessions(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in list_sessions(self.workspace)]

    def _is_target_joining(self, target: Path) -> bool:
        if not self.joining or self.joining_folder is None:
            return False
        jf = self.joining_folder
        return jf == target or target in jf.parents

    def delete_workspace_session(self, session_path: str | Path) -> dict[str, str]:
        """Safely move a session directory to Trash.

        Priority rule:
        - Historical (inactive) sessions can ALWAYS be deleted immediately, even while LiveView
          is streaming or another session is active — only an active stitch/export writing inside
          that exact directory blocks deletion.
        - For the currently loaded active session, auto-shutter is disarmed immediately and we
          wait briefly (up to 2.5s) for any in-flight LiveView frame / single capture to finish.
        """
        target = Path(session_path).expanduser().resolve()
        with self.lock:
            if self._is_target_joining(target):
                raise RuntimeError("该拍摄组正在执行拼接或导出，请等待当前任务完成后再删除。")
            is_active = self.out is not None and self.out.resolve() == target

        if not is_active:
            res = delete_session_to_trash(self.workspace, target)
            self.note = f"已将拍摄组「{res['deleted']}」移入废纸篓。"
            self.publish()
            return res

        # Active session: disarm auto-shutter first so no new shot starts, then wait for
        # any in-flight LiveView frame or active USB transfer to release operation_lock.
        self.disarm()
        if not self.operation_lock.acquire(timeout=2.5):
            raise RuntimeError("当前拍摄组正在执行快门拍摄或 RAW 传输，请等待本张落盘后再删除。")
        try:
            with self.lock:
                if self._is_target_joining(target):
                    raise RuntimeError("该拍摄组正在执行拼接或导出，请等待当前任务完成后再删除。")
                if self.packet.get("busy"):
                    raise RuntimeError("当前拍摄组正在执行快门拍摄或 RAW 传输，请等待本张落盘后再删除。")
                still_active = self.out is not None and self.out.resolve() == target
            res = delete_session_to_trash(self.workspace, target)
            if still_active:
                self.reset_session(
                    str(self.plan.get("fmt", "135")),
                    float(self.plan.get("mm", 18.0)),
                    self.pitch,
                    self.hold,
                    scan_mode=self.scan_mode,
                )
            self.note = f"已将拍摄组「{res['deleted']}」移入废纸篓。"
            self.publish()
            return res
        finally:
            self.operation_lock.release()

    def list_usb_devices(self) -> list[dict[str, Any]]:
        return [d.to_dict() for d in list_usb_cameras()]

    def run_probe_safe(self, port: str | None = None, preview_frames: int = 8) -> dict[str, Any]:
        """Run non-destructive hardware diagnostics even while USB camera is already connected."""
        if not self.operation_lock.acquire(timeout=3.0):
            return {"ok": False, "error": "相机正在执行拍摄或传输，请稍后再试。"}
        try:
            if self.joining or self.packet.get("busy"):
                return {"ok": False, "error": "当前正在拍摄或后台拼接，请稍后再运行体检。"}
            if self.mode == "usb" and self.cam is not None and not getattr(self.cam, "is_demo", False):
                from .camera.gphoto import explain_gp_error, jpeg_dimensions

                report: dict[str, Any] = {
                    "detected_devices": [d.to_dict() for d in list_usb_cameras()],
                }
                try:
                    info = self.cam.info()
                    self.meta = info
                    report.update(info)
                    if preview_frames > 0:
                        first_t = time.monotonic()
                        first_buf = self.cam.preview_jpeg()
                        width, height = jpeg_dimensions(first_buf)
                        start_t = time.monotonic()
                        samples = []
                        for _ in range(max(0, preview_frames - 1)):
                            buf = self.cam.preview_jpeg()
                            w, h = jpeg_dimensions(buf)
                            samples.append({"width": w, "height": h, "bytes": len(buf)})
                        elapsed = time.monotonic() - start_t
                        report["preview"] = {
                            "width": width,
                            "height": height,
                            "first_frame_ms": round((start_t - first_t) * 1000.0, 1),
                            "fps": round(len(samples) / max(elapsed, 1e-6), 2) if samples else round(self.fps, 2),
                            "timed_frames": samples,
                        }
                    report["ok"] = True
                except Exception as exc:
                    report["ok"] = False
                    report["error"] = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else explain_gp_error(exc)
                return report
            from .camera.gphoto import run_readonly_probe

            return run_readonly_probe(port, preview_frames)
        finally:
            self.operation_lock.release()
