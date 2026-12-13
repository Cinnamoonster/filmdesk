"""FastAPI + WebSocket local loopback server for the FilmDesk desktop app."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .camera.gphoto import run_readonly_probe
from .color import (
    detect_darktable,
    export_with_darktable_cli,
    generate_quick_negative_preview,
    list_film_stock_presets,
    list_scanner_profiles,
    open_in_darktable,
)
from .runtime import FilmDeskEngine

CONFLICTING_APPS = frozenset(
    {
        "ptpcamerad",
        "mscamerad-xpc",
        "ptpcamera",
        "eos utility",
        "eos utility 2",
        "eos utility 3",
        "capture one",
        "image capture",
        "photos",
        "gphoto2",
    }
)

MACOS_SAFE_PTP_DAEMONS = ("ptpcamerad", "mscamerad-xpc", "PTPCamera")


def release_macos_ptp_daemons() -> dict[str, Any]:
    """Release stateless macOS built-in PTP camera daemons so libgphoto2 can claim USB."""
    if sys.platform != "darwin":
        return {"ok": False, "released": [], "note": "仅 macOS 需要释放系统 PTP 守护进程。"}
    released: list[str] = []
    for proc in MACOS_SAFE_PTP_DAEMONS:
        res = subprocess.run(["pkill", "-9", "-x", proc], capture_output=True)
        if res.returncode == 0:
            released.append(proc)
    time.sleep(0.2)
    return {"ok": True, "released": released}


def detect_usb_conflicts() -> list[dict[str, Any]]:
    """Detect macOS/Linux background processes known to claim USB cameras (exact process name match)."""
    if sys.platform.startswith("win"):
        return []
    try:
        out = subprocess.check_output(["ps", "-axo", "pid=,comm="], text=True, timeout=2.0)
    except Exception:
        return []
    found: list[dict[str, Any]] = []
    self_pid = os.getpid()
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_str, comm = parts
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if pid == self_pid:
            continue
        name = Path(comm).name
        if name.lower() in CONFLICTING_APPS:
            found.append({"pid": pid, "name": name, "matched": name})
    return found


class CommandPayload(BaseModel):
    cmd: str
    fmt: str | None = None
    scan_mode: str | None = None
    width: float | None = None
    pitch: float | None = None
    hold: float | None = None
    name: str | None = None
    value: str | None = None
    port: str | None = None
    force: bool | None = None
    goto: bool | None = None
    x: float | None = None
    y: float | None = None
    path: str | None = None
    custom_film_w: float | None = None
    custom_film_h: float | None = None
    preset: str | None = None
    preset_id: str | None = None
    enabled: bool | None = None
    thresholds: dict[str, Any] | None = None
    bracket_count: int | None = None
    bracket_step_ev: float | None = None
    peak_nits: float | None = None


class XDRExportPayload(BaseModel):
    mosaic_path: str | None = None
    peak_nits: float = Field(default=1000.0, gt=203.0, le=10000.0)
    negative: bool = True


class SessionDeletePayload(BaseModel):
    path: str


class RawSyncPayload(BaseModel):
    session_path: str | None = None


class RawImportDirPayload(BaseModel):
    source_dir: str
    session_path: str | None = None


class DarktableActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mosaic_path: str | None = None
    style_xmp: str | None = None
    output_path: str | None = None
    preset_id: str = "auto_color"
    output_format: str = "tiff16"
    scanner_profile: str | None = None
    flip_horizontal: bool | None = None
    calibration_profile: str | None = None


class CalibrationProfilePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str | None = None


class SpectralPriorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool | None = None
    backlight_id: str | None = None
    camera_id: str | None = None
    strength: float | None = None


class ChartPreviewPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chart_path: str
    slot: str = "train"
    flip_horizontal: bool = False
    rotation_deg: int = 0


class ChartFitPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_path: str
    chart_path: str
    corners: list[list[float]]
    val_chart_path: str | None = None
    val_corners: list[list[float]] | None = None
    val_ev: float = 0.0
    reference_id: str = "cc24_after2014"
    model: str = "poly2"
    film_stock: str = ""
    camera_model: str = ""
    scene_illuminant: str = ""
    scan_backlight: str = ""
    flip_horizontal: bool = False
    rotation_deg: int = 0
    output_path: str | None = None
    activate: bool = True


class ScannerProfilePayload(BaseModel):
    scanner_profile: str


class TogglePayload(BaseModel):
    enabled: bool


class AdjustPayload(BaseModel):
    exposure_ev: float | None = None
    warmth: float | None = None
    tint: float | None = None


class SourcePathPayload(BaseModel):
    source_path: str | None = None


class LockDminPayload(BaseModel):
    source_path: str | None = None
    mode: str = "full"


def create_app(engine: FilmDeskEngine, token: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        worker = threading.Thread(target=engine.run_loop, name="filmdesk-engine", daemon=False)
        worker.start()
        try:
            yield
        finally:
            engine.disabled.set()
            engine.done = True
            worker.join(timeout=5.0)

    app = FastAPI(title="FilmDesk Local Engine", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_token(x_desk: str | None = Header(default=None)) -> None:
        if x_desk != token:
            raise HTTPException(status_code=403, detail="无效的本地引擎访问凭证。")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "mode": engine.mode}

    @app.get("/api/state")
    def get_state(active: bool = True, x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        if active:
            engine.heartbeat = time.monotonic()
        else:
            engine.disabled.set()
        return engine.get_packet()

    @app.get("/api/sessions")
    def get_sessions(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return {
            "workspace": str(engine.workspace),
            "sessions": engine.list_workspace_sessions(),
        }

    @app.post("/api/sessions/delete")
    async def delete_session(
        payload: SessionDeletePayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            res = await asyncio.to_thread(engine.delete_workspace_session, payload.path)
            return {"ok": True, **res, "sessions": engine.list_workspace_sessions()}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/raws/sync")
    async def sync_deferred_raws(
        payload: RawSyncPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            res = await asyncio.to_thread(engine.start_sync_deferred_raws, payload.session_path)
            return {"ok": True, **res}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/raws/import-dir")
    async def import_deferred_raws_dir(
        payload: RawImportDirPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            res = await asyncio.to_thread(
                engine.import_deferred_raws,
                payload.source_dir,
                payload.session_path,
            )
            return {"ok": True, **res, "sessions": engine.list_workspace_sessions()}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/devices")
    def get_devices(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return {
            "devices": engine.list_usb_devices(),
            "conflicts": detect_usb_conflicts(),
        }

    @app.post("/api/system/release-usb")
    async def release_usb_daemons(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        result = await asyncio.to_thread(release_macos_ptp_daemons)
        result["conflicts"] = detect_usb_conflicts()
        return result

    @app.get("/api/darktable/status")
    def get_darktable_status(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return detect_darktable()

    @app.get("/api/darktable/presets")
    def get_darktable_presets(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return {
            "presets": list_film_stock_presets(),
            "scanner_profiles": list_scanner_profiles(),
        }

    @app.post("/api/color/scanner-profile")
    def set_scanner_profile(
        payload: ScannerProfilePayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return engine.set_scanner_profile(payload.scanner_profile)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/color/flip-horizontal")
    def set_flip_horizontal(
        payload: TogglePayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        return engine.set_flip_horizontal(payload.enabled)

    @app.post("/api/color/neutralize-highlights")
    def set_neutralize_highlights(
        payload: TogglePayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        return engine.set_neutralize_highlights(payload.enabled)

    @app.post("/api/color/calibration-profile")
    def set_calibration_profile(
        payload: CalibrationProfilePayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return engine.set_calibration_profile(payload.path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/color/priors")
    def get_color_priors(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return engine.get_color_priors()

    @app.post("/api/color/spectral-prior")
    def set_spectral_prior(
        payload: SpectralPriorPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return engine.set_spectral_prior(
                enabled=payload.enabled,
                backlight_id=payload.backlight_id,
                camera_id=payload.camera_id,
                camera_id_provided="camera_id" in payload.model_fields_set,
                strength=payload.strength,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/color/roll-guard")
    def set_roll_capture_guard(
        payload: TogglePayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        return engine.set_roll_capture_guard(payload.enabled)

    @app.post("/api/calibration/chart-preview")
    async def render_chart_preview(
        payload: ChartPreviewPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return await asyncio.to_thread(
                engine.render_chart_preview,
                payload.chart_path,
                slot=payload.slot,
                flip_horizontal=payload.flip_horizontal,
                rotation_deg=payload.rotation_deg,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/fit-chart")
    async def fit_colorchecker_chart(
        payload: ChartFitPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return await asyncio.to_thread(
                engine.fit_colorchecker_chart,
                base_path=payload.base_path,
                chart_path=payload.chart_path,
                corners=payload.corners,
                val_chart_path=payload.val_chart_path,
                val_corners=payload.val_corners,
                val_ev=payload.val_ev,
                reference_id=payload.reference_id,
                model=payload.model,
                film_stock=payload.film_stock,
                camera_model=payload.camera_model,
                scene_illuminant=payload.scene_illuminant,
                scan_backlight=payload.scan_backlight,
                flip_horizontal=payload.flip_horizontal,
                rotation_deg=payload.rotation_deg,
                output_path=payload.output_path,
                activate=payload.activate,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def preview_adjust(**options: Any) -> dict[str, Any]:
        try:
            return engine.preview_adjust(**options)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/color/preview-adjust")
    def adjust_color(payload: AdjustPayload, x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return preview_adjust(exposure_ev=payload.exposure_ev, warmth=payload.warmth, tint=payload.tint)

    @app.post("/api/color/reset-adjust")
    def reset_adjust(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return preview_adjust(exposure_ev=0.0, warmth=0.0, tint=0.0, require_mosaic=False)

    @app.post("/api/color/auto-crop")
    def set_auto_crop(payload: TogglePayload, x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return preview_adjust(auto_crop=payload.enabled, require_mosaic=False)

    @app.post("/api/calibration/flat-field")
    def build_flat_field(
        payload: SourcePathPayload | None = None,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return engine.build_flat_field(payload.source_path if payload else None)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/calibration/flat-field/clear")
    def clear_flat_field(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return engine.clear_flat_field()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/color/lock-dmin")
    async def lock_roll_dmin(
        payload: LockDminPayload | None = None,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            src_path = payload.source_path if payload is not None else None
            mode = payload.mode if payload is not None else "full"
            return await asyncio.to_thread(engine.lock_roll_dmin, src_path, mode)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/color/clear-dmin")
    def clear_roll_dmin(x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        return engine.clear_roll_dmin()

    @app.post("/api/darktable/grade")
    async def grade_darktable_preset(
        payload: DarktableActionPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return await asyncio.to_thread(
                engine.grade_current_with_darktable,
                payload.preset_id,
                payload.output_format,
                payload.mosaic_path,
                payload.scanner_profile,
                payload.flip_horizontal,
                payload.calibration_profile,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/mosaic/preview")
    def get_mosaic_preview(
        path: str = Query(...),
        tok: str = Query(default=""),
        x_desk: str | None = Header(default=None),
    ):
        if x_desk != token and tok != token:
            raise HTTPException(status_code=403, detail="无效的本地引擎访问凭证。")
        target = Path(path).expanduser().resolve()
        ws = engine.workspace.resolve()
        if not target.is_file() or ws not in target.parents:
            raise HTTPException(status_code=404, detail="预览图不存在。")
        return FileResponse(target, media_type="image/jpeg")

    @app.post("/api/darktable/preview")
    async def build_mosaic_preview(
        payload: DarktableActionPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        target = payload.mosaic_path or engine._resolve_active_mosaic()
        if not target:
            raise HTTPException(status_code=400, detail="当前没有已生成的线性拼接 TIFF。")
        try:
            res = await asyncio.to_thread(generate_quick_negative_preview, target)
            engine.last_preview_path = res["preview_path"]
            engine.last_dmin_rgb = res["dmin_rgb"]
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/darktable/open")
    async def launch_darktable(
        payload: DarktableActionPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        target = payload.mosaic_path or engine._resolve_active_mosaic()
        if not target:
            raise HTTPException(status_code=400, detail="当前没有已生成的线性拼接 TIFF，请先完成拼接。")
        try:
            return await asyncio.to_thread(open_in_darktable, target, payload.style_xmp or None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hdr/export-xdr")
    async def export_xdr(
        payload: XDRExportPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        try:
            return await asyncio.to_thread(
                engine.export_current_xdr,
                payload.peak_nits,
                payload.negative,
                payload.mosaic_path,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/darktable/export")
    async def export_darktable(
        payload: DarktableActionPayload,
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        target = payload.mosaic_path or engine._resolve_active_mosaic()
        if not target:
            raise HTTPException(status_code=400, detail="当前没有已生成的 mosaic.tif。")
        if not payload.style_xmp:
            raise HTTPException(status_code=400, detail="请先指定一个 Darktable negadoctor 风格 .xmp 文件路径。")
        try:
            out = await asyncio.to_thread(export_with_darktable_cli, target, payload.style_xmp, payload.output_path)
            return {"ok": True, "output": str(out)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/probe")
    async def probe_camera(
        port: str | None = Query(default=None),
        preview_frames: int = Query(default=8, ge=0, le=24),
        x_desk: str | None = Header(default=None),
    ) -> dict[str, Any]:
        require_token(x_desk)
        return await asyncio.to_thread(engine.run_probe_safe, port, preview_frames)

    @app.post("/api/cmd")
    def post_command(payload: CommandPayload, x_desk: str | None = Header(default=None)) -> dict[str, Any]:
        require_token(x_desk)
        data = {k: v for k, v in payload.model_dump().items() if v is not None}
        action = data["cmd"]
        if action in ("halt", "demo", "start", "undo", "shutdown", "snap", "test", "usb", "resume", "disconnect"):
            engine.disabled.set()
        if action not in ("shutdown", "halt", "set_workspace", "set_thresholds"):
            engine.heartbeat = time.monotonic()
        if (engine.get_packet().get("busy") or engine.joining) and action not in ("shutdown", "halt"):
            raise HTTPException(status_code=409, detail="当前正在执行拍摄或传输，请稍候。")
        try:
            engine.q.put_nowait(data)
        except Exception as exc:
            raise HTTPException(status_code=409, detail="引擎指令队列繁忙，请稍候重试。") from exc
        return {"ok": True}

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket, tok: str = Query(default="")):
        if tok != token:
            await websocket.close(code=4403)
            return
        await websocket.accept()
        last_seq = -1
        last_state_json = ""

        async def receiver() -> None:
            while True:
                msg = await websocket.receive_text()
                try:
                    data = json.loads(msg)
                except json.JSONDecodeError:
                    continue
                if data.get("type") == "heartbeat":
                    if data.get("active", True):
                        engine.heartbeat = time.monotonic()
                    else:
                        engine.disabled.set()
                elif data.get("type") == "halt":
                    engine.disabled.set()
                    try:
                        engine.q.put_nowait({"cmd": "halt"})
                    except Exception:
                        pass

        recv_task = asyncio.create_task(receiver())
        try:
            while not engine.done:
                pkt = engine.get_packet()
                if pkt:
                    state_str = json.dumps({"type": "state", "data": pkt}, ensure_ascii=False, allow_nan=False)
                    if state_str != last_state_json:
                        await websocket.send_text(state_str)
                        last_state_json = state_str

                seq, jpg = engine.get_frame_jpg()
                if jpg and seq != last_seq:
                    await websocket.send_bytes(jpg)
                    last_seq = seq

                await asyncio.sleep(0.04)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            recv_task.cancel()

    return app


def generate_token() -> str:
    return secrets.token_urlsafe(24)
