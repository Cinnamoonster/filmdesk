"""Generic libgphoto2 USB camera backend.

Canon EOS 5D Mark II is the V1.0 certified reference camera. Other libgphoto2
cameras are surfaced as experimental so open-source users can probe and test them.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ..config import (
    PUBLIC_CAMERA_FIELDS,
    SUPPORTED_RAW_EXTS,
    WRITABLE_CAMERA_FIELDS,
    CameraProfile,
    lookup_profile,
)
from . import dual
from .base import CameraBackend, CameraDevice, CaptureResult
from .shutter import BracketStep, plan_shutter_brackets


def explain_gp_error(error: Exception) -> str:
    code = getattr(error, "code", None)
    if code in (-53, -110):
        return "相机被占用或忙碌，请关闭「照片」「图像捕捉」、EOS Utility、Capture One 等联机程序。"
    if code == -10:
        return "相机 USB 通信超时（可能是上次会话未正常关闭），请再点一次连接或重新开关机一次。"
    if code in (-52, -7, -34):
        return "USB 连接异常，请检查数据线、开关、电池与自动关机设置。"
    if code == -6:
        return "当前驱动或拍摄模式不支持该操作。"
    return f"相机驱动错误 {code}" if code is not None else "请检查 USB 连接和机身设置。"


def jpeg_dimensions(buf: bytes) -> tuple[int, int]:
    """Read JPEG SOF dimensions without invoking an image decoder."""
    i = 2
    while i + 4 <= len(buf) and buf[i] == 255:
        while i < len(buf) and buf[i] == 255:
            i += 1
        if i + 3 > len(buf) or buf[i] in (0xD9, 0xDA):
            break
        marker = buf[i]
        i += 1
        if marker in (1, *range(0xD0, 0xD9)):
            continue
        n = int.from_bytes(buf[i : i + 2], "big")
        if n < 2 or i + n > len(buf):
            break
        if n >= 8 and 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return (
                int.from_bytes(buf[i + 5 : i + 7], "big"),
                int.from_bytes(buf[i + 3 : i + 5], "big"),
            )
        i += n
    raise ValueError("预览 JPEG 中没有有效的尺寸信息。")


def list_usb_cameras() -> list[CameraDevice]:
    """Enumerate all USB cameras visible to libgphoto2 without opening a session."""
    try:
        import gphoto2 as gp
    except (ImportError, OSError):
        return []
    found = gp.Camera.autodetect()
    entries = list(found.items() if hasattr(found, "items") else found)
    devices: list[CameraDevice] = []
    for model, port in entries:
        if not str(port).startswith("usb:"):
            continue
        prof = lookup_profile(str(model))
        devices.append(CameraDevice(model=str(model), port=str(port), certified=prof.certified))
    # Sort certified cameras first
    devices.sort(key=lambda d: (not d.certified, d.model, d.port))
    return devices


def _release_macos_ptp_for_claim() -> None:
    """Release stateless macOS PTP daemons immediately before USB claim to beat icdd respawn."""
    if sys.platform != "darwin":
        return
    for proc in ("ptpcamerad", "mscamerad-xpc", "PTPCamera"):
        subprocess.run(["pkill", "-9", "-x", proc], capture_output=True)
    time.sleep(0.15)


class GPhotoCamera(CameraBackend):
    """Single-owner serial libgphoto2 USB backend."""

    def __init__(self, dual_timeout: float = 12.0):
        self._gp = None
        self._cam = None
        self._restart_lv = False
        self._model = ""
        self._port = ""
        self._profile: CameraProfile = lookup_profile(None)
        self._dual_timeout = dual_timeout

    @property
    def is_demo(self) -> bool:
        return False

    @property
    def profile(self) -> CameraProfile:
        return self._profile

    def open(self, port: str | None = None) -> None:
        if self._cam is not None:
            raise RuntimeError("本会话已经连接相机。")
        try:
            import gphoto2 as gp
        except (ImportError, OSError) as exc:
            raise RuntimeError("无法加载 python-gphoto2，请确认当前安装包包含 libgphoto2 驱动。") from exc

        self._gp = gp
        try:
            devices = list_usb_cameras()
            if not devices:
                raise RuntimeError("未检测到 USB 相机，请确认已开机、使用数据线直连并退出占用程序。")

            selected: CameraDevice | None = None
            if port:
                selected = next((d for d in devices if d.port == port), None)
                if not selected:
                    raise RuntimeError(f"未在端口 {port} 找到相机。")
            else:
                certified = [d for d in devices if d.certified]
                if len(certified) == 1:
                    selected = certified[0]
                elif len(certified) > 1:
                    raise RuntimeError("检测到多台已认证相机，请在设备列表中明确指定一台。")
                elif len(devices) == 1:
                    selected = devices[0]
                else:
                    raise RuntimeError("检测到多台 USB 相机，请在设备列表中选择要连接的相机。")

            abilities = gp.CameraAbilitiesList()
            abilities.load()
            ports = gp.PortInfoList()
            ports.load()
            ability = abilities.get_abilities(abilities.lookup_model(selected.model))
            port_info = ports.get_info(ports.lookup_path(selected.port))

            last_err: Exception | None = None
            for attempt in range(2):
                if sys.platform == "darwin":
                    _release_macos_ptp_for_claim()
                cam = gp.Camera()
                cam.set_abilities(ability)
                cam.set_port_info(port_info)
                self._cam = cam
                try:
                    cam.init()
                    last_err = None
                    break
                except Exception as init_exc:
                    last_err = init_exc
                    self.close()
                    if getattr(init_exc, "code", None) in (-53, -110, -10) and attempt == 0:
                        time.sleep(0.35)
                        continue
                    raise
            if last_err is not None:
                raise last_err

            self._model = selected.model
            self._port = selected.port
            self._profile = lookup_profile(selected.model)
            self._restart_lv = False
        except Exception as exc:
            self.close()
            if isinstance(exc, RuntimeError) and not hasattr(exc, "code"):
                raise
            raise RuntimeError("连接相机失败。" + explain_gp_error(exc)) from exc

    def _camera(self):
        if self._cam is None:
            raise RuntimeError("请先连接 USB 相机。")
        return self._cam

    def _widget_to_dict(self, widget) -> dict[str, Any]:
        gp = self._gp
        wtype = widget.get_type()
        choices = (
            [str(x) for x in widget.get_choices()]
            if wtype in (gp.GP_WIDGET_RADIO, gp.GP_WIDGET_MENU)
            else []
        )
        return {
            "value": str(widget.get_value()),
            "choices": choices,
            "readonly": bool(widget.get_readonly()),
            "label": str(widget.get_label()),
        }

    def info(self) -> dict[str, Any]:
        cam = self._camera()
        gp = self._gp
        fields: dict[str, Any] = {}
        unavailable: list[str] = []
        try:
            root = cam.get_config()
        except Exception as exc:
            raise RuntimeError("读取相机设置失败。" + explain_gp_error(exc)) from exc

        def visit(widget) -> None:
            if widget.get_type() in (gp.GP_WIDGET_SECTION, gp.GP_WIDGET_WINDOW):
                for i in range(widget.count_children()):
                    visit(widget.get_child(i))
                return
            name = widget.get_name()
            if name in PUBLIC_CAMERA_FIELDS:
                try:
                    fields[name] = self._widget_to_dict(widget)
                except Exception:
                    unavailable.append(name)

        visit(root)
        try:
            version = str(gp.gp_library_version(0)[0])
        except Exception:
            version = ""

        writable = sorted(
            name
            for name in fields
            if name in WRITABLE_CAMERA_FIELDS
            and not fields[name]["readonly"]
            and fields[name]["choices"]
        )
        return {
            "model": self._model or self._profile.model,
            "certified": self._profile.certified,
            "sensor_width_mm": self._profile.sensor_width_mm,
            "fields": fields,
            "unavailable": unavailable,
            "writable": writable,
            "libgphoto2": version,
            "python_gphoto2": str(getattr(gp, "__version__", "")),
        }

    def set_value(self, name: str, value: str) -> str:
        cam = self._camera()
        if name not in WRITABLE_CAMERA_FIELDS:
            raise ValueError("仅允许调节 ISO、快门、白平衡与存储目标。")
        try:
            widget = cam.get_single_config(name)
            field = self._widget_to_dict(widget)
        except Exception as exc:
            raise RuntimeError(f"读取 {name} 失败。" + explain_gp_error(exc)) from exc
        if field["readonly"] or not field["choices"]:
            raise ValueError(f"当前模式下无法设置 {name}，请检查 M 档和机身设置。")
        if not isinstance(value, str) or value not in field["choices"]:
            raise ValueError(f"请从相机实际列出的 {name} 选项中选择。")
        if name == "shutterspeed" and "bulb" in value.casefold():
            raise ValueError("自动翻拍不支持 B 门，请选择限时快门。")
        if name == "capturetarget":
            self._pause_liveview_for_capture()
            self._restart_lv = True
        self._drain_events(60, timeout_ms=15)
        last_exc: Exception | None = None
        actual = ""
        for attempt in range(4):
            try:
                if attempt > 0:
                    widget = cam.get_single_config(name)
                widget.set_value(value)
                cam.set_single_config(name, widget)
                # Canon EOS updates cached widget values via PTP PropValueChanged events
                time.sleep(0.08 + 0.06 * attempt)
                self._drain_events(60, timeout_ms=20)
                actual = str(cam.get_single_config(name).get_value())
                if actual == value:
                    return actual
            except Exception as exc:
                last_exc = exc
                if getattr(exc, "code", None) in (-110, -53, -7) and attempt < 3:
                    time.sleep(0.25 * (attempt + 1))
                    self._drain_events(80, timeout_ms=25)
                    continue
                raise RuntimeError(f"设置或回读 {name} 失败。" + explain_gp_error(exc)) from exc
            time.sleep(0.15 * (attempt + 1))
            self._drain_events(60, timeout_ms=20)
        if last_exc is not None:
            raise RuntimeError(f"设置或回读 {name} 失败。" + explain_gp_error(last_exc)) from last_exc
        raise RuntimeError(f"{name} 回读为 {actual}，请重新读取参数并检查拍摄模式。")

    def preview_jpeg(self) -> bytes:
        cam = self._camera()
        resume, self._restart_lv = self._restart_lv, False
        for attempt in range(3 if resume else 1):
            try:
                frame = cam.capture_preview()
                data = bytes(frame.get_data_and_size())
                if not data.startswith(b"\xff\xd8") or b"\xff\xd9" not in data:
                    raise ValueError("未收到完整的 JPEG 预览。")
                return data
            except Exception as exc:
                if not resume or attempt == 2:
                    raise RuntimeError(
                        "读取实时取景失败，请确认机身已开启静止图像实时显示。" + explain_gp_error(exc)
                    ) from exc
                time.sleep(0.20 * (attempt + 1))
                if attempt == 1:
                    try:
                        vf = cam.get_single_config("viewfinder")
                        if vf.get_type() == self._gp.GP_WIDGET_TOGGLE and not vf.get_readonly():
                            vf.set_value(1)
                            cam.set_single_config("viewfinder", vf)
                    except Exception:
                        pass
        raise RuntimeError("实时取景重试耗尽。")

    def close(self) -> None:
        cam, self._cam = self._cam, None
        self._restart_lv = False
        if cam is not None:
            try:
                cam.exit()
            except Exception:
                pass

    def preflight_capture(self) -> tuple[bool, dict[str, Any]]:
        """Validate camera settings before creating session folders or firing the shutter."""
        fields = self.info()["fields"]

        def current(field_name: str) -> str:
            return fields.get(field_name, {}).get("value", "").strip()

        fmt = current("imageformat") or current("imageformatcf") or current("imagequality")
        is_pair = dual.is_dual_format(fmt)
        if not is_pair and not dual.is_full_raw_only(fmt):
            raise RuntimeError(f"未确认全尺寸 RAW 或 RAW+JPEG（当前：{fmt or '未知'}），请核对机身格式。")
        if is_pair and not dual.is_card_target(current("capturetarget")):
            raise RuntimeError("当前为双格式（RAW+JPEG），请先点「一键切为 Memory card（CF 卡）」再拍摄，或将机身切回纯 RAW。")
        drive = current("drivemode").casefold()
        if any(x in drive for x in ("continuous", "timer", "连拍", "自拍")):
            raise RuntimeError("请先把机身驱动模式改为单张拍摄（Single）。")
        if "bulb" in current("shutterspeed").casefold():
            raise RuntimeError("B 门不适合自动翻拍，请改用限时快门。")
        return is_pair, fields

    def _drain_events(self, limit: int = 120, timeout_ms: int = 15) -> None:
        cam = self._camera()
        gp = self._gp
        if not hasattr(cam, "wait_for_event"):
            return
        timeout_code = getattr(gp, "GP_EVENT_TIMEOUT", 0)
        for _ in range(limit):
            try:
                ev_type, _ = cam.wait_for_event(timeout_ms)
            except Exception:
                break
            if ev_type == timeout_code:
                break

    def _settle_camera(self, delay_s: float = 0.35) -> None:
        """Let DIGIC/CF buffer settle and drain queued EOS PTP events between rapid operations."""
        if delay_s > 0:
            time.sleep(delay_s)
        self._drain_events(120, timeout_ms=25)

    def _pause_liveview_for_capture(self) -> None:
        """Cleanly exit EOS LiveView and drain queued PTP events before capture or target switch."""
        cam = self._camera()
        gp = self._gp
        if not hasattr(cam, "get_single_config") or not hasattr(gp, "GP_WIDGET_TOGGLE"):
            return
        try:
            vf = cam.get_single_config("viewfinder")
            if vf.get_type() == gp.GP_WIDGET_TOGGLE and not vf.get_readonly() and int(vf.get_value()) != 0:
                vf.set_value(0)
                cam.set_single_config("viewfinder", vf)
                time.sleep(0.35)
        except Exception:
            pass
        self._drain_events(120, timeout_ms=20)

    def capture(self, target_stem_path: Path, *, preflight_result: tuple[bool, dict[str, Any]] | None = None) -> CaptureResult:
        cam = self._camera()
        stem = Path(target_stem_path)
        is_pair, _fields = preflight_result if preflight_result is not None else self.preflight_capture()
        self._pause_liveview_for_capture()
        return self._capture_single_ready(cam, stem, is_pair)

    def _capture_single_ready(
        self,
        cam,
        stem: Path,
        is_pair: bool,
        *,
        exposure_sec: float = 0.0,
        on_progress=None,
    ) -> CaptureResult:
        if is_pair:
            self._restart_lv = True
            pair_timeout = max(self._dual_timeout, float(exposure_sec) + 18.0)
            raw_path, jpg_path = dual.capture_pair(
                cam,
                self._gp,
                stem,
                timeout=pair_timeout,
                on_progress=on_progress,
            )
            return CaptureResult(primary_path=raw_path, jpeg_path=jpg_path, is_raw=True)

        # Single full RAW path
        stem.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(stem.parent).free < 100_000_000:
            raise OSError("磁盘可用空间不足 100 MB，停止采集。")
        for ext in SUPPORTED_RAW_EXTS:
            existing = stem.with_suffix(ext)
            if os.path.lexists(existing):
                raise FileExistsError(f"{existing.name} 已存在，本次未触发快门。")

        with tempfile.TemporaryFile(dir=stem.parent):
            pass

        self._restart_lv = True
        self._drain_events(80, timeout_ms=15)
        try:
            if on_progress:
                on_progress("快门曝光中")
            remote = cam.capture(self._gp.GP_CAPTURE_IMAGE)
            if on_progress:
                on_progress(f"回传 RAW ({Path(remote.name).suffix.upper()})")
            obj = cam.file_get(remote.folder, remote.name, self._gp.GP_FILE_TYPE_NORMAL)
            data = bytes(obj.get_data_and_size())
            self._drain_events(60, timeout_ms=15)
        except Exception as exc:
            raise RuntimeError(
                "快门或下载未确认，已停止。请先核对相机和存储卡，切勿直接重复拍摄。" + explain_gp_error(exc)
            ) from exc

        ext = Path(remote.name).suffix.upper()
        if ext not in SUPPORTED_RAW_EXTS:
            ext = self._profile.raw_ext if self._profile.raw_ext in SUPPORTED_RAW_EXTS else ".CR2"
        out = stem.with_suffix(ext)
        valid = dual.validate_file_bytes(ext, data)
        try:
            dual.publish_atomic(out, data, valid)
        except Exception as exc:
            raise RuntimeError(f"已触发一次拍摄，但保存校验异常：{exc}。请核对原片后再继续。") from exc
        return CaptureResult(primary_path=out, jpeg_path=None, is_raw=True)

    def capture_bracket(
        self,
        target_stem_path: Path,
        bracket_count: int = 3,
        step_ev: float = 2.0,
        *,
        preflight_result: tuple[bool, dict[str, Any]] | None = None,
        on_step=None,
    ) -> tuple[CaptureResult, list[dict[str, Any]]]:
        """Execute a stationary software shutter-bracketing sequence (e.g. 0 / -2 / +2 EV).

        LiveView is paused once across the entire bracket to minimize mirror vibration,
        DIGIC/CF buffers are settled and drained between shots so multi-shot RAW+JPEG bursts
        do not wedge EOS PTP, and base shutter speed is ALWAYS restored in a finally block.
        """
        cam = self._camera()
        stem = Path(target_stem_path)
        is_pair, fields = preflight_result if preflight_result is not None else self.preflight_capture()
        shutter_field = fields.get("shutterspeed", {})
        base_shutter = str(shutter_field.get("value", "")).strip()
        choices = list(shutter_field.get("choices") or [])
        steps: list[BracketStep] = plan_shutter_brackets(base_shutter, choices, count=bracket_count, step_ev=step_ev)

        if len(steps) == 1:
            self._pause_liveview_for_capture()
            res = self._capture_single_ready(cam, stem, is_pair, exposure_sec=steps[0].seconds)
            return res, [{**steps[0].to_dict(), "file": res.primary_path.name, "jpeg": res.jpeg_path.name if res.jpeg_path else None}]

        if shutter_field.get("readonly"):
            raise RuntimeError("当前相机模式下快门只读，请切到 M 档后再开启包围曝光。")

        self._pause_liveview_for_capture()
        primary_res: CaptureResult | None = None
        records: list[dict[str, Any]] = []
        saved_paths: list[Path] = []
        current_shutter = base_shutter
        completed_all = False
        try:
            for idx, st in enumerate(steps, 1):
                def _notify_stage(stage_text: str, _i: int = idx, _st: BracketStep = st) -> None:
                    if on_step:
                        try:
                            on_step(_i, len(steps), _st, stage_text)
                        except TypeError:
                            on_step(_i, len(steps), _st)

                if idx > 1:
                    _notify_stage("等待机身缓存写入与事件清空")
                    self._settle_camera(0.38)
                if st.shutter != current_shutter:
                    _notify_stage(f"切换快门至 {st.shutter}s")
                    self.set_value("shutterspeed", st.shutter)
                    current_shutter = st.shutter
                    self._settle_camera(0.24)
                else:
                    _notify_stage(f"准备触发 {st.shutter}s")
                shot_stem = stem.with_name(stem.name + st.suffix) if st.suffix else stem
                try:
                    res = self._capture_single_ready(
                        cam,
                        shot_stem,
                        is_pair,
                        exposure_sec=st.seconds,
                        on_progress=_notify_stage,
                    )
                except TypeError:
                    res = self._capture_single_ready(cam, shot_stem, is_pair)
                saved_paths.append(res.primary_path)
                if res.jpeg_path is not None:
                    saved_paths.append(res.jpeg_path)
                if idx == 1:
                    primary_res = res
                records.append(
                    {
                        **st.to_dict(),
                        "file": res.primary_path.name,
                        "jpeg": res.jpeg_path.name if res.jpeg_path else None,
                    }
                )
            completed_all = True
        except Exception as exc:
            # Preserve any already-downloaded files from this incomplete bracket under incomplete-*
            # so zero captures are lost AND the user can cleanly re-shoot this tile index later.
            stamp = time.strftime("%H%M%S")
            quarantined: list[str] = []
            for p in saved_paths:
                if p.exists():
                    q_path = p.with_name(f"incomplete-{stamp}-{p.name}")
                    try:
                        p.rename(q_path)
                        quarantined.append(q_path.name)
                    except OSError:
                        pass
            if quarantined:
                raise RuntimeError(
                    f"{exc}（前序已收到的 {len(quarantined)} 个包围分片已安全更名为 incomplete-{stamp}-* 留底，重连后可直接重拍本格）"
                ) from exc
            raise
        finally:
            self._restart_lv = True
            if current_shutter != base_shutter:
                try:
                    self._settle_camera(0.25 if completed_all else 0.15)
                    self.set_value("shutterspeed", base_shutter)
                except Exception:
                    pass
        assert primary_res is not None
        return primary_res, records


def run_readonly_probe(port: str | None = None, preview_frames: int = 12) -> dict[str, Any]:
    """Read-only hardware diagnostics. Never fires the shutter."""
    cam = GPhotoCamera()
    report: dict[str, Any] = {"detected_devices": [d.to_dict() for d in list_usb_cameras()]}
    try:
        cam.open(port=port)
        report.update(cam.info())
        if preview_frames > 0:
            first_t = time.monotonic()
            first_buf = cam.preview_jpeg()
            width, height = jpeg_dimensions(first_buf)
            start_t = time.monotonic()
            samples = []
            for _ in range(max(0, preview_frames - 1)):
                frame = cam.preview_jpeg()
                w, h = jpeg_dimensions(frame)
                samples.append({"width": w, "height": h, "bytes": len(frame)})
            elapsed = time.monotonic() - start_t
            report["preview"] = {
                "width": width,
                "height": height,
                "first_frame_ms": round((start_t - first_t) * 1000.0, 1),
                "fps": round(len(samples) / max(elapsed, 1e-6), 2) if samples else 0.0,
                "timed_frames": samples,
            }
        report["ok"] = True
    except Exception as exc:
        report["ok"] = False
        report["error"] = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else explain_gp_error(exc)
    finally:
        cam.close()
    return report
