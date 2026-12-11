"""Generic libgphoto2 USB camera backend.

Canon EOS 5D Mark II is the V1.0 certified reference camera. Other libgphoto2
cameras are surfaced as experimental so open-source users can probe and test them.
"""
from __future__ import annotations

from collections import deque
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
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


def _reset_canon_usb_port_macos(vid: int = 0x04A9, pid: int = 0x3199) -> bool:
    """Unstall wedged USB bulk endpoints (DATA0/DATA1 toggle mismatch on USB hubs) via libusb."""
    if sys.platform != "darwin":
        return False
    import ctypes
    import glob

    _release_macos_ptp_for_claim()
    pkg_dir = Path(__file__).resolve().parents[3]
    candidates = [
        *glob.glob(str(pkg_dir / ".venv/lib/python*/site-packages/gphoto2/lib*/*usb-1.0*.dylib")),
        "/opt/homebrew/lib/libusb-1.0.dylib",
        "/usr/local/lib/libusb-1.0.dylib",
    ]
    dylib = next((p for p in candidates if os.path.exists(p)), None)
    if not dylib:
        return False
    try:
        lu = ctypes.CDLL(dylib)
        ctx = ctypes.c_void_p()
        if lu.libusb_init(ctypes.byref(ctx)) != 0:
            return False
        try:
            lu.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
            lu.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
            dh = lu.libusb_open_device_with_vid_pid(ctx, vid, pid)
            if not dh:
                return False
            handle = ctypes.c_void_p(dh)
            try:
                lu.libusb_claim_interface(handle, 0)
                lu.libusb_clear_halt(handle, 0x02)
                lu.libusb_clear_halt(handle, 0x81)
                lu.libusb_reset_device(handle)
                lu.libusb_release_interface(handle, 0)
            finally:
                lu.libusb_close(handle)
        finally:
            lu.libusb_exit(ctx)
        time.sleep(0.55)
        _release_macos_ptp_for_claim()
        return True
    except Exception:
        return False


class GPhotoCamera(CameraBackend):
    """Single-owner serial libgphoto2 USB backend."""

    def __init__(self, dual_timeout: float = 12.0):
        self._gp = None
        self._cam = None
        self._restart_lv = False
        self._lv_active = False
        self._lv_frames = 0
        self._gp_logs: deque[str] = deque(maxlen=40)
        self._gp_log_handle: Any = None
        self._model = ""
        self._port = ""
        self._ability: Any = None
        self._port_info: Any = None
        self._cf_baseline_ready = False
        self._known_cf_stems: set[tuple[str, str]] = set()
        self._profile: CameraProfile = lookup_profile(None)
        self._dual_timeout = dual_timeout

    def _on_gp_log(self, _level: int, domain: str, message: str, *_extra: Any) -> None:
        text = str(message or "").strip()
        if not text:
            return
        dom = str(domain or "gp").strip()
        line = f"{dom}: {text}"
        if not self._gp_logs or self._gp_logs[-1] != line:
            self._gp_logs.append(line)

    def _attach_gp_logger(self) -> None:
        gp = self._gp
        if gp is None or self._gp_log_handle is not None:
            return
        add_fn = getattr(gp, "gp_log_add_func", None)
        lvl = getattr(gp, "GP_LOG_VERBOSE", getattr(gp, "GP_LOG_ERROR", 0))
        if callable(add_fn):
            try:
                self._gp_log_handle = add_fn(lvl, self._on_gp_log)
            except Exception:
                self._gp_log_handle = None

    def clear_gp_logs(self) -> None:
        self._gp_logs.clear()

    def recent_gp_logs(self, limit: int = 5) -> list[str]:
        items = list(self._gp_logs)
        return items[-limit:] if limit > 0 else items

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
        self._attach_gp_logger()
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
            for attempt in range(3):
                if sys.platform == "darwin":
                    _release_macos_ptp_for_claim()
                if attempt > 0:
                    ports = gp.PortInfoList()
                    ports.load()
                    fresh_devices = list_usb_cameras()
                    match_dev = next((d for d in fresh_devices if d.model == selected.model), selected)
                    selected = match_dev
                    port_info = ports.get_info(ports.lookup_path(selected.port))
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
                    err_code = getattr(init_exc, "code", None)
                    if err_code in (-10, -7, -52, -34) and attempt < 2 and sys.platform == "darwin":
                        _reset_canon_usb_port_macos()
                        continue
                    if err_code in (-53, -110) and attempt < 2:
                        time.sleep(0.35)
                        continue
                    raise
            if last_err is not None:
                raise last_err

            self._model = selected.model
            self._port = selected.port
            self._ability = ability
            self._port_info = port_info
            self._cf_baseline_ready = False
            self._known_cf_stems.clear()
            self._profile = lookup_profile(selected.model)
            self._restart_lv = False
            self._lv_active = False
            self._lv_frames = 0
            self.clear_gp_logs()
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

    def set_value(self, name: str, value: str, *, fast: bool = False) -> str:
        cam = self._camera()
        if fast and name == "shutterspeed":
            self._set_shutter_fast(value)
            return value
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

    def _set_shutter_fast(self, value: str) -> None:
        """Low-overhead shutter switch for multi-shot bracketing (avoids triple widget roundtrips)."""
        cam = self._camera()
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                widget = cam.get_single_config("shutterspeed")
                widget.set_value(value)
                cam.set_single_config("shutterspeed", widget)
                time.sleep(0.12 + 0.06 * attempt)
                self._drain_events(20, timeout_ms=10)
                return
            except Exception as exc:
                last_exc = exc
                if getattr(exc, "code", None) in (-110, -53, -7) and attempt < 2:
                    time.sleep(0.25 * (attempt + 1))
                    self._drain_events(30, timeout_ms=15)
                    continue
                raise RuntimeError(f"切换包围快门 {value} 失败。" + explain_gp_error(exc)) from exc
        if last_exc is not None:
            raise RuntimeError(f"切换包围快门 {value} 失败。" + explain_gp_error(last_exc)) from last_exc

    def preview_jpeg(self) -> bytes:
        cam = self._camera()
        resume, self._restart_lv = self._restart_lv, False
        for attempt in range(3 if resume else 1):
            try:
                frame = cam.capture_preview()
                data = bytes(frame.get_data_and_size())
                if not data.startswith(b"\xff\xd8") or b"\xff\xd9" not in data:
                    raise ValueError("未收到完整的 JPEG 预览。")
                self._lv_active = True
                self._lv_frames += 1
                return data
            except Exception as exc:
                if not resume or attempt == 2:
                    raise RuntimeError(
                        "读取实时取景失败，请确认机身已开启静止图像实时显示。" + explain_gp_error(exc)
                    ) from exc
                time.sleep(0.20 * (attempt + 1))
                self._drain_events(30, timeout_ms=10)
                if attempt == 1:
                    try:
                        vf = cam.get_single_config("viewfinder")
                        if vf.get_type() == self._gp.GP_WIDGET_TOGGLE and not vf.get_readonly():
                            vf.set_value(1)
                            cam.set_single_config("viewfinder", vf)
                            time.sleep(0.08)
                            self._drain_events(20, timeout_ms=10)
                    except Exception:
                        pass
        raise RuntimeError("实时取景重试耗尽。")

    def close(self) -> None:
        cam, self._cam = self._cam, None
        self._restart_lv = False
        self._lv_active = False
        self._lv_frames = 0
        self._cf_baseline_ready = False
        self._known_cf_stems.clear()
        self._gp_log_handle = None
        if cam is not None:
            try:
                cam.exit()
            except Exception:
                pass

    @staticmethod
    def validate_capture_fields(fields: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Validate capture readiness from an existing camera fields dict (zero USB traffic)."""
        def current(field_name: str) -> str:
            return str(fields.get(field_name, {}).get("value", "")).strip()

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

    def preflight_capture(self, *, cached_fields: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
        """Pause active LiveView once and validate camera settings before capture."""
        if self._lv_active:
            self._restart_lv = True
            self._pause_liveview_for_capture()
        if cached_fields:
            return self.validate_capture_fields(cached_fields)
        self._drain_events(40, timeout_ms=10)
        fields = self.info()["fields"]
        return self.validate_capture_fields(fields)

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

    def _pause_liveview_for_capture(self, *, force_toggle: bool = False) -> None:
        """Cleanly exit EOS LiveView, drop physical mirror once, and drain queued PTP events.

        Hardware-verified on Canon EOS 5D Mark II:
        - LiveView ON sets 'output' (EVFOutputDevice) != 'Off' and 'viewfinder' = 1.
        - Setting 'viewfinder' = 0 immediately sets 'output' = 'Off' and drops the physical mirror,
          even though 'viewfinder' may still read 1 briefly. NEVER set 'viewfinder' = 1 on EOS here,
          as kicking the mirror up right before dropping it wedges DIGIC 4!
        """
        cam = self._camera()
        gp = self._gp
        need_drop = self._lv_active or force_toggle
        if not need_drop:
            return
        self._drain_events(30, timeout_ms=10)
        if not hasattr(cam, "get_single_config") or not hasattr(gp, "GP_WIDGET_TOGGLE"):
            self._lv_active = False
            return

        has_output_widget = False
        output_is_off = False
        try:
            out_w = cam.get_single_config("output")
            has_output_widget = True
            output_is_off = str(out_w.get_value()).strip().casefold() == "off"
        except Exception:
            has_output_widget = False

        if has_output_widget and output_is_off and not force_toggle:
            self._lv_active = False
            self._drain_events(25, timeout_ms=10)
            return

        dropped = False
        for attempt in range(4):
            try:
                vf = cam.get_single_config("viewfinder")
                if vf.get_type() != gp.GP_WIDGET_TOGGLE or vf.get_readonly():
                    break
                cur_val = int(vf.get_value())
                if cur_val == 0 and has_output_widget and not output_is_off:
                    out_w = cam.get_single_config("output")
                    out_w.set_value("Off")
                    cam.set_single_config("output", out_w)
                    dropped = True
                    break
                if cur_val == 0 and not has_output_widget and need_drop:
                    try:
                        vf.set_value(1)
                        cam.set_single_config("viewfinder", vf)
                        vf = cam.get_single_config("viewfinder")
                    except Exception:
                        pass
                if cur_val != 0 or not has_output_widget:
                    vf.set_value(0)
                    cam.set_single_config("viewfinder", vf)
                    dropped = True
                break
            except Exception as exc:
                if getattr(exc, "code", None) in (-110, -7, -53) and attempt < 3:
                    time.sleep(0.20 * (attempt + 1))
                    self._drain_events(30, timeout_ms=12)
                    continue
                break

        if dropped or need_drop:
            time.sleep(0.52)
        self._drain_events(40, timeout_ms=12)
        self._lv_active = False

    def _recover_prerelease_mirror(self) -> None:
        """Force mirror-down + settle when Canon EOS firmware rejected 0x910f pre-release."""
        self._pause_liveview_for_capture(force_toggle=True)
        self._settle_camera(0.35)

    @staticmethod
    def _gp_list_names(clist: Any) -> list[str]:
        if hasattr(clist, "keys"):
            return [str(k) for k in clist.keys()]
        return [str(x[0] if isinstance(x, tuple) else x) for x in clist]

    def _scan_dcim_files(self, cam=None) -> dict[tuple[str, str], dict[str, str]]:
        """Return {(dcim_folder, stem_upper): {ext_upper: actual_filename}} across CF/SD storage."""
        c = cam if cam is not None else self._camera()
        if not hasattr(c, "folder_list_folders") or not hasattr(c, "folder_list_files"):
            return {}
        result: dict[tuple[str, str], dict[str, str]] = {}
        try:
            stores = self._gp_list_names(c.folder_list_folders("/"))
        except Exception:
            return {}
        for st in stores:
            dcim_root = f"/{st.strip('/')}/DCIM"
            try:
                subdirs = self._gp_list_names(c.folder_list_folders(dcim_root))
            except Exception:
                continue
            for sub in subdirs:
                if sub.startswith("."):
                    continue
                folder = f"{dcim_root}/{sub.strip('/')}"
                try:
                    fnames = self._gp_list_names(c.folder_list_files(folder))
                except Exception:
                    continue
                for fn in fnames:
                    ext = Path(fn).suffix.upper()
                    if ext == ".JPEG":
                        ext = ".JPG"
                    if ext in SUPPORTED_RAW_EXTS or ext == ".JPG":
                        stem_up = Path(fn).stem.upper()
                        result.setdefault((folder, stem_up), {})[ext] = fn
        return result

    def _ensure_cf_baseline(self) -> None:
        """Lazily snapshot existing CF card stems once while camera is idle before first capture."""
        if self._cf_baseline_ready:
            return
        cam = self._camera()
        if hasattr(cam, "folder_list_folders") and hasattr(cam, "folder_list_files"):
            dcim = self._scan_dcim_files(cam)
            self._known_cf_stems = set(dcim.keys())
        self._cf_baseline_ready = True

    def _record_cf_pair(self, folder: str, raw_name: str, jpg_name: str) -> None:
        self._known_cf_stems.add((str(folder), Path(raw_name).stem.upper()))
        self._known_cf_stems.add((str(folder), Path(jpg_name).stem.upper()))

    def _reopen_usb_session(self):
        """Reset wedged PTP/USB bulk pipe and re-initialize the exact same camera session."""
        gp = self._gp
        old_cam, self._cam = self._cam, None
        self._lv_active = False
        if old_cam is not None:
            try:
                old_cam.exit()
            except Exception:
                pass
        time.sleep(0.30)
        if gp is None:
            raise RuntimeError("libgphoto2 未初始化。")
        # Support unit-test injected fake device when _ability is None
        if self._ability is None or self._port_info is None:
            if old_cam is not None and hasattr(old_cam, "reopen"):
                old_cam.reopen()
                self._cam = old_cam
                return old_cam
            raise RuntimeError("USB 会话无法自动重连，请重新点击连接相机。")
        last_exc: Exception | None = None
        for attempt in range(2):
            if sys.platform == "darwin":
                _reset_canon_usb_port_macos()
            ports = gp.PortInfoList()
            ports.load()
            fresh_devices = list_usb_cameras()
            match_dev = next((d for d in fresh_devices if d.model == self._model), None)
            if match_dev is not None:
                self._port = match_dev.port
            idx = ports.lookup_path(self._port) if self._port else -1
            pinfo = ports.get_info(idx) if idx >= 0 else self._port_info
            cam = gp.Camera()
            cam.set_abilities(self._ability)
            cam.set_port_info(pinfo)
            try:
                cam.init()
                self._cam = cam
                self._port_info = pinfo
                self._drain_events(30, timeout_ms=10)
                return cam
            except Exception as exc:
                last_exc = exc
                try:
                    cam.exit()
                except Exception:
                    pass
                time.sleep(0.40 * (attempt + 1))
        raise RuntimeError("USB 超时后自动重连相机失败。" + (explain_gp_error(last_exc) if last_exc else ""))

    def _recover_post_trigger_from_cf(self, exposure_sec: float = 0.0):
        """After a 0x9116 post-trigger USB timeout, reconnect USB and locate the new CF card pair."""
        time.sleep(max(0.55, float(exposure_sec) * 0.5 + 0.45))
        cam = self._reopen_usb_session()
        dcim = self._scan_dcim_files(cam)
        new_keys = sorted(k for k in dcim.keys() if k not in self._known_cf_stems)
        if not new_keys:
            raise dual.PreReleaseConfirmedError(
                "USB 事件读取超时，已自动重连相机并核实 CF 卡未写入新照片（未产生落卡曝光），可直接重拍本格。"
            )
        if len(new_keys) > 1:
            # Ambiguous multiple new files on CF card: update baseline and ask user to inspect
            self._known_cf_stems.update(new_keys)
            raise RuntimeError(
                f"USB 超时重连后在 CF 卡发现 {len(new_keys)} 组新增文件（{new_keys[-1][1]} 等），为安全起见未自动覆盖，请核对。"
            )
        folder, stem_up = new_keys[0]
        exts = dcim[(folder, stem_up)]
        raw_name = next((fn for ext, fn in exts.items() if ext in SUPPORTED_RAW_EXTS), None)
        jpg_name = exts.get(".JPG")
        if not raw_name or not jpg_name:
            raise RuntimeError(
                f"USB 超时重连后 CF 卡新增 {folder}/{stem_up} 文件不完整（仅见 {list(exts.values())}），请核对存储卡。"
            )
        return (
            cam,
            SimpleNamespace(folder=folder, name=raw_name),
            SimpleNamespace(folder=folder, name=jpg_name),
        )

    def capture(
        self,
        target_stem_path: Path,
        *,
        preflight_result: tuple[bool, dict[str, Any]] | None = None,
        defer_raw: bool = False,
    ) -> CaptureResult:
        cam = self._camera()
        stem = Path(target_stem_path)
        is_pair, fields = preflight_result if preflight_result is not None else self.preflight_capture()
        self._pause_liveview_for_capture()
        if is_pair and self._ability is None:
            self._ensure_cf_baseline()
        shutter_str = str(fields.get("shutterspeed", {}).get("value", "")).strip() if fields else ""
        from .shutter import parse_shutter_seconds
        exp_sec = parse_shutter_seconds(shutter_str) or 0.0
        return self._capture_single_ready(
            cam,
            stem,
            is_pair,
            exposure_sec=exp_sec,
            download_raw=not (is_pair and defer_raw),
            download_jpeg=True,
        )

    def _capture_single_ready(
        self,
        cam,
        stem: Path,
        is_pair: bool,
        *,
        exposure_sec: float = 0.0,
        download_raw: bool = True,
        download_jpeg: bool = True,
        on_progress=None,
    ) -> CaptureResult:
        if is_pair:
            self._restart_lv = True
            pair_timeout = max(min(self._dual_timeout, 8.0), float(exposure_sec) + 8.0)
            info = dual.capture_pair_ex(
                self._camera(),
                self._gp,
                stem,
                timeout=pair_timeout,
                on_progress=on_progress,
                exposure_sec=exposure_sec,
                download_raw=download_raw,
                download_jpeg=download_jpeg,
                gp_log_clear=self.clear_gp_logs,
                gp_log_getter=self.recent_gp_logs,
                on_prerelease_recover=self._recover_prerelease_mirror,
                on_post_trigger_usb_recover=self._recover_post_trigger_from_cf if self._cf_baseline_ready else None,
                on_cf_confirmed=self._record_cf_pair,
            )
            return CaptureResult(
                primary_path=Path(info["raw_path"]),
                jpeg_path=Path(info["jpg_path"]) if info["jpg_path"] is not None else None,
                is_raw=True,
                raw_pending=bool(info["raw_pending"]),
                remote_folder=str(info["remote_folder"]),
                remote_raw=str(info["remote_raw"]),
                remote_jpeg=str(info["remote_jpeg"]),
            )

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
        self._drain_events(200, timeout_ms=15)
        prerelease_rejected = False
        try:
            if on_progress:
                on_progress("快门曝光中")
            self.clear_gp_logs()
            try:
                remote = cam.capture(self._gp.GP_CAPTURE_IMAGE)
            except Exception as cap_exc:
                c_logs = self.recent_gp_logs()
                if dual.is_prerelease_mirror_or_busy(cap_exc, c_logs):
                    if on_progress:
                        on_progress("等待反光板复位后触发快门")
                    self._recover_prerelease_mirror()
                    self.clear_gp_logs()
                    try:
                        remote = cam.capture(self._gp.GP_CAPTURE_IMAGE)
                    except Exception as retry_exc:
                        prerelease_rejected = dual.is_prerelease_mirror_or_busy(retry_exc, self.recent_gp_logs())
                        raise
                else:
                    prerelease_rejected = any("failed to release" in line.casefold() for line in c_logs)
                    raise
            if on_progress:
                on_progress(f"回传 RAW ({Path(remote.name).suffix.upper()})")
            obj = cam.file_get(remote.folder, remote.name, self._gp.GP_FILE_TYPE_NORMAL)
            data = bytes(obj.get_data_and_size())
            self._drain_events(60, timeout_ms=15)
        except Exception as exc:
            log_hint = dual._classify_gp_capture_logs(self.recent_gp_logs())
            if prerelease_rejected:
                raise RuntimeError(
                    f"机身在快门释放前拒绝了本次拍摄（未产生曝光）。{explain_gp_error(exc)}{log_hint}"
                ) from exc
            raise RuntimeError(
                "快门或下载未确认，已停止。请先核对相机和存储卡，切勿直接重复拍摄。"
                + explain_gp_error(exc)
                + log_hint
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
        defer_raw: bool = False,
        on_step=None,
    ) -> tuple[CaptureResult, list[dict[str, Any]]]:
        """Execute a stationary software shutter-bracketing sequence (e.g. 0 / -2 / +2 EV).

        When defer_raw=True in RAW+JPG mode, only the 0 EV preview JPG (~3 MB) is downloaded
        live; all 3 CR2 files remain safely on the CF card and their exact DCIM coordinates
        are recorded for end-of-session batch download (reducing live USB traffic by ~25x).
        """
        cam = self._camera()
        stem = Path(target_stem_path)
        is_pair, fields = preflight_result if preflight_result is not None else self.preflight_capture()
        shutter_field = fields.get("shutterspeed", {})
        base_shutter = str(shutter_field.get("value", "")).strip()
        choices = list(shutter_field.get("choices") or [])
        steps: list[BracketStep] = plan_shutter_brackets(base_shutter, choices, count=bracket_count, step_ev=step_ev)
        use_defer = bool(is_pair and defer_raw)

        self._pause_liveview_for_capture()
        if is_pair and self._ability is None:
            self._ensure_cf_baseline()

        if len(steps) == 1:
            res = self._capture_single_ready(
                self._camera(),
                stem,
                is_pair,
                exposure_sec=steps[0].seconds,
                download_raw=not use_defer,
                download_jpeg=True,
            )
            rec_item: dict[str, Any] = {
                **steps[0].to_dict(),
                "file": res.primary_path.name,
                "jpeg": res.jpeg_path.name if res.jpeg_path else None,
            }
            if res.raw_pending:
                rec_item.update(
                    {
                        "raw_pending": True,
                        "remote_folder": res.remote_folder,
                        "remote_raw": res.remote_raw,
                        "remote_jpeg": res.remote_jpeg,
                    }
                )
            return res, [rec_item]

        if shutter_field.get("readonly"):
            raise RuntimeError("当前相机模式下快门只读，请切到 M 档后再开启包围曝光。")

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
                    _notify_stage("等待 CF 卡原片落盘")
                    self._settle_camera(1.15 if use_defer else 0.38)
                if st.shutter != current_shutter:
                    _notify_stage(f"切换快门至 {st.shutter}s")
                    try:
                        self.set_value("shutterspeed", st.shutter, fast=True)
                    except TypeError:
                        self.set_value("shutterspeed", st.shutter)
                    current_shutter = st.shutter
                    self._settle_camera(0.18)
                else:
                    _notify_stage(f"准备触发 {st.shutter}s")
                shot_stem = stem.with_name(stem.name + st.suffix) if st.suffix else stem
                # In deferred RAW mode: Shot 1 (0 EV) downloads ONLY its JPG for live QA/anchoring;
                # Shots 2..N (-2 EV / +2 EV) download 0 bytes over USB (confirmed straight on CF card!).
                dl_raw = not use_defer
                dl_jpg = True if not use_defer else (idx == 1)
                try:
                    res = self._capture_single_ready(
                        self._camera(),
                        shot_stem,
                        is_pair,
                        exposure_sec=st.seconds,
                        download_raw=dl_raw,
                        download_jpeg=dl_jpg,
                        on_progress=_notify_stage,
                    )
                except TypeError:
                    res = self._capture_single_ready(self._camera(), shot_stem, is_pair)
                if not res.raw_pending and res.primary_path.exists():
                    saved_paths.append(res.primary_path)
                if res.jpeg_path is not None and res.jpeg_path.exists():
                    saved_paths.append(res.jpeg_path)
                if idx == 1:
                    primary_res = res
                rec_entry: dict[str, Any] = {
                    **st.to_dict(),
                    "file": res.primary_path.name,
                    "jpeg": res.jpeg_path.name if res.jpeg_path else None,
                }
                if res.raw_pending:
                    rec_entry.update(
                        {
                            "raw_pending": True,
                            "remote_folder": res.remote_folder,
                            "remote_raw": res.remote_raw,
                            "remote_jpeg": res.remote_jpeg,
                        }
                    )
                records.append(rec_entry)
            completed_all = True
        except Exception as exc:
            # Preserve any already-downloaded files from this incomplete bracket under incomplete-*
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
                    f"{exc}（前序已收到的 {len(quarantined)} 个本地文件已安全更名为 incomplete-{stamp}-* 留底，可直接重拍本格）"
                ) from exc
            raise
        finally:
            self._restart_lv = True
            if current_shutter != base_shutter:
                try:
                    self._settle_camera((0.95 if use_defer else 0.30) if completed_all else 0.35)
                    try:
                        self.set_value("shutterspeed", base_shutter, fast=True)
                    except TypeError:
                        self.set_value("shutterspeed", base_shutter)
                except Exception:
                    pass
        assert primary_res is not None
        return primary_res, records

    def download_deferred_raws(
        self,
        pending_items: list[dict[str, str]],
        out_dir: Path,
        *,
        on_progress=None,
    ) -> list[str]:
        """Batch-download deferred CR2/RAW files from CF card while LiveView is completely off."""
        if not pending_items:
            return []
        self._camera()
        self._pause_liveview_for_capture()
        self._restart_lv = True
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[str] = []
        total = len(pending_items)
        for idx, item in enumerate(pending_items, 1):
            local_name = str(item["local_file"])
            remote_folder = str(item["remote_folder"])
            remote_raw = str(item["remote_raw"])
            dst = out_dir / local_name
            if dst.is_file():
                downloaded.append(local_name)
                continue
            if shutil.disk_usage(out_dir).free < 100_000_000:
                raise OSError("磁盘可用空间不足 100 MB，已暂停批量回传。")
            if on_progress:
                on_progress(f"正在从相机 CF 卡批量回传 CR2 原片 ({idx}/{total})：{remote_raw} → {local_name}…")
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    dual.download_remote_file(self._camera(), self._gp, remote_folder, remote_raw, dst)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if getattr(exc, "code", None) in (-7, -10, -34, -52, -110) and attempt < 2:
                        try:
                            self._reopen_usb_session()
                        except Exception:
                            time.sleep(0.5 * (attempt + 1))
                        continue
                    raise RuntimeError(
                        f"回传 {remote_raw} → {local_name} 失败（已完成 {len(downloaded)}/{total}）："
                        + explain_gp_error(exc)
                    ) from exc
            if last_err is not None:
                raise RuntimeError(f"回传 {remote_raw} 失败：{explain_gp_error(last_err)}") from last_err
            downloaded.append(local_name)
            if idx % 4 == 0:
                self._drain_events(20, timeout_ms=10)
        self._drain_events(30, timeout_ms=10)
        return downloaded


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
