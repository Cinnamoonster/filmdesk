"""Tests for single-shutter RAW+JPEG pairing, safety rejections, and post-shot JPEG QA."""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2 as cv
import pytest

from filmdesk_engine.camera import dual
from filmdesk_engine.camera.demo import DemoCamera
from filmdesk_engine.camera.gphoto import GPhotoCamera
from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.vision import analyze_jpeg

GP = NS(GP_CAPTURE_IMAGE=1, GP_FILE_TYPE_NORMAL=1, GP_EVENT_FILE_ADDED=2)
SYNTH_CR2 = b"II*\x00\x10\x00\x00\x00CR\x02\x00\x20\x00\x00\x00" + b"0" * 1_048_576


def _pack(frame) -> bytes:
    return cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class FakeGPhotoDevice:
    def __init__(self, first_ext: str = ".JPG", missing_second: bool = False):
        self.first_ext = first_ext
        self.missing_second = missing_second
        self.shutter_count = 0
        self.demo = DemoCamera()
        self.events = []

    def capture(self, _request):
        self.shutter_count += 1
        base = f"IMG_{self.shutter_count:04d}"

        def fp(name: str):
            return NS(folder="/store/DCIM/100CANON", name=name)

        first = fp(base + self.first_ext)
        other = ".CR2" if self.first_ext == ".JPG" else ".JPG"
        self.events = [(0, None), (3, None), (2, fp("IMG_9999" + other)), (2, first)]
        if not self.missing_second:
            self.events.append((2, fp(base + other)))
        return first

    def wait_for_event(self, _delay_ms: int):
        return self.events.pop(0) if self.events else (0, None)

    def file_get(self, _folder: str, name: str, _typ: int):
        assert "9999" not in name
        data = SYNTH_CR2 if name.endswith(".CR2") else _pack(self.demo.frame_bgr())
        return NS(get_data_and_size=lambda: data)

    def capture_preview(self):
        return NS(get_data_and_size=lambda: _pack(self.demo.frame_bgr()))

    def exit(self):
        pass


def _attach_fake_usb(fake: FakeGPhotoDevice, target: str = "Memory card", fmt: str = "RAW + Large Normal JPEG") -> GPhotoCamera:
    usb = GPhotoCamera(dual_timeout=0.05)
    usb._cam = fake
    usb._gp = GP
    usb.info = lambda: {
        "model": "Canon EOS 5D Mark II",
        "certified": True,
        "sensor_width_mm": 36.0,
        "fields": {
            "imageformat": {"value": fmt},
            "capturetarget": {"value": target},
            "drivemode": {"value": "Single"},
            "shutterspeed": {"value": "1/4"},
        },
        "writable": [],
        "unavailable": [],
    }
    return usb


def test_dual_format_detection():
    # Legacy libgphoto2 labels
    assert dual.is_dual_format("Small Normal JPEG+RAW")
    assert dual.is_dual_format("RAW + Large Normal JPEG")
    # Real Canon EOS 5D Mark II libgphoto2 2.5.34 labels
    for ok_fmt in ("RAW + L", "RAW + cL", "RAW + M", "RAW + cM", "RAW + S", "RAW + cS"):
        assert dual.is_dual_format(ok_fmt), ok_fmt
    # Must reject single formats and reduced RAW variants
    for bad_fmt in (
        "sRAW1 + Large Fine JPEG",
        "sRAW + JPEG",
        "mRAW + L",
        "mRAW + cL",
        "sRAW + L",
        "sRAW + cS",
        "RAW",
        "mRAW",
        "sRAW",
        "L",
        "cL",
        "JPEG",
    ):
        assert not dual.is_dual_format(bad_fmt), bad_fmt


def test_dual_capture_both_orders_timeout_ram_block_and_post_qa(tmp_path: Path):
    # Both arrival orders (.JPG first, .CR2 first)
    for first_ext in (".JPG", ".CR2"):
        stem = tmp_path / f"qa_{first_ext[1:]}"
        fake = FakeGPhotoDevice(first_ext=first_ext)
        fake.demo.holes = True
        usb = _attach_fake_usb(fake)
        res = usb.capture(stem)
        assert fake.shutter_count == 1
        assert res.primary_path.read_bytes() == SYNTH_CR2
        assert res.jpeg_path is not None and res.jpeg_path.is_file()

        qa = analyze_jpeg(res.jpeg_path)
        assert qa["perfs"] is not None and abs(qa["perfs"]["mag"] - 2.0) < 0.01

        # Reject clobbering existing files without firing shutter
        with pytest.raises(FileExistsError):
            usb.capture(stem)
        assert fake.shutter_count == 1

        # Missing companion file must keep first file, raise, and never retry shutter
        failing = FakeGPhotoDevice(first_ext=first_ext, missing_second=True)
        part_stem = tmp_path / f"partial_{first_ext[1:]}"
        with pytest.raises(RuntimeError):
            dual.capture_pair(failing, GP, part_stem, timeout=0.02)
        assert failing.shutter_count == 1
        assert part_stem.with_suffix(first_ext).is_file()

    # Block dual capture to Internal RAM
    ram_fake = FakeGPhotoDevice()
    with pytest.raises(RuntimeError):
        _attach_fake_usb(ram_fake, target="Internal RAM").capture(tmp_path / "ram_test")
    assert ram_fake.shutter_count == 0

    # Pure RAW works
    raw_fake = FakeGPhotoDevice(first_ext=".CR2")
    raw_res = _attach_fake_usb(raw_fake, fmt="RAW").capture(tmp_path / "pure_raw")
    assert raw_fake.shutter_count == 1
    assert raw_res.primary_path.read_bytes() == SYNTH_CR2
    assert raw_res.jpeg_path is None

    # Full Engine integration with immediate CR2+JPG mode, post-shot JPEG displacement check & undo
    eng = FilmDeskEngine(workspace=tmp_path / "runs")
    eng.handle_command({"cmd": "set_defer_raw", "enabled": False})
    sim = FakeGPhotoDevice()
    eng.mode = "usb"
    eng.cam = _attach_fake_usb(sim)
    eng.meta = eng.cam.info()
    eng.reset_session("135", 18.0, 4.75, 1.2)
    eng.heartbeat = time.monotonic()

    eng.handle_command({"cmd": "snap"})
    eng.step()
    assert eng.jpeg is not None and eng.jpeg["file"] == "tile_001.JPG"

    sim.demo.x = 10.0
    eng.handle_command({"cmd": "snap", "force": True})
    eng.step()
    assert eng.jpeg is not None and eng.jpeg["view_delta_mm"] is not None
    assert abs(eng.jpeg["view_delta_mm"][0] - 10.0) < 0.08
    assert sim.shutter_count == 2
    json.dumps(eng.get_packet(), allow_nan=False)

    eng.handle_command({"cmd": "undo"})
    assert not (eng.out / "tile_002.CR2").exists()
    assert not (eng.out / "tile_002.JPG").exists()
    assert len(list(eng.out.glob("retake-*"))) == 3


class _FakeToggleWidget:
    """Mimics libgphoto2 GP_WIDGET_TOGGLE where set_value only marks changed when value differs."""

    def __init__(self, val: int):
        self._initial = int(val)
        self._val = int(val)
        self.changed = False

    def get_type(self):
        return 3  # GP_WIDGET_TOGGLE

    def get_readonly(self):
        return False

    def get_value(self):
        return self._val

    def set_value(self, v: int):
        v = int(v)
        if v != self._initial:
            self.changed = True
        self._val = v


class FakeEOS5D2QuirkDevice(FakeGPhotoDevice):
    """Models Canon 5D2 + libgphoto2 2.5.34: capture_preview raises mirror without updating viewfinder=0->1."""

    def __init__(self, *, log_sink=None, fail_mode: str | None = None):
        super().__init__(first_ext=".CR2")
        self.physical_mirror_up = False
        self.cached_vf_val = 0
        self.capture_attempts = 0
        self.drain_calls = 0
        self.log_sink = log_sink
        self.fail_mode = fail_mode

    def capture_preview(self):
        # EOS capture_preview flips EVFOutputDevice directly without changing cached viewfinder widget!
        self.physical_mirror_up = True
        self.events.append((4, "OLCInfoChanged"))
        return super().capture_preview()

    def wait_for_event(self, delay_ms: int):
        self.drain_calls += 1
        return super().wait_for_event(delay_ms)

    def get_single_config(self, name: str):
        assert name == "viewfinder"
        return _FakeToggleWidget(self.cached_vf_val)

    def set_single_config(self, name: str, widget: _FakeToggleWidget):
        assert name == "viewfinder"
        # libgphoto2 ignores unchanged widgets!
        if not widget.changed:
            return
        self.cached_vf_val = widget.get_value()
        self.physical_mirror_up = bool(self.cached_vf_val)

    def capture(self, req):
        self.capture_attempts += 1
        if self.fail_mode == "usb_io":
            if self.log_sink:
                self.log_sink(0, "libusb1", "usb_bulk_read: I/O problem")
            err = RuntimeError("[-7] I/O problem")
            err.code = -7
            raise err
        if self.fail_mode == "no_focus":
            if self.log_sink:
                self.log_sink(0, "ptp2", "Canon EOS Capture failed to release: Perhaps no focus?")
            err = RuntimeError("[-7] I/O problem")
            err.code = -7
            raise err
        if self.physical_mirror_up:
            if self.log_sink:
                self.log_sink(0, "ptp2", "Canon EOS Capture failed to release: Perhaps mirror up?")
            err = RuntimeError("[-7] I/O problem")
            err.code = -7
            raise err
        return super().capture(req)


def test_eos5d2_liveview_stale_viewfinder_zero_drops_mirror_and_drains_events(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("filmdesk_engine.camera.gphoto.time.sleep", lambda _s: None)
    gp_ns = NS(
        GP_CAPTURE_IMAGE=1,
        GP_FILE_TYPE_NORMAL=1,
        GP_EVENT_FILE_ADDED=2,
        GP_EVENT_TIMEOUT=0,
        GP_WIDGET_TOGGLE=3,
    )
    usb = GPhotoCamera(dual_timeout=0.05)
    fake = FakeEOS5D2QuirkDevice(log_sink=usb._on_gp_log)
    usb._cam = fake
    usb._gp = gp_ns
    usb.info = lambda: {
        "model": "Canon EOS 5D Mark II",
        "certified": True,
        "sensor_width_mm": 36.0,
        "fields": {
            "imageformat": {"value": "RAW + L"},
            "capturetarget": {"value": "Memory card"},
            "drivemode": {"value": "Single"},
            "shutterspeed": {"value": "1.3"},
        },
        "writable": [],
        "unavailable": [],
    }

    # Stream 25 LiveView frames (mirrors 5D2 framing with cached viewfinder stuck at 0)
    for _ in range(25):
        jpg = usb.preview_jpeg()
        assert jpg.startswith(b"\xff\xd8")
    assert fake.physical_mirror_up is True
    assert fake.cached_vf_val == 0
    assert fake.drain_calls == 0  # Never interleave 0x9116 GetEvent during active 0x9153 LiveView!

    pf = usb.preflight_capture()
    assert fake.physical_mirror_up is False
    res = usb.capture(tmp_path / "tile_001", preflight_result=pf)
    assert fake.capture_attempts == 1
    assert fake.shutter_count == 1
    assert res.primary_path.is_file() and res.jpeg_path is not None and res.jpeg_path.is_file()


def test_prerelease_mirror_up_recovers_once_while_uncertain_io_never_retries(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("filmdesk_engine.camera.gphoto.time.sleep", lambda _s: None)
    gp_ns = NS(
        GP_CAPTURE_IMAGE=1,
        GP_FILE_TYPE_NORMAL=1,
        GP_EVENT_FILE_ADDED=2,
        GP_EVENT_TIMEOUT=0,
        GP_WIDGET_TOGGLE=3,
    )

    # 1. Pre-release mirror-up rejection (0 shutters fired) -> recovers mirror & captures cleanly
    usb_ok = GPhotoCamera(dual_timeout=0.05)
    fake_mirror = FakeEOS5D2QuirkDevice(log_sink=usb_ok._on_gp_log)
    fake_mirror.physical_mirror_up = True  # Mirror unexpectedly up while _lv_active=False & cached_vf_val=0
    usb_ok._cam = fake_mirror
    usb_ok._gp = gp_ns
    res = usb_ok.capture(tmp_path / "recover_mirror", preflight_result=(True, {}))
    assert fake_mirror.capture_attempts == 2
    assert fake_mirror.shutter_count == 1  # Only 1 actual shutter actuation!
    assert res.primary_path.is_file()

    # 2. Uncertain USB I/O failure -> Iron Rule #1: NEVER retry shutter, and surface C diagnostic
    usb_io = GPhotoCamera(dual_timeout=0.05)
    fake_io = FakeEOS5D2QuirkDevice(log_sink=usb_io._on_gp_log, fail_mode="usb_io")
    usb_io._cam = fake_io
    usb_io._gp = gp_ns
    with pytest.raises(RuntimeError) as io_err:
        usb_io.capture(tmp_path / "usb_drop", preflight_result=(True, {}))
    assert fake_io.capture_attempts == 1
    assert fake_io.shutter_count == 0
    assert "usb_bulk_read" in str(io_err.value)

    # 3. Lens AF focus failure -> NEVER retry shutter, surface explicit MF switch guidance
    usb_af = GPhotoCamera(dual_timeout=0.05)
    fake_af = FakeEOS5D2QuirkDevice(log_sink=usb_af._on_gp_log, fail_mode="no_focus")
    usb_af._cam = fake_af
    usb_af._gp = gp_ns
    with pytest.raises(RuntimeError) as af_err:
        usb_af.capture(tmp_path / "af_reject", preflight_result=(True, {}))
    assert fake_af.capture_attempts == 1
    assert "AF/MF" in str(af_err.value)


class FakeEOS5D2AsyncCFDevice(FakeGPhotoDevice):
    """Models Canon 5D2 async trigger_capture() + CF card DCIM storage + optional 0x9116 USB timeout."""

    capture = None

    def __init__(self, *, log_sink=None, timeout_on_shot: int = 0):
        super().__init__(first_ext=".CR2")
        self.log_sink = log_sink
        self.timeout_on_shot = timeout_on_shot
        self.shutter_val = "1/8"
        self.cf_files: dict[str, bytes] = {"IMG_1400.CR2": SYNTH_CR2, "IMG_1400.JPG": _pack(self.demo.frame_bgr())}
        self.downloaded_names: list[str] = []
        self.wedged = False
        self.reopen_count = 0

    def folder_list_folders(self, path: str):
        if path == "/":
            return ["store_00010001"]
        if path == "/store_00010001/DCIM":
            return ["100CANON"]
        return []

    def folder_list_files(self, path: str):
        assert path == "/store_00010001/DCIM/100CANON"
        return sorted(self.cf_files.keys())

    def get_single_config(self, name: str):
        if name == "viewfinder":
            return _FakeToggleWidget(0)
        assert name == "shutterspeed"
        choices = ["1/30", "1/8", "0.5"]
        return NS(
            get_type=lambda: 2,
            get_choices=lambda: choices,
            get_value=lambda: self.shutter_val,
            get_readonly=lambda: False,
            get_label=lambda: "Shutter Speed",
            set_value=lambda v: setattr(self, "_pending_shutter", str(v)),
        )

    def set_single_config(self, name: str, widget):
        if name == "shutterspeed":
            self.shutter_val = getattr(self, "_pending_shutter", self.shutter_val)

    def trigger_capture(self):
        self.shutter_count += 1
        num = 1400 + self.shutter_count
        cr2_name = f"IMG_{num:04d}.CR2"
        jpg_name = f"IMG_{num:04d}.JPG"
        # Photo IS written onto the CF card even if 0x9116 USB polling times out right after!
        self.cf_files[cr2_name] = SYNTH_CR2
        self.cf_files[jpg_name] = _pack(self.demo.frame_bgr())
        if self.shutter_count == self.timeout_on_shot:
            self.wedged = True
            return
        folder = "/store_00010001/DCIM/100CANON"
        self.events.extend(
            [
                (2, NS(folder=folder, name=cr2_name)),
                (2, NS(folder=folder, name=jpg_name)),
            ]
        )

    def wait_for_event(self, delay_ms: int):
        if self.wedged:
            if self.log_sink:
                self.log_sink(
                    0,
                    "ptp2",
                    "PTP_OC 0x9116 receiving data failed: PTP Timeout (0x02fa) | ptp_check_eos_events (params) failed",
                )
            err = RuntimeError("[-7] I/O problem")
            err.code = -7
            raise err
        return super().wait_for_event(delay_ms)

    def reopen(self):
        self.wedged = False
        self.events.clear()
        self.reopen_count += 1

    def file_get(self, folder: str, name: str, _typ: int):
        assert folder == "/store_00010001/DCIM/100CANON"
        self.downloaded_names.append(name)
        return NS(get_data_and_size=lambda: self.cf_files[name])


def test_deferred_raw_bracket_downloads_only_0ev_jpg_live_and_syncs_later(tmp_path: Path, monkeypatch):
    from filmdesk_engine.session import collect_pending_raws, import_deferred_raws_from_dir, inspect_session

    monkeypatch.setattr("filmdesk_engine.camera.gphoto.time.sleep", lambda _s: None)
    monkeypatch.setattr("filmdesk_engine.camera.dual.time.sleep", lambda _s: None)
    gp_ns = NS(
        GP_CAPTURE_IMAGE=1,
        GP_FILE_TYPE_NORMAL=1,
        GP_EVENT_FILE_ADDED=2,
        GP_EVENT_TIMEOUT=0,
        GP_WIDGET_TOGGLE=3,
        GP_WIDGET_RADIO=2,
        GP_WIDGET_MENU=4,
    )

    eng = FilmDeskEngine(workspace=tmp_path / "ws", default_scan_mode="free", bracket_count=3, bracket_step_ev=2.0)
    fake = FakeEOS5D2AsyncCFDevice(log_sink=None)
    usb = GPhotoCamera(dual_timeout=0.05)
    usb._cam = fake
    usb._gp = gp_ns
    usb.info = lambda: {
        "model": "Canon EOS 5D Mark II",
        "certified": True,
        "sensor_width_mm": 36.0,
        "fields": {
            "imageformat": {"value": "RAW + L"},
            "capturetarget": {"value": "Memory card"},
            "drivemode": {"value": "Single"},
            "shutterspeed": {"value": fake.shutter_val, "choices": ["1/30", "1/8", "0.5"], "readonly": False},
        },
        "writable": ["shutterspeed"],
        "unavailable": [],
    }
    eng.mode = "usb"
    eng.cam = usb
    eng.meta = usb.info()
    eng.reset_session("135", 18.0, 4.75, 1.2, scan_mode="free")
    eng.heartbeat = time.monotonic()

    # Shoot tile_001 and tile_002 in default defer_raw=True mode
    eng.handle_command({"cmd": "snap"})
    eng.step()
    fake.demo.x = 8.0
    eng.handle_command({"cmd": "snap", "force": True})
    eng.step()

    assert fake.shutter_count == 6  # 2 tiles x 3 brackets
    # Live USB downloads ONLY fetched the two 0 EV JPEGs (0 CR2s downloaded during shooting!)
    assert fake.downloaded_names == ["IMG_1401.JPG", "IMG_1404.JPG"]
    assert (eng.out / "tile_001.JPG").is_file()
    assert (eng.out / "tile_002.JPG").is_file()
    assert not (eng.out / "tile_001.CR2").exists()

    summary = inspect_session(eng.out)
    assert summary is not None
    assert summary.status != "broken"
    assert summary.resumable is True
    assert summary.has_raw is True
    assert summary.pending_raw_count == 6

    # 1) Test CF card-reader import for 2 files
    card_reader_dcim = tmp_path / "EOS_DIGITAL" / "DCIM" / "100CANON"
    card_reader_dcim.mkdir(parents=True)
    (card_reader_dcim / "IMG_1401.CR2").write_bytes(SYNTH_CR2)
    (card_reader_dcim / "IMG_1402.CR2").write_bytes(SYNTH_CR2)
    imp = import_deferred_raws_from_dir(eng.out, tmp_path / "EOS_DIGITAL")
    assert imp["imported"] == 2
    assert imp["remaining"] == 4
    assert (eng.out / "tile_001.CR2").is_file()
    assert (eng.out / "tile_001_ev-2.CR2").is_file()

    # 2) Test USB batch sync for the remaining 4 CR2s
    synced = eng._sync_pending_raws_blocking(eng.out, lambda _m: None)
    assert synced == 4
    assert collect_pending_raws(eng.out) == []
    for fn in (
        "tile_001.CR2",
        "tile_001_ev-2.CR2",
        "tile_001_ev+2.CR2",
        "tile_002.CR2",
        "tile_002_ev-2.CR2",
        "tile_002_ev+2.CR2",
    ):
        assert (eng.out / fn).is_file(), fn


def test_post_trigger_0x9116_usb_timeout_self_heals_from_cf_without_double_shutter(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("filmdesk_engine.camera.gphoto.time.sleep", lambda _s: None)
    monkeypatch.setattr("filmdesk_engine.camera.dual.time.sleep", lambda _s: None)
    gp_ns = NS(
        GP_CAPTURE_IMAGE=1,
        GP_FILE_TYPE_NORMAL=1,
        GP_EVENT_FILE_ADDED=2,
        GP_EVENT_TIMEOUT=0,
        GP_WIDGET_TOGGLE=3,
    )
    usb = GPhotoCamera(dual_timeout=0.05)
    # Shot #1 wedges USB on 0x9116 AFTER shutter fired & wrote IMG_1401.CR2 + IMG_1401.JPG to CF card
    fake = FakeEOS5D2AsyncCFDevice(log_sink=usb._on_gp_log, timeout_on_shot=1)
    usb._cam = fake
    usb._gp = gp_ns
    res = usb.capture(
        tmp_path / "tile_001",
        preflight_result=(True, {"shutterspeed": {"value": "1/8"}}),
        defer_raw=True,
    )
    assert fake.shutter_count == 1  # Strictly 1 shutter press — ZERO double-fire!
    assert fake.reopen_count == 1   # Reconnected USB and recovered straight from CF card!
    assert res.jpeg_path is not None and res.jpeg_path.is_file()
    assert res.raw_pending is True
    assert res.remote_raw == "IMG_1401.CR2"
