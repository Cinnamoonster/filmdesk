"""Global configuration, camera profiles, and tunable vision/QA thresholds."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CameraProfile:
    """Known camera geometry & certification metadata."""

    model: str
    certified: bool = False
    sensor_width_mm: float = 36.0
    sensor_height_mm: float = 24.0
    nominal_raw_width: int = 5616
    nominal_raw_height: int = 3744
    raw_ext: str = ".CR2"


CERTIFIED_PROFILES: dict[str, CameraProfile] = {
    "canon eos 5d mark ii": CameraProfile(
        model="Canon EOS 5D Mark II",
        certified=True,
        sensor_width_mm=36.0,
        sensor_height_mm=24.0,
        nominal_raw_width=5616,
        nominal_raw_height=3744,
        raw_ext=".CR2",
    ),
}

DEFAULT_PROFILE = CameraProfile(
    model="Generic Camera",
    certified=False,
    sensor_width_mm=36.0,
    sensor_height_mm=24.0,
    nominal_raw_width=5616,
    nominal_raw_height=3744,
    raw_ext=".CR2",
)


def normalize_model(model: str) -> str:
    return " ".join(str(model).replace(":", " ").strip().lower().split())


def lookup_profile(model: str | None) -> CameraProfile:
    if not model:
        return DEFAULT_PROFILE
    norm = normalize_model(model)
    if norm in CERTIFIED_PROFILES:
        return CERTIFIED_PROFILES[norm]
    return CameraProfile(
        model=str(model).strip(),
        certified=False,
        sensor_width_mm=36.0,
        sensor_height_mm=24.0,
        nominal_raw_width=0,
        nominal_raw_height=0,
        raw_ext=".RAW",
    )


@dataclass
class VisionThresholds:
    """Tunable visual guidance, stillness, and post-shot QA thresholds.

    Defaults are calibrated for real-world hand-pushed film holders ('comfort' preset):
    with ~44% overlap (8mm on 18mm FOV), +/-0.90mm still preserves >39% overlap and
    stays well inside mosaic.py's +/-1.44mm subpixel registration window.
    """

    # ORB + RANSAC matching
    min_inliers: int = 10
    min_inlier_ratio: float = 0.35
    min_hull_area_ratio: float = 0.015
    max_reproj_err_px: float = 1.6

    # Guidance acceptance window
    max_pos_err_mm: float = 0.90
    max_step_rot_deg: float = 0.65
    max_total_rot_deg: float = 1.10
    max_step_scale_diff: float = 0.012
    max_total_scale_diff: float = 0.020

    # Stillness & stream protection
    still_min_response: float = 0.28
    still_max_shift_px: float = 0.65
    still_min_frames: int = 4
    frozen_frame_timeout_s: float = 0.65
    min_live_fps: float = 2.0

    # Post-shot verification
    post_shift_frac: float = 0.012
    post_rot_deg: float = 0.45
    post_scale_diff: float = 0.012
    jpeg_preview_diff_mm: float = 0.65
    jpeg_rot_deg: float = 0.65
    jpeg_scale_diff: float = 0.015

    # Dual capture timeout
    dual_pair_timeout_s: float = 12.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "VisionThresholds":
        if not data:
            return cls()
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


TOLERANCE_PRESETS: dict[str, dict] = {
    "strict": {
        "min_inliers": 12,
        "min_inlier_ratio": 0.42,
        "min_hull_area_ratio": 0.022,
        "max_reproj_err_px": 1.2,
        "max_pos_err_mm": 0.35,
        "max_step_rot_deg": 0.25,
        "max_total_rot_deg": 0.40,
        "max_step_scale_diff": 0.006,
        "max_total_scale_diff": 0.010,
        "still_min_response": 0.36,
        "still_max_shift_px": 0.45,
        "still_min_frames": 5,
        "post_shift_frac": 0.006,
        "post_rot_deg": 0.20,
        "post_scale_diff": 0.006,
        "jpeg_preview_diff_mm": 0.35,
        "jpeg_rot_deg": 0.25,
        "jpeg_scale_diff": 0.008,
    },
    "comfort": VisionThresholds().to_dict(),
    "loose": {
        "min_inliers": 8,
        "min_inlier_ratio": 0.28,
        "min_hull_area_ratio": 0.010,
        "max_reproj_err_px": 2.2,
        "max_pos_err_mm": 1.60,
        "max_step_rot_deg": 1.50,
        "max_total_rot_deg": 2.50,
        "max_step_scale_diff": 0.025,
        "max_total_scale_diff": 0.040,
        "still_min_response": 0.22,
        "still_max_shift_px": 0.90,
        "still_min_frames": 3,
        "post_shift_frac": 0.020,
        "post_rot_deg": 0.90,
        "post_scale_diff": 0.020,
        "jpeg_preview_diff_mm": 1.20,
        "jpeg_rot_deg": 1.50,
        "jpeg_scale_diff": 0.025,
    },
}


# Explicit whitelist prevents owner, artist, copyright, serial numbers,
# device paths, and vendor debug fields from leaking into probe reports.
PUBLIC_CAMERA_FIELDS = frozenset(
    """
    iso shutterspeed whitebalance whitebalanceadjusta whitebalanceadjustb
    colortemperature aperture imageformat imageformatcf imagequality imagesize
    batterylevel shuttercounter availableshots capturetarget drivemode focusmode
    autoexposuremode autoexposuremodedial exposurecompensation viewfinder
    eosviewfinder eoszoom eoszoomposition liveviewsize evfmode mirrorlock
    mirrorlockstatus afmethod picturestyle meteringmode colorspace bracketmode
    highisonr longexpnr aspectratio capturemode cameramodel
    """.split()
)

WRITABLE_CAMERA_FIELDS = frozenset(("iso", "shutterspeed", "whitebalance", "capturetarget"))

SUPPORTED_RAW_EXTS = frozenset((".CR2", ".CR3", ".NEF", ".ARW", ".RAF", ".ORF", ".RW2", ".DNG", ".PEF"))


def default_workspace_dir() -> Path:
    return Path.home() / "Pictures" / "FilmDesk"
