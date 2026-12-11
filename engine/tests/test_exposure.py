"""Tests for LiveView RGB histogram diagnostics and Bayer RAW exact shutter recommendations."""
from __future__ import annotations

import numpy as np

from filmdesk_engine.vision import analyze_live_exposure, recommend_shutter_from_raw

EOS_5D2_SHUTTERS = [
    "30", "25", "20", "15", "13", "10.3", "8", "6.3", "5", "4", "3.2", "2.5",
    "2", "1.6", "1.3", "1", "0.8", "0.6", "0.5", "0.4", "0.3", "1/4", "1/5",
    "1/6", "1/8", "1/10", "1/13", "1/15", "1/20", "1/25", "1/30", "1/40",
    "1/50", "1/60", "1/80", "1/100", "1/125", "1/160", "1/200", "1/250",
]


def test_live_exposure_detects_clipping_dark_and_ok():
    # Severely clipped red channel (e.g., overexposed orange-masked negative)
    over = np.full((300, 450, 3), [120, 180, 254], dtype=np.uint8)
    res_over = analyze_live_exposure(over)
    assert res_over["level"] == "clip"
    assert res_over["clip_pct"]["R"] > 90.0
    assert res_over["ev_hint"] < 0
    assert len(res_over["hist"]["R"]) == 64

    # Underexposed dark frame
    dark = np.full((300, 450, 3), [25, 30, 35], dtype=np.uint8)
    res_dark = analyze_live_exposure(dark)
    assert res_dark["level"] == "dark"
    assert res_dark["ev_hint"] > 0

    # Healthy midtone gradient
    grad = np.linspace(40, 210, 450, dtype=np.uint8)
    ok_img = np.broadcast_to(grad[None, :, None], (300, 450, 3)).copy()
    res_ok = analyze_live_exposure(ok_img)
    assert res_ok["level"] == "ok"
    assert res_ok["max_clip_pct"] == 0.0


def test_raw_shutter_recommendation_matches_real_5d2_overexposure():
    # Simulate user's real 0.6s overexposed 5D2 frame (12.9% clipping in R)
    over_stats = {
        "channels": {
            "R": {"p999": 100.0, "clip_pct": 12.9, "near_pct": 18.0},
            "G": {"p999": 94.0, "clip_pct": 1.2, "near_pct": 4.0},
            "B": {"p999": 48.0, "clip_pct": 0.0, "near_pct": 0.0},
        }
    }
    rec = recommend_shutter_from_raw(over_stats, "0.6", EOS_5D2_SHUTTERS)
    assert rec is not None
    assert rec["status"] == "overexposed"
    assert rec["recommended_shutter"] in ("1/5", "1/6", "1/8")
    assert rec["delta_ev"] < -1.0

    # Healthy baseline frame should keep current shutter
    ok_stats = {
        "channels": {
            "R": {"p999": 85.0, "clip_pct": 0.0, "near_pct": 0.0},
            "G": {"p999": 72.0, "clip_pct": 0.0, "near_pct": 0.0},
            "B": {"p999": 32.0, "clip_pct": 0.0, "near_pct": 0.0},
        }
    }
    rec_ok = recommend_shutter_from_raw(ok_stats, "1/8", EOS_5D2_SHUTTERS)
    assert rec_ok is not None
    assert rec_ok["status"] == "ok"
    assert rec_ok["recommended_shutter"] == "1/8"

    # Underexposed frame should suggest longer shutter
    dark_stats = {
        "channels": {
            "R": {"p999": 43.0, "clip_pct": 0.0, "near_pct": 0.0},
            "G": {"p999": 34.0, "clip_pct": 0.0, "near_pct": 0.0},
            "B": {"p999": 15.0, "clip_pct": 0.0, "near_pct": 0.0},
        }
    }
    rec_dark = recommend_shutter_from_raw(dark_stats, "1/30", EOS_5D2_SHUTTERS)
    assert rec_dark is not None
    assert rec_dark["status"] == "underexposed"
    assert rec_dark["recommended_shutter"] == "1/15"
    assert rec_dark["delta_ev"] > 0.8


def test_hdr_bracket_aware_metering_shifts_0ev_brighter_and_assigns_roles():
    # Suppose 1/8s gives exact zero-clip ETTR (P99.9 = 86%) for thinnest film base.
    # In single-shot mode: keep 1/8s.
    # In 3x +/-2.0 EV HDR mode: -2 EV guards thinnest film base with ~0.5 EV safety margin,
    # so 0 EV should shift brighter by +1.5 EV (~0.3s / 0.4s) rather than staying at 1/8s and wasting -2 EV!
    base_ettr_stats = {
        "measured_shutter": "1/8",
        "channels": {
            "R": {"p999": 86.0, "clip_pct": 0.0, "near_pct": 0.1},
            "G": {"p999": 71.0, "clip_pct": 0.0, "near_pct": 0.0},
            "B": {"p999": 33.0, "clip_pct": 0.0, "near_pct": 0.0},
        },
    }
    rec_single = recommend_shutter_from_raw(base_ettr_stats, "1/8", EOS_5D2_SHUTTERS, bracket_count=1)
    assert rec_single is not None
    assert rec_single["mode"] == "single"
    assert rec_single["status"] == "ok"
    assert rec_single["recommended_shutter"] == "1/8"

    rec_hdr = recommend_shutter_from_raw(
        base_ettr_stats,
        "1/8",
        EOS_5D2_SHUTTERS,
        measured_shutter="1/8",
        bracket_count=3,
        bracket_step_ev=2.0,
    )
    assert rec_hdr is not None
    assert rec_hdr["mode"] == "hdr"
    assert rec_hdr["single_safe_shutter"] == "1/8"
    assert rec_hdr["hdr_boost_ev"] == 1.5
    assert rec_hdr["status"] == "underexposed"
    assert rec_hdr["recommended_shutter"] in ("0.3", "0.4")
    assert len(rec_hdr["brackets_preview"]) == 3
    assert rec_hdr["brackets_preview"][0]["ev"] < 0
    assert rec_hdr["brackets_preview"][2]["ev"] > 0

    # Once user clicks "一键应用 0EV 基准" (current_shutter becomes rec_hdr["recommended_shutter"],
    # while measured_shutter remains "1/8"), recommendation transitions cleanly to status == "ok"!
    applied_shutter = rec_hdr["recommended_shutter"]
    rec_applied = recommend_shutter_from_raw(
        base_ettr_stats,
        applied_shutter,
        EOS_5D2_SHUTTERS,
        measured_shutter="1/8",
        bracket_count=3,
        bracket_step_ev=2.0,
    )
    assert rec_applied is not None
    assert rec_applied["status"] == "ok"
    assert rec_applied["delta_ev"] == 0.0


def test_live_exposure_allows_moderate_0ev_clip_in_hdr_mode():
    # Build synthetic image with ~10% clipped pixels inside the central film ROI (thin negative shadows)
    img = np.full((200, 300, 3), [80, 130, 170], dtype=np.uint8)
    img[:, 60:84, 2] = 255  # 24 px inside inner 240 px width = 10% clipped in R
    single = analyze_live_exposure(img, bracket_count=1)
    hdr = analyze_live_exposure(img, bracket_count=3, bracket_step_ev=2.0)
    assert single["level"] == "clip"
    assert hdr["level"] == "ok"


def test_real_5d2_clear_base_calibration_never_oscillates():
    # Exact telemetry from user's real 5D2 calibration session usb-20261211-012248-5370:
    # Shot 1 (0.4s): R/G clipped 73.3%, B at 100% -> recommends stepping down to ~1/8s
    shot1_0p4 = {
        "exif_shutter": "0.4",
        "exif_exposure_sec": 0.4,
        "exif_iso": 200,
        "channels": {
            "R": {"p999": 100.0, "p92": 100.0, "clip_pct": 73.34, "near_pct": 74.0},
            "G": {"p999": 100.0, "p92": 100.0, "clip_pct": 73.05, "near_pct": 73.7},
            "B": {"p999": 100.0, "p92": 88.0, "clip_pct": 0.25, "near_pct": 0.29},
        },
    }
    rec1 = recommend_shutter_from_raw(
        shot1_0p4, "0.4", EOS_5D2_SHUTTERS, bracket_count=3, bracket_step_ev=2.0
    )
    assert rec1 is not None
    assert rec1["status"] == "overexposed"
    assert rec1["recommended_shutter"] in ("1/8", "1/10")
    assert rec1["exif_shutter"] == "0.4"

    # Shot 2 (1/8s = 0.125s): uniform clear film base / thin shadow where R p99.9 = 91.5%, p92 = 63.8%, clip = 0%.
    # Previously this oscillated back up to 0.3s (which clipped 56.4%!). With the P92 texture guard + monotonic
    # memory, 1/8s MUST immediately lock status == "ok" (zero oscillation!).
    shot2_1_8 = {
        "exif_shutter": "1/8",
        "exif_exposure_sec": 0.125,
        "exif_iso": 200,
        "channels": {
            "R": {"p999": 91.47, "p92": 63.8, "clip_pct": 0.0, "near_pct": 0.0},
            "G": {"p999": 76.57, "p92": 52.0, "clip_pct": 0.0, "near_pct": 0.0},
            "B": {"p999": 29.59, "p92": 18.8, "clip_pct": 0.0, "near_pct": 0.0},
        },
    }
    priors = [
        {"shutter": "0.4", "sec": 0.4, "clip_pct": 73.34, "p999": 100.0, "p92": 100.0},
        {"shutter": "1/8", "sec": 0.125, "clip_pct": 0.0, "p999": 91.47, "p92": 63.8},
    ]
    rec2 = recommend_shutter_from_raw(
        shot2_1_8,
        "1/8",
        EOS_5D2_SHUTTERS,
        bracket_count=3,
        bracket_step_ev=2.0,
        prior_calib_shots=priors,
    )
    assert rec2 is not None
    assert rec2["status"] == "ok", rec2["message"]
    assert rec2["recommended_shutter"] == "1/8"
    assert rec2["delta_ev"] == 0.0

    # Even if user manually forced 0.3s (Shot 3: 56.4% clip, B p99.9 = 79.86%), prior clean anchor
    # immediately returns 1/8s (NOT 1/10s -> 0.3s ping-pong!).
    shot3_0p3 = {
        "exif_shutter": "0.3",
        "exif_exposure_sec": 0.3,
        "exif_iso": 200,
        "channels": {
            "R": {"p999": 100.0, "p92": 100.0, "clip_pct": 56.45, "near_pct": 58.38},
            "G": {"p999": 100.0, "p92": 100.0, "clip_pct": 55.84, "near_pct": 57.76},
            "B": {"p999": 79.86, "p92": 62.0, "clip_pct": 0.0, "near_pct": 0.0},
        },
    }
    rec3 = recommend_shutter_from_raw(
        shot3_0p3,
        "0.3",
        EOS_5D2_SHUTTERS,
        bracket_count=3,
        bracket_step_ev=2.0,
        prior_calib_shots=priors,
    )
    assert rec3 is not None
    assert rec3["recommended_shutter"] in ("1/8", "1/6")
    assert rec3["recommended_shutter"] != "0.3"


def test_stale_dark_prior_invalidated_when_backlight_brightens():
    # Exact sequence from real 5D2 session usb-20261211-183855-9a25:
    # Shot 1 at 0.3s was taken before light table stabilized (p999 = 12.38%, p92 = 10.7%, clip = 0%).
    # Shot 2 at 2.5s clipped 97.3% across R/G/B because light table brightness increased significantly.
    # The stale 0.3s dark prior (which only extrapolates to 103% peak at 2.5s) MUST be invalidated
    # so we step down immediately (~0.8s / 0.6s) instead of creeping 2.5 -> 2.0 -> 1.6 -> 1.3!
    stale_priors = [
        {"shutter": "0.3", "sec": 0.3, "clip_pct": 0.0, "p999": 12.38, "p92": 10.7},
    ]
    clipped_2p5 = {
        "exif_shutter": "2.5",
        "exif_exposure_sec": 2.5,
        "exif_iso": 200,
        "channels": {
            "R": {"p999": 100.0, "p92": 100.0, "clip_pct": 97.27, "near_pct": 97.8},
            "G": {"p999": 100.0, "p92": 100.0, "clip_pct": 97.34, "near_pct": 97.9},
            "B": {"p999": 100.0, "p92": 100.0, "clip_pct": 97.31, "near_pct": 97.8},
        },
    }
    rec = recommend_shutter_from_raw(
        clipped_2p5,
        "2.5",
        EOS_5D2_SHUTTERS,
        bracket_count=3,
        bracket_step_ev=2.0,
        prior_calib_shots=stale_priors,
    )
    assert rec is not None
    assert rec["status"] == "overexposed"
    assert rec["recommended_shutter"] in ("0.8", "0.6")
    assert rec["delta_ev"] <= -1.6
