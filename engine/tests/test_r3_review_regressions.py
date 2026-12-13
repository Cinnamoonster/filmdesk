"""Round 4 regression suite covering every T1 (P0) & T2 (P1) finding from Round 3 scientific review."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
import tifffile as tif
from fastapi.testclient import TestClient

from filmdesk_engine.color import calibration as cal
from filmdesk_engine.color import colorimetry as col
from filmdesk_engine.color import density_engine as de
from filmdesk_engine.color import spectral_prior as sp
from filmdesk_engine.color.xdr import export_xdr_pq_png
from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.server import create_app
from filmdesk_engine.stitch.hdr import process_hdr_stitch


def _make_synthetic_chart(
    path: Path,
    base: np.ndarray,
    ref_id: str = "cc24_after2014",
    *,
    gain: float = 1.0,
    shift_x: int = 0,
    flip_horizontal: bool = False,
    seed: int = 42,
) -> tuple[Path, list[list[float]]]:
    rng = np.random.default_rng(seed)
    ref = col.load_colorchecker_reference(ref_id)
    ref_lin = ref["ref_linear"]
    gamma = np.array([0.58, 0.65, 0.74], dtype=np.float64)
    offset = np.array([1.28, 1.36, 1.48], dtype=np.float64)
    crosstalk = np.array(
        [[0.88, 0.10, 0.02], [0.08, 0.84, 0.08], [0.03, 0.14, 0.83]],
        dtype=np.float64,
    )
    log_h = np.log10(np.clip(ref_lin, 1e-4, 1.0))
    d_anal = offset[None, :] + gamma[None, :] * log_h + 0.03 * (log_h ** 2)
    d_obs = np.maximum(0.02, d_anal @ crosstalk.T)
    eff_base = base * float(gain)
    rgb_patches = eff_base[None, :] * np.power(10.0, -d_obs)

    h, w = 320, 480
    img = np.broadcast_to(eff_base * 0.1, (h, w, 3)).astype(np.float64).copy()
    x0, y0, pw, ph = 40 + shift_x, 40, 60, 60
    idx = 0
    for r in range(4):
        for c in range(6):
            yy0, yy1 = y0 + r * ph + 4, y0 + (r + 1) * ph - 4
            xx0, xx1 = x0 + c * pw + 4, x0 + (c + 1) * pw - 4
            noise = rng.normal(0.0, 0.0005, size=(yy1 - yy0, xx1 - xx0, 3))
            img[yy0:yy1, xx0:xx1] = np.clip(rgb_patches[idx] + noise, 1e-5, 0.999)
            idx += 1
    if flip_horizontal:
        img = img[:, ::-1, :]
    tif.imwrite(path, np.rint(np.clip(img, 0.0, 1.0) * 65535.0).astype(np.uint16), photometric="rgb")
    corners = [
        [float(x0), float(y0)],
        [float(x0 + 6 * pw), float(y0)],
        [float(x0 + 6 * pw), float(y0 + 4 * ph)],
        [float(x0), float(y0 + 4 * ph)],
    ]
    return path, corners


def _sample_graded_chart_de00(graded_tif: Path, corners: list[list[float]], ref_id: str) -> float:
    ref = col.load_colorchecker_reference(ref_id)
    img = tif.imread(graded_tif).astype(np.float64) / 65535.0
    lin = col.srgb_to_linear(img)
    pts = np.asarray(corners, dtype=np.float32)
    dst_pts = np.array([[0, 0], [599, 0], [599, 399], [0, 399]], dtype=np.float32)
    H = cv.getPerspectiveTransform(pts, dst_pts)
    warped = cv.warpPerspective(lin.astype(np.float32), H, (600, 400), flags=cv.INTER_LINEAR)
    meds = np.empty((24, 3), dtype=np.float64)
    idx = 0
    for r in range(4):
        for c in range(6):
            patch = warped[r * 100 + 25 : (r + 1) * 100 - 25, c * 100 + 25 : (c + 1) * 100 - 25].reshape(-1, 3)
            meds[idx] = np.median(patch, axis=0)
            idx += 1
    return float(np.mean(col.ciede2000(col.srgb_linear_to_lab(meds), ref["ref_lab_d65"])))


# ---------------------------------------------------------------------------
# T1-1: Cross-roll calibration Dmin linear-gain normalization vs mismatch warning
# ---------------------------------------------------------------------------
def test_cross_roll_calibration_dmin_linear_gain_vs_spectral_mismatch(tmp_path):
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank_100 = tmp_path / "blank_100.tif"
    tif.imwrite(blank_100, np.rint(np.broadcast_to(base, (80, 80, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    train_tif, corners = _make_synthetic_chart(tmp_path / "train.tif", base, "cc24_after2014", gain=1.0, seed=1)
    patches, _ = cal.sample_colorchecker_patches(train_tif, corners)
    profile = cal.fit_calibration_profile(patches, base, model="poly2", reference="cc24_after2014")
    calib_path = cal.save_calibration_profile(profile, tmp_path / "c400.filmdesk_calib.json")

    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    with TestClient(create_app(eng, "tok")) as client:
        client.headers.update({"X-Desk": "tok"})
        assert client.post("/api/color/calibration-profile", json={"path": str(calib_path)}).status_code == 200

        # Pure linear flux drops (100%, 90%, 80%, 50%) with matching measured blank base -> ΔE00 stays ~0.2
        for gain in (1.0, 0.90, 0.80, 0.50):
            blank_g = tmp_path / f"blank_{int(gain*100)}.tif"
            tif.imwrite(
                blank_g,
                np.rint(np.broadcast_to(base * gain, (80, 80, 3)) * 65535.0).astype(np.uint16),
                photometric="rgb",
            )
            chart_g, c_g = _make_synthetic_chart(
                tmp_path / f"chart_{int(gain*100)}.tif", base, "cc24_after2014", gain=gain, seed=99
            )
            assert client.post("/api/color/lock-dmin", json={"source_path": str(blank_g), "mode": "dmin"}).status_code == 200
            gr = client.post("/api/darktable/grade", json={"mosaic_path": str(chart_g), "output_format": "tiff16"}).json()
            assert gr["engine"] == "calibrated"
            assert gr["dmin_resolution"]["dmin_policy"] == "linear_gain_normalized"
            assert gr["calibration_dmin_warning"] == ""
            mean_de = _sample_graded_chart_de00(Path(gr["output"]), c_g, "cc24_after2014")
            assert mean_de < 0.6, f"gain={gain} unexpectedly drifted to ΔE00={mean_de}"

        # Non-uniform channel shift (spectral/emulsion mismatch: R drops 25% while G/B stay constant)
        shifted_base = base * np.array([0.75, 1.0, 1.0])
        blank_shift = tmp_path / "blank_shift.tif"
        tif.imwrite(
            blank_shift,
            np.rint(np.broadcast_to(shifted_base, (80, 80, 3)) * 65535.0).astype(np.uint16),
            photometric="rgb",
        )
        assert client.post("/api/color/lock-dmin", json={"source_path": str(blank_shift), "mode": "dmin"}).status_code == 200
        gr_mis = client.post("/api/darktable/grade", json={"mosaic_path": str(train_tif), "output_format": "tiff16"}).json()
        assert gr_mis["dmin_resolution"]["dmin_policy"] == "calibration_dmin_preserved_mismatch_warning"
        assert "通道比差异" in gr_mis["calibration_dmin_warning"]
        np.testing.assert_allclose(gr_mis["dmin_resolution"]["effective_dmin"], base, atol=1e-4)


# ---------------------------------------------------------------------------
# T1-2: Wizard independent val_corners, flip_horizontal alignment, blank-frame rejection
# ---------------------------------------------------------------------------
def test_wizard_independent_val_corners_mirror_and_blank_rejection(tmp_path):
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank_tif = tmp_path / "blank.tif"
    tif.imwrite(blank_tif, np.rint(np.broadcast_to(base, (320, 480, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    train_tif, train_corners = _make_synthetic_chart(tmp_path / "train.tif", base, "cc24_after2014", shift_x=0, seed=10)
    val_shifted, val_corners = _make_synthetic_chart(tmp_path / "val_shift.tif", base, "cc24_after2014", shift_x=32, seed=20)
    mirrored_tif, mir_corners = _make_synthetic_chart(
        tmp_path / "train_mirrored.tif", base, "cc24_after2014", flip_horizontal=True, seed=30
    )

    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    with TestClient(create_app(eng, "tok")) as client:
        client.headers.update({"X-Desk": "tok"})

        # 1. Providing val_chart_path without explicit val_corners must be rejected (HTTP 400)
        res_no_vc = client.post(
            "/api/calibration/fit-chart",
            json={
                "base_path": str(blank_tif),
                "chart_path": str(train_tif),
                "corners": train_corners,
                "val_chart_path": str(val_shifted),
                "reference_id": "cc24_after2014",
            },
        )
        assert res_no_vc.status_code == 400

        # 2. Providing independent val_corners succeeds with low ΔE00 even when shifted by 32 px
        res_ok = client.post(
            "/api/calibration/fit-chart",
            json={
                "base_path": str(blank_tif),
                "chart_path": str(train_tif),
                "corners": train_corners,
                "val_chart_path": str(val_shifted),
                "val_corners": val_corners,
                "reference_id": "cc24_after2014",
                "activate": True,
            },
        )
        assert res_ok.status_code == 200
        j_ok = res_ok.json()
        assert j_ok["validation_metrics"]["mean_de00"] < 0.6
        prev_active_path = eng.calibration_profile_path
        assert prev_active_path

        # 3. Uniform blank orange TIFF must be rejected AND must NOT overwrite active calibration profile
        res_blank = client.post(
            "/api/calibration/fit-chart",
            json={
                "base_path": str(blank_tif),
                "chart_path": str(blank_tif),
                "corners": train_corners,
                "reference_id": "cc24_after2014",
                "activate": True,
            },
        )
        assert res_blank.status_code == 400
        assert eng.calibration_profile_path == prev_active_path

        # 4. Horizontally mirrored negative chart with flip_horizontal=True fits accurately
        prev_mir = client.post(
            "/api/calibration/chart-preview",
            json={"chart_path": str(mirrored_tif), "slot": "train", "flip_horizontal": True},
        )
        assert prev_mir.status_code == 200
        res_mir = client.post(
            "/api/calibration/fit-chart",
            json={
                "base_path": str(blank_tif),
                "chart_path": str(mirrored_tif),
                "corners": mir_corners,
                "flip_horizontal": True,
                "reference_id": "cc24_after2014",
                "activate": False,
            },
        )
        assert res_mir.status_code == 200
        assert res_mir.json()["train_metrics"]["mean_de00"] < 0.6


# ---------------------------------------------------------------------------
# T1-3: Reference uniformity across builtin / JSON / CGATS (comma decimals & column-major A1..D6)
#       and CLI `evaluate` auto-restoring profile reference + train-replay detection
# ---------------------------------------------------------------------------
def test_reference_format_parity_cgats_and_evaluate_restore(tmp_path):
    builtin = col.load_colorchecker_reference("cc24_after2014")
    lab_d50 = builtin["ref_lab_input"]

    # External JSON with identical D50 Lab
    json_ref = tmp_path / "cc24_d50.json"
    json_ref.write_text(json.dumps({"reference_id": "custom_d50_json", "illuminant": "D50", "lab": lab_d50.tolist()}), encoding="utf-8")
    loaded_json = col.load_colorchecker_reference(json_ref)

    # BabelColor/X-Rite style CGATS: European comma decimals + column-major A1, B1, C1, D1, A2, B2...
    cgats_lines = [
        "CGATS.17",
        'DESCRIPTOR "ColorChecker24 D50"',
        "BEGIN_DATA_FORMAT",
        "SAMPLE_ID LAB_L LAB_A LAB_B",
        "END_DATA_FORMAT",
        "BEGIN_DATA",
    ]
    rows_letters = ("A", "B", "C", "D")
    for c in range(1, 7):  # Column-major intentionally!
        for r_idx, r_let in enumerate(rows_letters):
            patch_idx = r_idx * 6 + (c - 1)
            L, a, b = lab_d50[patch_idx]
            cgats_lines.append(
                f"{r_let}{c} {f'{L:.4f}'.replace('.', ',')} {f'{a:.4f}'.replace('.', ',')} {f'{b:.4f}'.replace('.', ',')}"
            )
    cgats_lines.append("END_DATA")
    cgats_ref = tmp_path / "babelcolor_after2014.txt"
    cgats_ref.write_text("\n".join(cgats_lines), encoding="utf-8")
    loaded_cgats = col.load_colorchecker_reference(cgats_ref)

    np.testing.assert_allclose(loaded_json["ref_linear"], builtin["ref_linear"], atol=1e-6)
    np.testing.assert_allclose(loaded_json["ref_lab_d65"], builtin["ref_lab_d65"], atol=1e-6)
    np.testing.assert_allclose(loaded_cgats["ref_linear"], builtin["ref_linear"], atol=1e-6)
    np.testing.assert_allclose(loaded_cgats["ref_lab_d65"], builtin["ref_lab_d65"], atol=1e-6)

    # CLI calibrate -> evaluate WITHOUT --ref must automatically restore cc24_after2014
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank = tmp_path / "blank.tif"
    tif.imwrite(blank, np.rint(np.broadcast_to(base, (80, 80, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    train_tif, corners = _make_synthetic_chart(tmp_path / "train.tif", base, "cc24_after2014", seed=7)
    val_tif, val_corners = _make_synthetic_chart(tmp_path / "val.tif", base, "cc24_after2014", seed=8)
    corners_str = ";".join(f"{x},{y}" for x, y in corners)
    calib_out = tmp_path / "out.filmdesk_calib.json"

    engine_dir = Path(__file__).resolve().parents[1]
    cmd_cal = [
        sys.executable, "main.py", "calibrate",
        "--base", str(blank), "--chart", str(train_tif), "--corners", corners_str,
        "--ref", "cc24_after2014", "--out", str(calib_out),
    ]
    r_cal = subprocess.run(cmd_cal, cwd=engine_dir, capture_output=True, text=True, check=True)
    assert json.loads(r_cal.stdout)["ok"] is True

    # Evaluate independent val WITHOUT --ref -> must restore cc24_after2014 (mean_de00 ~ 0.2, NOT 1.59)
    cmd_eval_val = [
        sys.executable, "main.py", "evaluate",
        "--calib", str(calib_out), "--chart", str(val_tif), "--corners", corners_str,
    ]
    eval_val = json.loads(subprocess.run(cmd_eval_val, cwd=engine_dir, capture_output=True, text=True, check=True).stdout)
    assert eval_val["reference_id"] == "cc24_after2014"
    assert eval_val["evaluation_scope"] == "independent_file"
    assert eval_val["mean_de00"] < 0.6

    # Evaluate train chart itself -> explicitly tagged train_replay
    cmd_eval_train = [
        sys.executable, "main.py", "evaluate",
        "--calib", str(calib_out), "--chart", str(train_tif), "--corners", corners_str,
    ]
    eval_train = json.loads(subprocess.run(cmd_eval_train, cwd=engine_dir, capture_output=True, text=True, check=True).stdout)
    assert eval_train["evaluation_scope"] == "train_replay"
    assert "训练回放" in eval_train.get("warning", "")


# ---------------------------------------------------------------------------
# T1-4: Photo-bound Dmin shutter mismatch guard + flat-field RAW Dmin + Dmin->Full upgrade
# ---------------------------------------------------------------------------
def test_photo_bound_dmin_shutter_guard_and_upgrade(tmp_path):
    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    eng.meta = {"model": "Canon EOS 5D Mark II", "fields": {"shutterspeed": {"value": "1/30"}, "iso": {"value": "100"}, "aperture": {"value": "8"}}}

    # Simulate blank check shot captured earlier at 1/60s while camera is now at 1/30s
    blank = tmp_path / "check_001.tif"
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    tif.imwrite(blank, np.rint(np.broadcast_to(base, (64, 64, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    blank.with_suffix(".json").write_text(
        json.dumps({"measured_shutter": "1/60", "capture_meta": {"shutter": "1/60", "iso": "100"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="1/60"):
        eng.lock_roll_dmin(str(blank), mode="dmin")

    # Restore matching 1/60s -> lock succeeds, then upgrading dmin->full preserves blank base & binding
    eng.meta["fields"]["shutterspeed"]["value"] = "1/60"
    res_d = eng.lock_roll_dmin(str(blank), mode="dmin")
    assert res_d["roll_lock_mode"] == "dmin"
    np.testing.assert_allclose(res_d["locked_dmin_rgb"], base, atol=1e-3)

    img_frame, _ = _make_synthetic_chart(tmp_path / "frame_01.tif", base, "cc24_after2014", seed=5)
    eng.active_mosaic_path = str(img_frame)
    res_f = eng.lock_roll_dmin(None, mode="full")
    assert res_f["roll_lock_mode"] == "full"
    np.testing.assert_allclose(res_f["locked_dmin_rgb"], base, atol=1e-3)
    assert res_f["locked_roll_recipe"]["dmin_source"] == "check_001.tif"


# ---------------------------------------------------------------------------
# T1-5: Restart parity, immediate preview refresh, auto-HDR calibrated PQ skip,
#       PQ spectral prior support, unified active_mosaic & workspace switch reset
# ---------------------------------------------------------------------------
def test_restart_pixel_parity_preview_refresh_and_hdr_pq_consistency(tmp_path):
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    frame_tif, corners = _make_synthetic_chart(ws1 / "mosaic_frame.tif", base, "cc24_after2014", seed=12)

    # 1. Frontier + C400 full roll lock -> restart -> byte-identical 16-bit TIFF export
    eng1 = FilmDeskEngine(workspace=ws1, initial_mode="idle")
    eng1.meta = {"model": "Canon EOS 5D Mark II", "fields": {"shutterspeed": {"value": "1/30"}, "iso": {"value": "100"}, "aperture": {"value": "8"}}}
    eng1.active_mosaic_path = str(frame_tif)
    eng1.set_scanner_profile("frontier_sp3000")
    eng1.handle_command({"cmd": "set_darktable_preset", "preset_id": "fuji_c400"})
    eng1.lock_roll_dmin(str(frame_tif), mode="full")
    out1 = eng1.grade_current_with_darktable("fuji_c400", "tiff16", str(frame_tif), "frontier_sp3000")
    arr1 = tif.imread(out1["output"])

    eng2 = FilmDeskEngine(workspace=ws1, initial_mode="idle")
    assert eng2.scanner_profile == "frontier_sp3000"
    assert eng2.darktable_preset == "fuji_c400"
    out2 = eng2.grade_current_with_darktable(eng2.darktable_preset, "tiff16", str(frame_tif), eng2.scanner_profile)
    arr2 = tif.imread(out2["output"])
    assert int(np.max(np.abs(arr1.astype(np.int32) - arr2.astype(np.int32)))) == 0

    # 2. Auto-matched 5D2 spectral prior persists across offline restart (no camera connected)
    eng1.set_spectral_prior(enabled=True, backlight_id="LED-B5", strength=0.35)
    eng_offline = FilmDeskEngine(workspace=ws1, initial_mode="idle")
    assert eng_offline.spectral_prior_enabled is True
    assert eng_offline._effective_spectral_camera_id() == "Canon_EOS_5D_Mark_II"
    mat_off, meta_off = eng_offline._active_spectral_prior_matrix()
    assert mat_off is not None and meta_off["camera_id"] == "Canon_EOS_5D_Mark_II"

    # 3. PQ export actually responds to spectral_prior_matrix and writes .recipe.json with xdr_anchor
    pq_emp = export_xdr_pq_png(frame_tif, out_png=ws1 / "pq_emp.png", preset_id="fuji_c400")
    pq_sp = export_xdr_pq_png(
        frame_tif,
        out_png=ws1 / "pq_sp.png",
        preset_id="fuji_c400",
        spectral_prior_matrix=mat_off,
        spectral_prior_meta=meta_off,
    )
    img_emp = cv.imread(pq_emp["xdr_png"], cv.IMREAD_UNCHANGED)
    img_sp = cv.imread(pq_sp["xdr_png"], cv.IMREAD_UNCHANGED)
    assert int(np.count_nonzero(img_emp != img_sp)) > 1000
    pq_rec = json.loads(Path(pq_sp["recipe_path"]).read_text(encoding="utf-8"))
    assert pq_rec["matrix_source"] == "theoretical_prior"
    assert pq_rec["xdr_anchor"] > 0

    # 4. Loading & clearing calibration immediately refreshes live preview bytes
    patches, _ = cal.sample_colorchecker_patches(frame_tif, corners)
    prof = cal.fit_calibration_profile(patches, base, model="poly2", reference="cc24_after2014")
    cpath = cal.save_calibration_profile(prof, ws1 / "cal.filmdesk_calib.json")
    eng_offline.active_mosaic_path = str(frame_tif)
    eng_offline.set_calibration_profile(None)
    bytes_before = Path(eng_offline.last_preview_path).read_bytes()
    eng_offline.set_calibration_profile(str(cpath))
    bytes_calib = Path(eng_offline.last_preview_path).read_bytes()
    assert bytes_before != bytes_calib
    eng_offline.set_calibration_profile(None)
    bytes_after = Path(eng_offline.last_preview_path).read_bytes()
    assert bytes_after != bytes_calib

    # 5. Workspace switch clears stale master paths
    eng_offline.handle_command({"cmd": "set_workspace", "path": str(ws2)})
    assert eng_offline._resolve_active_mosaic() == ""
    assert eng_offline.last_hdr_mosaic == ""
    assert eng_offline.last_mosaic_path == ""


# ---------------------------------------------------------------------------
# T2: Spectral prior exact camera matching, separated RMS & blue-loss metrics,
#     flat-field SHA-256 caching, deleted flat-field detection & per-shot capture guard
# ---------------------------------------------------------------------------
def test_spectral_prior_strict_matching_diagnostics_and_flat_field_cache(tmp_path, monkeypatch):
    # Strict camera SSF matching (no substring false positives)
    assert sp.match_camera_ssf("Canon EOS 5D2") == "Canon_EOS_5D_Mark_II"
    assert sp.match_camera_ssf("Canon EOS 5D Mark II") == "Canon_EOS_5D_Mark_II"
    assert sp.match_camera_ssf("Canon EOS R50") is None
    assert sp.match_camera_ssf("Nikon D80") is None

    # Separated RMS diagnostics + optional constrained_ls experiment
    p_def = sp.compute_spectral_unmix_prior("Canon EOS 5D Mark II", "LED-B5", strength=0.35)
    assert abs(p_def["raw_ls_rms_d"] - 0.09248) < 0.002
    assert abs(p_def["nonlinearity_rms_d"] - 0.18951) < 0.002
    assert abs(p_def["blended_rms_d"] - 0.25641) < 0.002

    p_con = sp.compute_spectral_unmix_prior("Canon EOS 5D Mark II", "LED-B5", method="constrained_ls")
    np.testing.assert_allclose(p_con["row_sums"], [1.0, 1.0, 1.0], atol=1e-5)
    assert p_con["nonlinearity_rms_d"] < p_def["nonlinearity_rms_d"]

    # Separated blue-loss diagnostics & corrected illuminant labels
    diag = sp.compute_optical_diagnostics("Canon EOS 5D Mark II", "LED-B5")
    assert abs(diag["blue_vs_red_ev"] - 0.649) < 0.01
    assert abs(diag["blue_vs_max_channel_ev"] - 1.320) < 0.01
    assert abs(diag["base_blue_transmission_loss_ev"] - 2.175) < 0.01
    ills = {x["id"]: x["label"] for x in sp.list_illuminants()}
    assert "High-CRI" not in ills["LED-B5"]
    assert "80.3" in ills["LED-B5"]

    # Flat-field SHA-256 caching across repeated publish() calls + deleted file warning
    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    ff_path = tmp_path / "flat_field.npy"
    np.save(ff_path, np.ones((32, 32, 3), dtype=np.float32))
    eng.flat_field_path = str(ff_path)
    eng.roll_lock_mode = "dmin"
    eng.roll_lock_exposure = {
        "shutter": "1/30",
        "iso": "100",
        "aperture": "8",
        "flat_field_active": True,
        "flat_field_sha256": eng._flat_field_sha256(force_rehash=True),
    }
    eng.meta = {"model": "Canon EOS 5D Mark II", "fields": {"shutterspeed": {"value": "1/30"}, "iso": {"value": "100"}, "aperture": {"value": "8"}}}

    hash_calls = 0
    orig_sha = cal.file_sha256

    def counting_sha(p):
        nonlocal hash_calls
        hash_calls += 1
        return orig_sha(p)

    import filmdesk_engine.runtime as rt_mod

    monkeypatch.setattr(rt_mod, "file_sha256", counting_sha)
    for _ in range(5):
        eng.publish()
    assert hash_calls == 0  # already cached before the 5 publishes!

    # Deleting flat_field.npy must immediately mark flat_field_active=False and raise warning
    ff_path.unlink()
    eng.publish()
    pkt = eng.get_packet()
    assert pkt["flat_field_active"] is False
    assert "平场文件已缺失" in pkt["roll_lock_warning"]


def test_auto_hdr_skips_empirical_pq_under_calibration_and_per_shot_guard(tmp_path, monkeypatch):
    # 1. process_hdr_stitch(export_pq=False) produces 32-bit float mosaic without empirical PQ PNG
    sess = tmp_path / "hdr_sess"
    sess.mkdir()
    base = np.array([0.80, 0.52, 0.32], dtype=np.float32)
    rng = np.random.default_rng(77)
    # Use >=256 px tiles with strong textured SIFT features in overlap
    h_tot, w_tot = 280, 420
    full_tex = np.clip(base[None, None, :] * rng.uniform(0.30, 0.90, size=(h_tot, w_tot, 3)), 0.02, 0.95).astype(np.float32)
    for y in range(12, h_tot - 12, 20):
        for x in range(12, w_tot - 12, 20):
            full_tex[y : y + 10, x : x + 10] *= 0.35 if ((x // 20 + y // 20) % 2 == 0) else 1.25
    full_u16 = np.rint(np.clip(full_tex, 0.0, 1.0) * 65535.0).astype(np.uint16)
    tiles = {
        "tile_001.CR2": full_u16[:, :280].copy(),
        "tile_002.CR2": full_u16[:, 140:].copy(),
    }
    for name in tiles:
        (sess / name).write_bytes(b"fake-raw")
    (sess / "plan.json").write_text(json.dumps({"scan_mode": "free", "mm": 18.0}), encoding="utf-8")
    (sess / "shots.json").write_text(
        json.dumps([
            {"file": "tile_001.CR2", "pos": [0.0, 0.0], "brackets": [{"file": "tile_001.CR2", "seconds": 0.1}]},
            {"file": "tile_002.CR2", "pos": [9.0, 0.0], "brackets": [{"file": "tile_002.CR2", "seconds": 0.1}]},
        ]),
        encoding="utf-8",
    )

    import filmdesk_engine.stitch.hdr as hdr_mod

    monkeypatch.setattr(hdr_mod, "decode_linear_frame", lambda path, expected_size=None: tiles[Path(path).name])
    res = process_hdr_stitch(sess, notify=lambda _m: None, export_pq=False)
    assert Path(res["hdr_mosaic"]).is_file()
    assert res["xdr_png"] == ""
    assert res["pq_skipped"] is True

    # 2. _shoot fails closed on USB info() error AND catches physical dial bumps on tile #2+
    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    eng.mode = "usb"
    eng.roll_lock_mode = "dmin"
    eng.roll_capture_guard = True
    eng.roll_lock_exposure = {"shutter": "1/30", "iso": "100", "aperture": "8", "flat_field_active": False, "flat_field_sha256": ""}
    eng.meta = {"model": "Canon EOS 5D Mark II", "fields": {"shutterspeed": {"value": "1/30"}, "iso": {"value": "100"}, "aperture": {"value": "8"}}}
    eng.history = [{"file": "tile_001.CR2", "pos": [0.0, 0.0]}]  # tile #2!

    class _FailingCam:
        def info(self):
            raise RuntimeError("USB I/O timeout")

    eng.cam = _FailingCam()  # type: ignore[assignment]
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="无法读取相机曝光参数"):
        eng._shoot(dummy, dummy[:, :, 0], None, (1.0, 0.0), 0.0, 1.0, None, "manual")

    class _DriftedCam:
        def info(self):
            return {"model": "Canon EOS 5D Mark II", "fields": {"shutterspeed": {"value": "1/60"}, "iso": {"value": "100"}, "aperture": {"value": "8"}}}

    eng.cam = _DriftedCam()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="1/30 → 1/60"):
        eng._shoot(dummy, dummy[:, :, 0], None, (1.0, 0.0), 0.0, 1.0, None, "manual")

