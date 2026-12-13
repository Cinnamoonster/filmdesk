"""Unit and end-to-end tests for ISO/CIE 11664-6 CIEDE2000 and ColorChecker calibration."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile as tif

from filmdesk_engine.color import calibration as cal
from filmdesk_engine.color import colorimetry as col
from filmdesk_engine.color import density_engine as density


# Selected published pairs from Sharma, Wu & Dalal (2005), Color Res. Appl. 30(1), Table 1.
SHARMA_2005_PAIRS = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


def test_ciede2000_matches_sharma_2005_reference_pairs():
    lab1 = np.array([p[0] for p in SHARMA_2005_PAIRS], dtype=np.float64)
    lab2 = np.array([p[1] for p in SHARMA_2005_PAIRS], dtype=np.float64)
    expected = np.array([p[2] for p in SHARMA_2005_PAIRS], dtype=np.float64)
    actual = col.ciede2000(lab1, lab2)
    np.testing.assert_allclose(actual, expected, atol=1e-4)
    # Identity pairs must be strictly zero
    np.testing.assert_allclose(col.ciede2000(lab1, lab1), 0.0, atol=1e-12)


def _simulate_c41_negative(lin_srgb: np.ndarray, base: np.ndarray, noise_rng: np.random.Generator) -> np.ndarray:
    """Forward synthetic C-41 negative with orange mask, channel gammas, dye crosstalk, and slight nonlinearity."""
    log_h = np.log10(np.clip(lin_srgb, 1e-4, 1.0))
    # Channel sensitometry (D_anal = offset + gamma * log10(H) + curvature)
    gamma = np.array([0.58, 0.65, 0.74], dtype=np.float64)
    offset = np.array([1.28, 1.36, 1.48], dtype=np.float64)
    d_anal = offset + gamma * log_h + 0.035 * (log_h ** 2)
    # Dye cross-absorption (analytical -> integral density)
    crosstalk = np.array([
        [0.88, 0.10, 0.02],
        [0.08, 0.84, 0.08],
        [0.03, 0.14, 0.83],
    ], dtype=np.float64)
    d_int = np.maximum(0.02, d_anal @ crosstalk.T)
    lin_neg = base * np.power(10.0, -d_int)
    noise = noise_rng.normal(0.0, 0.0005, size=lin_neg.shape)
    return np.clip(lin_neg + noise, 1e-5, 1.0)


def _render_colorchecker_negative_tif(
    path: Path,
    base: np.ndarray,
    seed: int,
) -> tuple[Path, list[tuple[float, float]]]:
    rng = np.random.default_rng(seed)
    ref_lin = col.colorchecker_reference_linear()
    cell = 60
    pad = 40
    h, w = 4 * cell + 2 * pad, 6 * cell + 2 * pad
    canvas = np.full((h, w, 3), 0.015, dtype=np.float64)  # dark border around chart
    idx = 0
    for r in range(4):
        for c in range(6):
            y0, y1 = pad + r * cell + 4, pad + (r + 1) * cell - 4
            x0, x1 = pad + c * cell + 4, pad + (c + 1) * cell - 4
            patch_lin = np.broadcast_to(ref_lin[idx], (y1 - y0, x1 - x0, 3)).copy()
            canvas[y0:y1, x0:x1] = _simulate_c41_negative(patch_lin, base, rng)
            idx += 1
    tif.imwrite(path, np.rint(np.clip(canvas, 0.0, 1.0) * 65535.0).astype(np.uint16), photometric="rgb")
    corners = [
        (float(pad), float(pad)),
        (float(pad + 6 * cell), float(pad)),
        (float(pad + 6 * cell), float(pad + 4 * cell)),
        (float(pad), float(pad + 4 * cell)),
    ]
    return path, corners


def test_colorchecker_calibration_fit_evaluate_and_density_engine_grade(tmp_path):
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank_tif = tmp_path / "blank_base.tif"
    blank_img = np.broadcast_to(base, (120, 160, 3)).copy()
    tif.imwrite(blank_tif, np.rint(blank_img * 65535.0).astype(np.uint16), photometric="rgb")

    train_tif, corners = _render_colorchecker_negative_tif(tmp_path / "chart_train.tif", base, seed=11)
    val_tif, val_corners = _render_colorchecker_negative_tif(tmp_path / "chart_val.tif", base, seed=99)

    base_info = cal.sample_film_base_roi(blank_tif)
    np.testing.assert_allclose(base_info["dmin"], base, atol=1e-3)

    train_patches, _ = cal.sample_colorchecker_patches(train_tif, corners)
    val_patches, _ = cal.sample_colorchecker_patches(val_tif, val_corners)

    prof_lin = cal.fit_calibration_profile(train_patches, base_info["dmin"], model="matrix3x3", film_stock="Fuji C400")
    prof_poly = cal.fit_calibration_profile(train_patches, base_info["dmin"], model="poly2", film_stock="Fuji C400")

    eval_lin = cal.evaluate_calibration_patches(val_patches, prof_lin)
    eval_poly = cal.evaluate_calibration_patches(val_patches, prof_poly)
    assert eval_lin["mean_de00"] < 3.0
    assert eval_poly["mean_de00"] < 1.0
    assert eval_poly["mean_de00"] < eval_lin["mean_de00"]

    calib_file = cal.save_calibration_profile(prof_poly, tmp_path / "c400_5d2.filmdesk_calib.json")
    loaded = cal.load_calibration_profile(calib_file)
    assert loaded["model"] == "poly2"
    report_md = cal.format_calibration_report_md(loaded, prof_poly["train_metrics"] | {"per_patch": eval_poly["per_patch"]}, eval_poly)
    assert "CIEDE2000" in report_md and "Dark Skin" in report_md

    # Grade the validation chart TIFF through density_engine using the saved calibration profile
    out_tif = tmp_path / "graded_calibrated.tif"
    grade_res = density.grade_with_density_engine(
        val_tif,
        output_path=out_tif,
        calibration_profile=calib_file,
    )
    assert grade_res["engine"] == "calibrated"
    assert grade_res["roll_lock_mode"] == "calibrated"
    recipe = json.loads(Path(grade_res["recipe_path"]).read_text(encoding="utf-8"))
    assert recipe["engine"] == "calibrated"
    assert recipe["calibration_profile"]["model"] == "poly2"
    assert recipe["calibration_profile"]["metadata"]["film_stock"] == "Fuji C400"

    # Verify graded output pixels match ColorChecker reference closely
    graded_srgb = tif.imread(out_tif).astype(np.float64) / 65535.0
    graded_lin = col.srgb_to_linear(graded_srgb)
    # Sample patch medians for patch 0 (Dark Skin) and patch 18 (White 9.5)
    p0_lin = np.median(graded_lin[40 + 15 : 40 + 45, 40 + 15 : 40 + 45].reshape(-1, 3), axis=0)
    p18_lin = np.median(graded_lin[40 + 3 * 60 + 15 : 40 + 3 * 60 + 45, 40 + 15 : 40 + 45].reshape(-1, 3), axis=0)
    p0_lab = col.srgb_linear_to_lab(p0_lin)
    p18_lab = col.srgb_linear_to_lab(p18_lin)
    ref_lab = col.colorchecker_reference_lab()
    assert float(col.ciede2000(p0_lab, ref_lab[0])) < 1.0
    assert float(col.ciede2000(p18_lab, ref_lab[18])) < 1.0


def test_cli_calibrate_and_evaluate_subcommands(tmp_path):
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank_tif = tmp_path / "blank.tif"
    tif.imwrite(blank_tif, np.rint(np.broadcast_to(base, (80, 80, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    train_tif, corners = _render_colorchecker_negative_tif(tmp_path / "train.tif", base, seed=7)
    val_tif, val_corners = _render_colorchecker_negative_tif(tmp_path / "val.tif", base, seed=13)

    corners_str = ";".join(f"{x},{y}" for x, y in corners)
    val_corners_str = ";".join(f"{x},{y}" for x, y in val_corners)
    calib_out = tmp_path / "c400.filmdesk_calib.json"
    engine_dir = Path(__file__).resolve().parents[1]

    res_cal = subprocess.run(
        [
            sys.executable,
            "main.py",
            "calibrate",
            "--base", str(blank_tif),
            "--chart", str(train_tif),
            "--corners", corners_str,
            "--val-chart", str(val_tif),
            "--val-corners", val_corners_str,
            "--model", "poly2",
            "--film", "Fuji C400",
            "--camera", "Canon EOS 5D Mark II",
            "--out", str(calib_out),
        ],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res_cal.stdout)
    assert payload["ok"] is True
    assert payload["validation_metrics"]["mean_de00"] < 1.0
    assert Path(payload["report_file"]).is_file()

    res_eval = subprocess.run(
        [
            sys.executable,
            "main.py",
            "evaluate",
            "--calib", str(calib_out),
            "--chart", str(val_tif),
            "--corners", val_corners_str,
        ],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    eval_payload = json.loads(res_eval.stdout)
    assert eval_payload["mean_de00"] < 1.0
    assert len(eval_payload["per_patch"]) == 24

    # Identical train and validation chart SHA-256 must be rejected
    res_dup = subprocess.run(
        [
            sys.executable,
            "main.py",
            "calibrate",
            "--base", str(blank_tif),
            "--chart", str(train_tif),
            "--corners", corners_str,
            "--val-chart", str(train_tif),
            "--out", str(tmp_path / "dup.filmdesk_calib.json"),
        ],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
    )
    assert res_dup.returncode != 0


def test_r2_desktop_http_calibration_parity_strict_validation_and_xdr_guard(tmp_path):
    """R2 Acceptance 1: Desktop HTTP SDR output matches Python pixel-for-pixel; bad configs fail cleanly."""
    from fastapi.testclient import TestClient
    from filmdesk_engine.runtime import FilmDeskEngine
    from filmdesk_engine.server import create_app

    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    blank_tif = tmp_path / "blank.tif"
    tif.imwrite(blank_tif, np.rint(np.broadcast_to(base, (80, 80, 3)) * 65535.0).astype(np.uint16), photometric="rgb")
    train_tif, corners = _render_colorchecker_negative_tif(tmp_path / "train.tif", base, seed=21)
    val_tif, _ = _render_colorchecker_negative_tif(tmp_path / "val.tif", base, seed=22)

    base_info = cal.sample_film_base_roi(blank_tif)
    train_patches, _ = cal.sample_colorchecker_patches(train_tif, corners)
    prof = cal.fit_calibration_profile(train_patches, base_info["dmin"], model="poly2", film_stock="Fuji C400")
    calib_file = cal.save_calibration_profile(prof, tmp_path / "c400.filmdesk_calib.json")

    py_out = tmp_path / "py_calibrated.tif"
    density.grade_with_density_engine(val_tif, output_path=py_out, calibration_profile=calib_file)

    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    eng.last_mosaic_path = str(val_tif)
    with TestClient(create_app(eng, "tok")) as client:
        client.headers.update({"X-Desk": "tok"})

        # Missing or corrupt calibration profile must fail with 400 (never silently fall back)
        assert client.post("/api/color/calibration-profile", json={"path": str(tmp_path / "missing.json")}).status_code == 400
        bad_file = tmp_path / "corrupt.json"
        bad_file.write_text('{"model": "unknown"}', encoding="utf-8")
        assert client.post("/api/color/calibration-profile", json={"path": str(bad_file)}).status_code == 400
        # Unknown payload field must be rejected (422), never silently ignored
        assert client.post("/api/darktable/grade", json={"unknown_extra": 123}).status_code == 422

        # Activate valid profile via HTTP, grade via HTTP, verify pixel-exact parity with Python
        res_set = client.post("/api/color/calibration-profile", json={"path": str(calib_file)})
        assert res_set.status_code == 200 and res_set.json()["calibration_profile_sha256"]

        res_grade = client.post("/api/darktable/grade", json={"output_format": "tiff16"})
        assert res_grade.status_code == 200
        g = res_grade.json()
        assert g["engine"] == "calibrated"
        assert g["calibration_sha256"] == res_set.json()["calibration_profile_sha256"]
        np.testing.assert_array_equal(tif.imread(g["output"]), tif.imread(py_out))

        # Exporting JPEG of the same preset must not overwrite the TIFF's .recipe.json
        res_jpg = client.post("/api/darktable/grade", json={"output_format": "jpeg"})
        assert res_jpg.status_code == 200
        assert Path(g["recipe_path"]).name.endswith(".tif.recipe.json")
        assert Path(res_jpg.json()["recipe_path"]).name.endswith(".jpg.recipe.json")
        assert Path(g["recipe_path"]).is_file() and Path(res_jpg.json()["recipe_path"]).is_file()

        # XDR export while SDR calibration is active must return explicit error (not silent downgrade)
        assert client.post("/api/hdr/export-xdr", json={"peak_nits": 1000, "negative": True}).status_code == 400

        # Clear calibration profile cleanly
        res_clr = client.post("/api/color/calibration-profile", json={"path": None})
        assert res_clr.status_code == 200 and res_clr.json()["calibration_profile_path"] == ""


def test_r2_gphoto_nested_alerts_flat_hash_dmin_preservation_and_blank_guard(tmp_path):
    """R2 Acceptance 2: Nested gphoto meta alerts, flat-field SHA-256 replacement, dmin preservation, blank guard."""
    import os
    from fastapi.testclient import TestClient
    from filmdesk_engine.runtime import FilmDeskEngine
    from filmdesk_engine.server import create_app

    eng = FilmDeskEngine(workspace=tmp_path, initial_mode="idle")
    # Real gphoto.py::info() nested structure
    eng.meta = {
        "model": "Canon EOS 5D Mark II",
        "fields": {
            "shutterspeed": {"value": "1/30", "choices": ["1/30", "1/15"], "readonly": False, "label": "Shutter Speed"},
            "iso": {"value": "100", "choices": ["100", "200"], "readonly": False, "label": "ISO Speed"},
        },
    }
    flat_file = tmp_path / "flat_field.npy"
    np.save(flat_file, np.ones((16, 16, 3), dtype=np.float32))
    eng.flat_field_path = str(flat_file)

    blank_tif = tmp_path / "blank_base.tif"
    blank_base = np.array([0.80, 0.50, 0.30], dtype=np.float32)
    tif.imwrite(blank_tif, np.rint(np.broadcast_to(blank_base, (120, 120, 3)) * 65535.0).astype(np.uint16), photometric="rgb")

    # Image frame without exposed film border (max is much darker than blank_base)
    h, w = 160, 160
    grad = np.linspace(0.25, 1.35, w, dtype=np.float32)
    img_arr = blank_base[None, None, :] * (10.0 ** (-grad[None, :, None]))
    img_tif = tmp_path / "image_frame.tif"
    tif.imwrite(img_tif, np.rint(np.clip(img_arr, 0.0, 1.0) * 65535.0).astype(np.uint16), photometric="rgb")

    with TestClient(create_app(eng, "tok")) as client:
        client.headers.update({"X-Desk": "tok"})

        # Pure blank frame cannot be used for mode="full"
        assert client.post("/api/color/lock-dmin", json={"source_path": str(blank_tif), "mode": "full"}).status_code == 400

        # Step 1: Lock measured film base on blank frame
        res_dmin = client.post("/api/color/lock-dmin", json={"source_path": str(blank_tif), "mode": "dmin"})
        assert res_dmin.status_code == 200
        np.testing.assert_allclose(res_dmin.json()["locked_dmin_rgb"], [0.80, 0.50, 0.30], atol=1e-3)

        # Step 2: Lock full tone recipe on image frame -> MUST preserve measured blank dmin!
        res_full = client.post("/api/color/lock-dmin", json={"source_path": str(img_tif), "mode": "full"})
        assert res_full.status_code == 200
        body = res_full.json()
        np.testing.assert_allclose(body["locked_dmin_rgb"], [0.80, 0.50, 0.30], atol=1e-3)
        assert body["locked_roll_recipe"]["dmin_source"] == "blank_base.tif"
        assert body["locked_roll_recipe"]["tone_source"] == "image_frame.tif"
        assert client.get("/api/state").json()["roll_lock_warning"] == ""

        # Change nested shutter & ISO -> MUST trigger warning
        eng.meta["fields"]["shutterspeed"]["value"] = "1/15"
        eng.meta["fields"]["iso"]["value"] = "200"
        eng.publish()
        warn = client.get("/api/state").json()["roll_lock_warning"]
        assert "1/30" in warn and "1/15" in warn and "100" in warn and "200" in warn

        # Restore shutter/ISO, replace flat_field.npy with different gain -> SHA-256 mismatch MUST warn
        eng.meta["fields"]["shutterspeed"]["value"] = "1/30"
        eng.meta["fields"]["iso"]["value"] = "100"
        np.save(flat_file, np.full((16, 16, 3), 1.15, dtype=np.float32))
        eng.publish()
        warn_flat = client.get("/api/state").json()["roll_lock_warning"]
        assert "SHA-256" in warn_flat

        # Verify active-master selection prefers newer regular mosaic over older HDR mosaic
        old_hdr = tmp_path / "old_hdr.tif"
        tif.imwrite(old_hdr, np.rint(np.clip(img_arr, 0.0, 1.0) * 65535.0).astype(np.uint16), photometric="rgb")
        os.utime(old_hdr, (1_700_000_000, 1_700_000_000))
        eng.last_hdr_mosaic = str(old_hdr)
        eng.last_mosaic_path = str(img_tif)
        eng.active_mosaic_path = ""
        assert eng._resolve_active_mosaic() == str(img_tif)


def test_r2_cross_exposure_pre_clip_ev_normalization_and_cgats_and_corners(tmp_path):
    """R2 Acceptance 3 & 4: Ideal film ±1 EV pre-clip normalization, CGATS D50->D65, degenerate corners."""
    ref_lin = col.colorchecker_reference_linear()
    base = np.array([0.80, 0.52, 0.32], dtype=np.float64)
    gamma = np.array([0.55, 0.60, 0.63], dtype=np.float64)

    def ideal_film(ev: float) -> np.ndarray:
        dens = 2.0 + gamma[None, :] * np.log10(np.clip((2.0 ** ev) * ref_lin, 1e-5, 100.0))
        return base[None, :] * np.power(10.0, -dens)

    prof = cal.fit_calibration_profile(ideal_film(0.0), base, model="matrix3x3", ridge=0.0)
    eval_m1 = cal.evaluate_calibration_patches(ideal_film(-1.0), prof, exposure_ev_offset=-1.0)
    eval_p1 = cal.evaluate_calibration_patches(ideal_film(+1.0), prof, exposure_ev_offset=+1.0)
    assert eval_m1["mean_de00"] > 10.0
    assert eval_m1["ev_normalized"]["mean_de00"] < 0.01
    assert eval_p1["mean_de00"] > 10.0
    assert eval_p1["ev_normalized"]["mean_de00"] < 0.01
    assert eval_p1["out_of_gamut_patches"] >= 5

    # CGATS D50 Lab loading & Bradford D50->D65 adaptation
    ref_lab_d50 = col.xyz_to_lab(
        col.bradford_adapt_xyz(col.srgb_linear_to_xyz(ref_lin), col.D65_WHITE_XYZ, col.D50_WHITE_XYZ),
        col.D50_WHITE_XYZ,
    )
    cgats_lines = ["CGATS.17", 'DESCRIPTOR "ColorChecker24 D50"', "BEGIN_DATA_FORMAT", "SAMPLE_ID LAB_L LAB_A LAB_B", "END_DATA_FORMAT", "BEGIN_DATA"]
    for i, (L, a, b) in enumerate(ref_lab_d50, 1):
        cgats_lines.append(f"{i} {L:.4f} {a:.4f} {b:.4f}")
    cgats_lines.append("END_DATA")
    cgats_path = tmp_path / "cc24_d50.txt"
    cgats_path.write_text("\n".join(cgats_lines), encoding="utf-8")
    loaded_ref = col.load_colorchecker_reference(cgats_path)
    assert loaded_ref["adaptation_method"] == "Bradford_D50_to_D65"
    np.testing.assert_allclose(loaded_ref["ref_lab_d65"], col.colorchecker_reference_lab(), atol=1e-2)

    # Degenerate / coincident / counter-clockwise corners must raise ValueError
    chart_tif, corners = _render_colorchecker_negative_tif(tmp_path / "chart.tif", base, seed=3)
    with pytest.raises(ValueError):
        cal.sample_colorchecker_patches(chart_tif, [(100.0, 100.0)] * 4)
    with pytest.raises(ValueError):
        cal.sample_colorchecker_patches(chart_tif, list(reversed(corners)))
