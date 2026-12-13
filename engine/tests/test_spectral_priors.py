"""Tests for bundled ColorChecker24 official tables, 52 Apache-2.0 camera SSFs, and spectral unmix priors."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from filmdesk_engine.color import colorimetry as col
from filmdesk_engine.color import spectral_prior as sp


def test_official_colorchecker_before_and_after_2014_references():
    listed = col.list_builtin_colorchecker_references()
    ids = {x["id"] for x in listed}
    assert {"cc24_after2014", "cc24_before2014", "builtin_srgb_nominal_d65"} <= ids

    after = col.load_colorchecker_reference("cc24_after2014")
    before = col.load_colorchecker_reference("cc24_before2014")
    nominal = col.load_colorchecker_reference("builtin_srgb_nominal_d65")

    for ref in (after, before):
        assert ref["ref_lab_d65"].shape == (24, 3)
        assert ref["ref_linear"].shape == (24, 3)
        assert ref["adaptation_method"] == "Bradford_D50_to_D65"
        assert np.isfinite(ref["ref_lab_d65"]).all()

    # Official post-Nov-2014 Lab differs measurably from legacy 8-bit sRGB nominal (Review R2 Sec 5.2)
    de_vs_nom = col.ciede2000(after["ref_lab_d65"], nominal["ref_lab_d65"])
    assert float(np.mean(de_vs_nom)) > 1.0
    assert float(np.max(de_vs_nom)) > 2.5
    # Pre-2014 and Post-2014 also differ measurably
    de_ver = col.ciede2000(after["ref_lab_d65"], before["ref_lab_d65"])
    assert float(np.max(de_ver)) > 1.0


def test_bundled_52_cameras_and_8_illuminants_and_physical_unmix_prior():
    cams = sp.list_camera_ssfs()
    ills = sp.list_illuminants()
    assert len(cams) == 52
    assert len(ills) == 8
    assert all(c["license"] == "Apache-2.0" for c in cams)

    for query in ("Canon EOS 5D Mark II", "Nikon D850", "Sony ILCE-7M4", "Fujifilm X-T4", "Canon EOS R5"):
        assert sp.match_camera_ssf(query) is not None

    prior_white = sp.compute_spectral_unmix_prior("Canon EOS 5D Mark II", "LED-B5")
    prior_rgb = sp.compute_spectral_unmix_prior("Canon EOS 5D Mark II", "LED-RGB1")

    assert prior_white["kind"] == "theoretical_prior"
    assert prior_white["calibrated_on_real_film"] is False
    mat_w = np.asarray(prior_white["density_matrix"], dtype=np.float64)
    mat_rgb = np.asarray(prior_rgb["density_matrix"], dtype=np.float64)
    assert mat_w.shape == (3, 3) and mat_rgb.shape == (3, 3)
    # Neutral-preserving row sums == 1.0
    np.testing.assert_allclose(np.sum(mat_w, axis=1), 1.0, atol=1e-4)
    np.testing.assert_allclose(np.sum(mat_rgb, axis=1), 1.0, atol=1e-4)
    # Diagonal entries > 1.0 (unmixing expands dye separation) and bounded nonlinearity
    assert np.all(np.diag(mat_w) > 1.0)
    assert np.all(np.diag(mat_rgb) > 1.0)
    assert 0.0 < prior_white["nonlinearity_rms_d"] < 0.25
    assert 0.0 < prior_rgb["nonlinearity_rms_d"] < 0.25
    assert not np.allclose(mat_w, mat_rgb)

    with pytest.raises(ValueError):
        sp.compute_spectral_unmix_prior("NonExistent Camera 9999", "LED-B5")
    with pytest.raises(ValueError):
        sp.compute_spectral_unmix_prior("Canon EOS 5D Mark II", "INVALID-LED")


def test_cli_list_priors_and_spectral_prior():
    engine_dir = Path(__file__).resolve().parents[1]
    res_list = subprocess.run(
        [sys.executable, "main.py", "list-priors"],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    listed = json.loads(res_list.stdout)
    assert listed["cameras_count"] == 52
    assert len(listed["illuminants"]) == 8
    assert len(listed["colorchecker_references"]) == 3

    res_sp = subprocess.run(
        [
            sys.executable,
            "main.py",
            "spectral-prior",
            "--camera", "Canon EOS 5D Mark II",
            "--backlight", "LED-B5",
            "--compare", "LED-RGB1",
        ],
        cwd=str(engine_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    comp = json.loads(res_sp.stdout)
    assert comp["primary"]["camera_id"] == "Canon_EOS_5D_Mark_II"
    assert comp["compare"]["backlight_id"] == "LED-RGB1"
