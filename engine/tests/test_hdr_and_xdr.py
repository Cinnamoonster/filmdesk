"""Radiometric, format, and runtime regression tests for bracket HDR and PQ export."""
from __future__ import annotations

import json
import struct
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest
import tifffile as tif
from fastapi.testclient import TestClient

from filmdesk_engine.camera.base import CaptureResult
from filmdesk_engine.camera.gphoto import GPhotoCamera
from filmdesk_engine.camera.shutter import plan_shutter_brackets
from filmdesk_engine.color import xdr
from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.server import create_app
from filmdesk_engine.stitch import hdr, mosaic


@pytest.fixture(autouse=True)
def no_optional_encoder(monkeypatch):
    monkeypatch.setattr(xdr.shutil, 'which', lambda _name: None)


def test_shutter_brackets_use_actual_camera_seconds():
    choices = ['1/1600', '1/400', '1/100', '1/25', '0.16']
    steps = plan_shutter_brackets('1/100', choices, count=5, step_ev=2)
    assert [s.target_ev for s in steps] == [0, -4, -2, 2, 4]
    assert [s.seconds for s in steps] == pytest.approx([.01, .000625, .0025, .04, .16])
    assert [s.suffix for s in steps] == ['', '_ev-4', '_ev-2', '_ev+2', '_ev+4']
    assert plan_shutter_brackets('1/100', choices, count=1)[0].seconds == .01
    with pytest.raises(ValueError):
        plan_shutter_brackets('1/100', ['1/100'], count=3)
    with pytest.raises(ValueError):
        plan_shutter_brackets('Bulb', choices, count=3)


def test_linear_merge_recovers_highlights_and_shadows():
    scene = np.array([.001, .02, .18, .75, 2.5], np.float32)[None, :, None]
    scene = np.repeat(scene, 3, axis=2)
    times = [1, .25, 4]
    frames = [(np.rint(np.clip(scene * sec, 0, 1) * 65535).astype(np.uint16), sec) for sec in times]
    merged = hdr.merge_bracket_linear(frames)
    assert merged.dtype == np.float32
    np.testing.assert_allclose(merged, scene, atol=4e-5)
    assert merged.max() > 2
    # Absolute exposure units do not change the radiance relative to the base.
    np.testing.assert_allclose(hdr.merge_bracket_linear([(im, t * .01) for im, t in frames]), merged)


def test_linear_merge_fallbacks_and_channel_saturation():
    dark = [(np.full((2, 2, 3), n, np.uint16), sec) for n, sec in [(100, 1), (25, .25), (500, 4)]]
    np.testing.assert_allclose(hdr.merge_bracket_linear(dark), 500 / 65535 / 4)
    clipped = [(np.full((2, 2, 3), 65535, np.uint16), sec) for sec in [1, .25, 4]]
    np.testing.assert_allclose(hdr.merge_bracket_linear(clipped), 4)
    scene = np.broadcast_to(np.array([2.5, .1, .01], np.float32), (2, 2, 3))
    frames = [(np.rint(np.clip(scene * sec, 0, 1) * 65535).astype(np.uint16), sec) for sec in [1, .25, 4]]
    np.testing.assert_allclose(hdr.merge_bracket_linear(frames), scene, atol=4e-5)


@pytest.mark.parametrize('seconds', [0, -1, float('nan'), float('inf')])
def test_invalid_hdr_seconds(seconds):
    with pytest.raises(ValueError):
        hdr.merge_bracket_linear([(np.zeros((2, 2, 3), np.uint16), seconds)])


def test_invalid_hdr_images():
    with pytest.raises(ValueError):
        hdr.merge_bracket_linear([])
    with pytest.raises(ValueError):
        hdr.merge_bracket_linear([(np.zeros((2, 2, 3), np.float32), 1)])
    with pytest.raises(ValueError):
        hdr.merge_bracket_linear([(np.zeros((2, 2, 3), np.uint16), 1), (np.zeros((3, 2, 3), np.uint16), 4)])


def _texture():
    rng = np.random.default_rng(51)
    base = rng.uniform(.2, 2.5, (620, 920, 3)).astype(np.float32)
    base = cv.GaussianBlur(base, (5, 5), 1.1)
    for _ in range(180):
        x, y = rng.integers([20, 20], [900, 600]).tolist()
        cv.circle(base, (x, y), int(rng.integers(4, 18)), tuple(rng.uniform(.1, 3.0, 3)), 2)
    return base


def test_float32_rigid_stitch_preserves_radiance(tmp_path):
    base = _texture()
    h, w = 480, 600
    origins = [(30, 30), (280, 65)]
    angles = [0, np.deg2rad(1.2)]
    lines = ['dim = 2']
    for i, ((x, y), angle) in enumerate(zip(origins, angles), 1):
        transform = np.column_stack((mosaic._rot_mat(angle), [x, y]))
        tile = cv.warpAffine(base, transform, (w, h), flags=cv.INTER_LANCZOS4 | cv.WARP_INVERSE_MAP)
        tif.imwrite(tmp_path / f'tile_{i:03}.tif', tile, photometric='rgb', metadata=None)
        lines.append(f'tile_{i:03}.tif; ; ({x - 30}, {y - 30})')
    (tmp_path / 'TileConfiguration.txt').write_text('\n'.join(lines))
    output = mosaic.stitch_tiff_folder(tmp_path, notify=lambda _: None)
    with tif.TiffFile(output) as f:
        assert f.pages[0].dtype == np.float32
        assert f.pages[0].sampleformat == 3
        assert f.pages[0].compression == 1
        assert f.byteorder == '<'
    result = tif.imread(output)
    assert result.shape[1] > 840 and result.shape[0] > 510
    assert result.max() > 2 and result.min() >= 0
    # Identity strip blending must retain fractional and >65535 float values.
    im = np.full((256, 256, 3), 70000.125, dtype=np.float32)
    strips = mosaic._blend_strips_rigid([im], np.zeros(1), np.zeros((1, 2)), 256, 256, 128, lambda _: None)
    joined = np.frombuffer(b''.join(strips), dtype='<f4').reshape(im.shape)
    np.testing.assert_allclose(joined, im, atol=.02, rtol=0)


def test_mixed_tile_dtypes_rejected(tmp_path):
    for i, dtype in enumerate((np.uint16, np.float32), 1):
        tif.imwrite(tmp_path / f'tile_{i:03}.tif', np.ones((256, 256, 3), dtype), photometric='rgb')
    (tmp_path / 'TileConfiguration.txt').write_text('dim = 2\ntile_001.tif; ; (0, 0)\ntile_002.tif; ; (100, 0)')
    with pytest.raises(ValueError, match='dtype'):
        mosaic._read_tiles(tmp_path.resolve())


def _png_chunks(path):
    data = Path(path).read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    chunks = []
    offset = 8
    while offset < len(data):
        size = struct.unpack_from('>I', data, offset)[0]
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + size]
        crc = struct.unpack_from('>I', data, offset + 8 + size)[0]
        assert crc == zlib.crc32(kind + payload) & 0xFFFFFFFF
        chunks.append((kind, payload))
        offset += size + 12
    assert offset == len(data) and chunks[-1][0] == b'IEND'
    return chunks


def _pq_decode(encoded):
    p = (encoded.astype(np.float64) / 65535) ** (32 / 2523)
    return 10000 * (np.maximum(p - 3424 / 4096, 0) / (2413 / 128 - 2392 / 128 * p)) ** (16384 / 2610)


@pytest.mark.parametrize('peak', [1000, 1600])
@pytest.mark.parametrize('dtype', [np.float32, np.uint16])
def test_xdr_png_metadata_and_real_highlights(tmp_path, peak, dtype):
    transmission = np.geomspace(.008, .85, 400, dtype=np.float32)
    film = np.broadcast_to(transmission[None, :, None] * np.array([1, .65, .4]), (128, 400, 3)).copy()
    film[:8] = 0  # Empty mosaic border must not become an inverted white flare.
    film[8:16] = 1  # Clipped light table must not bias the Dmin estimate.
    film[20:24, 20:24] = np.array([1, .65, .4]) * .0003  # Small specular highlight.
    pixels = np.rint(film * 65535).astype(dtype) if dtype == np.uint16 else film.astype(dtype)
    source = tmp_path / 'negative.tif'
    tif.imwrite(source, pixels, photometric='rgb')
    result = xdr.export_xdr_pq_png(source, peak_nits=peak)
    chunks = _png_chunks(result['xdr_png'])
    tags = dict(chunks)
    assert [kind for kind, _ in chunks][:4] == [b'IHDR', b'cICP', b'cLLI', b'mDCV']
    assert tags[b'cICP'] == b'\x09\x10\x00\x01'
    assert tags[b'IHDR'][8:10] == bytes([16, 2])
    assert tags[b'cLLI'] == struct.pack('>II', peak * 10000, 3045000)
    assert struct.unpack('>8H2I', tags[b'mDCV']) == (35400, 14600, 8500, 39850, 6550, 2300, 15635, 16450, peak * 10000, 1)
    rgb = cv.imread(result['xdr_png'], cv.IMREAD_UNCHANGED)[..., ::-1]
    assert rgb.dtype == np.uint16
    assert (rgb / 65535 > .58).any()
    nits = _pq_decode(rgb)
    assert nits.max() > 400
    assert nits.max() <= peak + 1
    assert np.max(nits[:8]) < .001
    assert result['dmin_rgb'][0] < .9
    assert result['xdr_avif'] == ''


def test_positive_pq_absolute_white_and_rgb_order(tmp_path):
    image = np.ones((32, 32, 3), np.float32)
    image[:, 16:] = [4, 0, 0]
    tif.imwrite(tmp_path / 'positive.tif', image, photometric='rgb')
    result = xdr.export_xdr_pq_png(tmp_path / 'positive.tif', negative=False)
    rgb = cv.imread(result['xdr_png'], cv.IMREAD_UNCHANGED)[..., ::-1]
    nits = _pq_decode(rgb)
    np.testing.assert_allclose(nits[:, :16], 203, atol=.05)
    assert np.all(nits[:, 16:, 0] > nits[:, 16:, 1])
    assert np.all(nits[:, 16:, 1] > nits[:, 16:, 2])
    assert nits[:, 16:, 0].max() > 400
    np.testing.assert_allclose(xdr._pq_encode(np.array([100, 1000, 10000])), [.50807842, .75182710, 1], atol=1e-7)


@pytest.mark.parametrize('peak', [203, 0, 10001, float('nan')])
def test_invalid_xdr_peak(tmp_path, peak):
    with pytest.raises(ValueError):
        xdr.export_xdr_pq_png(tmp_path / 'missing.tif', peak_nits=peak)


def test_avif_encoder_arguments(tmp_path, monkeypatch):
    source = tmp_path / 'pq.png'
    source.write_bytes(b'png')
    monkeypatch.setattr(xdr.shutil, 'which', lambda _: '/usr/bin/avifenc')
    calls = []
    def encode(args, **kwargs):
        calls.append(args)
        Path(args[-1]).write_bytes(b'fake-avif')
    monkeypatch.setattr(xdr.subprocess, 'run', encode)
    result = xdr.export_xdr_avif(source)
    assert result.read_bytes() == b'fake-avif'
    assert calls[0][1:10] == ['--depth', '10', '--cicp', '9/16/0', '--range', 'full', '-q', '85', str(source)]


def test_engine_bracket_capture_resume_and_undo(tmp_path):
    engine = FilmDeskEngine(workspace=tmp_path)
    engine.handle_command({'cmd': 'start', 'bracket_count': 3, 'bracket_step_ev': 2})
    engine.handle_command({'cmd': 'snap'})
    engine.step()
    rec = engine.history[0]
    assert len(rec['brackets']) == 3
    folder = engine.out
    persisted = json.loads((folder / 'shots.json').read_text())
    assert persisted[0]['brackets'] == rec['brackets']
    meta = json.loads((folder / 'session.json').read_text())
    assert meta['bracket_count'] == 3 and meta['bracket_step_ev'] == 2
    assert engine.packet['bracket_count'] == 3
    resumed = FilmDeskEngine(workspace=tmp_path)
    resumed.handle_command({'cmd': 'resume', 'path': str(folder)})
    assert resumed.bracket_count == 3
    # Exercise RAW + JPEG retention too, independently of simulator's JPEG-only capture.
    names = []
    for shot in resumed.history[0]['brackets']:
        jpg = shot['file']
        raw = Path(jpg).with_suffix('.CR2').name
        (folder / raw).write_bytes(b'raw-retention-fixture')
        shot['file'], shot['jpeg'] = raw, jpg
        names += [raw, jpg]
    resumed.handle_command({'cmd': 'undo'})
    assert resumed.history == []
    for name in names:
        assert not (folder / name).exists()
        assert len(list(folder.glob(f'retake-*-{name}'))) == 1
    assert json.loads((folder / 'shots.json').read_text()) == []
    resumed.handle_command({'cmd': 'snap'})
    resumed.step()
    assert len(resumed.history[0]['brackets']) == 3


def test_usb_bracket_dispatch_and_progress(tmp_path, monkeypatch):
    engine = FilmDeskEngine(workspace=tmp_path)
    demo = engine.demo
    calls = []
    class Camera:
        def preflight_capture(self):
            return (True, {'verified': True})
        def capture_bracket(self, stem, **kwargs):
            calls.append(kwargs)
            result, records = demo.capture_bracket(stem, kwargs['bracket_count'], kwargs['step_ev'])
            for i, ev in enumerate([0, -2, 2], 1):
                kwargs['on_step'](i, 3, SimpleNamespace(target_ev=ev))
            return result, records
        def preview_jpeg(self):
            return demo.preview_jpeg()
    engine.cam = Camera()
    engine.mode = 'usb'
    engine.handle_command({'cmd': 'start', 'bracket_count': 3})
    monkeypatch.setattr(engine, '_review_jpeg', lambda *_: None)
    engine.handle_command({'cmd': 'snap'})
    engine.step()
    assert calls[0]['preflight_result'] == (True, {'verified': True})
    assert len(engine.history[0]['brackets']) == 3


def test_gphoto_bracket_restores_shutter_on_failure(tmp_path, monkeypatch):
    camera = GPhotoCamera()
    camera._cam = object()
    settings = []
    monkeypatch.setattr(camera, '_pause_liveview_for_capture', lambda: None)
    monkeypatch.setattr(camera, 'set_value', lambda name, value: settings.append(value))
    def capture(_cam, stem, _pair):
        if '_ev' in stem.name:
            raise RuntimeError('simulated transfer failure')
        return CaptureResult(stem.with_suffix('.CR2'), None, True)
    monkeypatch.setattr(camera, '_capture_single_ready', capture)
    with pytest.raises(RuntimeError, match='transfer'):
        camera.capture_bracket(tmp_path / 'tile', preflight_result=(False, {
            'shutterspeed': {'value': '1/100', 'choices': ['1/400', '1/100', '1/25']}}))
    assert settings == ['1/400', '1/100']


def test_gphoto_bracket_quarantines_partial_shots_and_retries_busy_shutter(tmp_path, monkeypatch):
    camera = GPhotoCamera()
    camera._cam = object()
    monkeypatch.setattr(camera, '_pause_liveview_for_capture', lambda: None)
    monkeypatch.setattr(camera, '_settle_camera', lambda _d=0.0: None)
    monkeypatch.setattr(camera, 'set_value', lambda name, value: value)

    def capture_fail_third(_cam, stem, _pair, **_kw):
        if '+2' in stem.name:
            raise RuntimeError('simulated 3/3 USB stall')
        cr2 = stem.with_suffix('.CR2')
        jpg = stem.with_suffix('.JPG')
        cr2.write_bytes(b'partial-cr2')
        jpg.write_bytes(b'partial-jpg')
        return CaptureResult(cr2, jpg, True)

    monkeypatch.setattr(camera, '_capture_single_ready', capture_fail_third)
    with pytest.raises(RuntimeError, match='incomplete-'):
        camera.capture_bracket(
            tmp_path / 'tile_001',
            bracket_count=3,
            step_ev=2.0,
            preflight_result=(True, {'shutterspeed': {'value': '1/10', 'choices': ['1/40', '1/10', '0.4']}}),
        )
    # Original tile_001.* must be cleared (renamed to incomplete-*) so retry is unblocked,
    # while all 4 partial files remain safely preserved on disk!
    assert not (tmp_path / 'tile_001.CR2').exists()
    assert not (tmp_path / 'tile_001_ev-2.CR2').exists()
    quarantined = sorted(p.name for p in tmp_path.glob('incomplete-*'))
    assert len(quarantined) == 4


def test_hdr_process_decodes_all_brackets_and_single_tile(tmp_path, monkeypatch):
    base = np.clip(_texture() / 4, 0, .9)
    records = []
    decoded = {}
    for index, x in enumerate((0, 250), 1):
        name = f'tile_{index:03}.CR2'
        rec = {'file': name, 'pos': [x / 600 * 18, 0]}
        tile = base[:480, x:x + 600]
        entries = []
        for suffix, sec in ([('', 1), ('_ev-2', .25), ('_ev+2', 4)] if index == 1 else [('', 1)]):
            file = f'tile_{index:03}{suffix}.CR2'
            (tmp_path / file).write_bytes(b'raw-fixture')
            decoded[file] = np.rint(np.clip(tile * sec, 0, 1) * 65535).astype(np.uint16)
            entries.append({'file': file, 'seconds': sec})
        if index == 1:
            rec['brackets'] = entries
        records.append(rec)
    (tmp_path / 'shots.json').write_text(json.dumps(records))
    (tmp_path / 'plan.json').write_text(json.dumps({'mm': 18, 'scan_mode': 'free'}))
    calls = []
    master = tmp_path / 'flat_field.npy'
    np.save(master, np.full((16, 16, 3), 1.25, np.float32))
    def decode(path, expected_size=None, flat_field=None):
        # Flat-field MUST NOT be applied before HDR saturation detection / bracket fusion.
        assert flat_field is None
        calls.append(path.name)
        return decoded[path.name]
    monkeypatch.setattr(hdr, 'decode_linear_frame', decode)
    result = hdr.process_hdr_stitch(tmp_path, notify=lambda _: None, flat_field_path=master)
    assert set(calls) == set(decoded) and len(calls) == 4
    mosaic_arr = tif.imread(result['hdr_mosaic'])
    assert mosaic_arr.dtype == np.float32
    assert float(mosaic_arr[mosaic_arr > 0].mean()) > float(base[:480, :850].mean()) * 1.15
    assert Path(result['xdr_png']).is_file()
    assert Path(result['hdr_mosaic']).name == 'mosaic_hdr_linear.tif'


def test_xdr_http_export_auth_options_and_state(tmp_path):
    engine = FilmDeskEngine(workspace=tmp_path, initial_mode='idle')
    source = tmp_path / 'linear.tif'
    tif.imwrite(source, np.full((32, 32, 3), 4, np.float32), photometric='rgb')
    engine.last_hdr_mosaic = str(source)
    with TestClient(create_app(engine, 'secret')) as client:
        assert client.post('/api/hdr/export-xdr', json={}).status_code == 403
        headers = {'X-Desk': 'secret'}
        response = client.post('/api/hdr/export-xdr', headers=headers, json={'peak_nits': 1600, 'negative': False})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result['peak_nits'] == 1600 and result['max_content_nits'] > 500
        assert engine.get_packet()['last_xdr_png'] == result['xdr_png']
        assert engine.joining is False
        assert client.post('/api/hdr/export-xdr', headers=headers, json={'peak_nits': 10001}).status_code == 422
        engine.joining = True
        assert client.post('/api/hdr/export-xdr', headers=headers, json={}).status_code == 409
        engine.joining = False


def test_hdr_background_state_and_blocked_session_mutations(tmp_path, monkeypatch):
    import threading
    import filmdesk_engine.runtime as runtime
    engine = FilmDeskEngine(workspace=tmp_path)
    started, release = threading.Event(), threading.Event()
    def process(folder, notify, peak_nits, **options):
        assert peak_nits == 1600
        started.set()
        assert release.wait(5)
        return {'hdr_mosaic': 'hdr.tif', 'xdr_png': 'pq.png', 'xdr_avif': ''}
    monkeypatch.setattr(runtime, 'process_hdr_stitch', process)
    engine._run_stitch_async('hdr_stitch', tmp_path, peak_nits=1600)
    assert started.wait(2)
    try:
        assert engine.joining
        for action in ('snap', 'start', 'undo'):
            with pytest.raises(ValueError):
                engine.handle_command({'cmd': action})
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while engine.joining and time.monotonic() < deadline:
        time.sleep(.01)
    assert not engine.joining
    assert engine.last_hdr_mosaic == 'hdr.tif'
    assert engine.get_packet()['last_xdr_png'] == 'pq.png'


def test_float32_bigtiff_selected_above_38gb(tmp_path, monkeypatch):
    tile = np.zeros((256, 256, 3), np.float32)
    monkeypatch.setattr(mosaic, '_read_tiles', lambda _: (['a', 'b'], np.zeros((2, 2)), [tile, tile], None))
    monkeypatch.setattr(mosaic, '_solve_rigid_poses', lambda *a, **k: (np.zeros(2), np.zeros((2, 2))))
    monkeypatch.setattr(mosaic, '_compute_canvas_bounds', lambda *a: (16000, 20000, np.zeros((2, 2))))
    monkeypatch.setattr(mosaic.shutil, 'disk_usage', lambda _: SimpleNamespace(free=10_000_000_000))
    class StopBeforeAllocation(Exception):
        pass
    def write(*args, **kwargs):
        assert kwargs['bigtiff'] is True
        assert kwargs['dtype'] == np.dtype('<f4')
        assert kwargs['shape'] == (20000, 16000, 3)
        raise StopBeforeAllocation
    monkeypatch.setattr(mosaic.tif, 'imwrite', write)
    with pytest.raises(StopBeforeAllocation):
        mosaic.stitch_tiff_folder(tmp_path, notify=lambda _: None)


def test_export_refuses_concurrent_camera_operation(tmp_path):
    engine = FilmDeskEngine(workspace=tmp_path)
    with engine.operation_lock:
        with pytest.raises(RuntimeError, match='相机'):
            engine.export_current_xdr()
    assert not engine.joining


def test_optional_avif_failure_preserves_png(tmp_path, monkeypatch):
    source = tmp_path / 'linear.tif'
    tif.imwrite(source, np.full((32, 32, 3), .2, np.float32), photometric='rgb')
    def fail(*_args):
        raise OSError('encoder unavailable')
    monkeypatch.setattr(xdr, 'export_xdr_avif', fail)
    result = xdr.export_xdr_pq_png(source, negative=False)
    assert Path(result['xdr_png']).is_file()
    assert result['xdr_avif'] == ''
    assert 'encoder unavailable' in result['avif_error']


def test_hdr_command_uses_source_session_scan_mode(tmp_path, monkeypatch):
    engine = FilmDeskEngine(workspace=tmp_path)
    engine.handle_command({'cmd': 'start', 'scan_mode': 'free'})
    engine.handle_command({'cmd': 'snap'})
    engine.step()
    engine.handle_command({'cmd': 'snap', 'force': True})
    engine.step()
    folder = engine.out
    shots = json.loads((folder / 'shots.json').read_text())
    for rec in shots:
        rec['file'] = Path(rec['file']).with_suffix('.CR2').name
        (folder / rec['file']).write_bytes(b'raw')
    (folder / 'shots.json').write_text(json.dumps(shots))
    engine.scan_mode = 'grid'
    calls = []
    monkeypatch.setattr(engine, '_run_stitch_async', lambda *a, **kw: calls.append((a, kw)))
    engine.handle_command({'cmd': 'hdr_stitch', 'path': str(folder), 'peak_nits': 1600})
    assert calls[0] == (('hdr_stitch', folder), {'peak_nits': 1600.0})


def test_hdr_float32_above_unity_dmin_preserved_in_xdr_and_darktable(tmp_path):
    from filmdesk_engine.color.darktable import estimate_negadoctor_params
    from filmdesk_engine.session import inspect_session

    # Simulate 32-bit HDR merged negative normalized to +1.5 EV boosted 0 EV base:
    # film base recovered by -2 EV sits around [2.8, 1.82, 1.12] (> 1.5!)
    grad = np.geomspace(0.02, 2.8, 320, dtype=np.float32)
    film = np.broadcast_to(grad[None, :, None] * np.array([1.0, 0.65, 0.40], np.float32), (200, 320, 3)).copy()
    film[:8] = 0.0
    hdr_dir = tmp_path / 'hdr-20261211-test'
    hdr_dir.mkdir()
    hdr_tif = hdr_dir / 'mosaic_hdr_linear.tif'
    tif.imwrite(hdr_tif, film, photometric='rgb')

    xdr_res = xdr.export_xdr_pq_png(hdr_tif, peak_nits=1000)
    assert xdr_res['dmin_rgb'][0] > 2.2
    est = estimate_negadoctor_params(hdr_tif, preset_id='auto_color')
    assert est['dmin_rgb'][0] > 2.2

    # Session inspection must recognize hdr-*/mosaic_hdr_linear.tif as stitched and validate bracket files
    (tmp_path / 'plan.json').write_text(json.dumps({'fmt': '135', 'mm': 18.0, 'scan_mode': 'free', 'points': [[0, 0]]}))
    (tmp_path / 'tile_001.CR2').write_bytes(b'raw0')
    (tmp_path / 'tile_001_ev-2.CR2').write_bytes(b'raw-2')
    (tmp_path / 'tile_002.CR2').write_bytes(b'raw2')
    (tmp_path / 'shots.json').write_text(json.dumps([
        {'file': 'tile_001.CR2', 'pos': [0, 0], 'after': 'OK', 'brackets': [
            {'file': 'tile_001.CR2', 'seconds': 0.3},
            {'file': 'tile_001_ev-2.CR2', 'seconds': 0.08},
            {'file': 'tile_001_ev+2.CR2', 'seconds': 1.3},
        ]},
        {'file': 'tile_002.CR2', 'pos': [8, 0], 'after': 'OK'},
    ]))
    summary_missing = inspect_session(tmp_path)
    assert summary_missing is not None
    assert summary_missing.has_mosaic is True
    assert summary_missing.status == 'broken'
    assert any('tile_001_ev+2.CR2' in w for w in summary_missing.warnings)

    (tmp_path / 'tile_001_ev+2.CR2').write_bytes(b'raw+2')
    summary_ok = inspect_session(tmp_path)
    assert summary_ok is not None
    assert summary_ok.status == 'stitched'


def test_xdr_c41_unequal_dye_slopes_and_opaque_holder_frame(tmp_path):
    """Real C-41 negative with unequal R/G/B dye gammas and an opaque plastic film-holder border."""
    h, w = 240, 360
    # Neutral scene exposure E spanning shadows (0.05) -> midtones (0.35) -> bright clouds (1.8)
    ex = np.geomspace(0.05, 1.8, w, dtype=np.float32)
    scene_e = np.broadcast_to(ex[None, :], (h, w))
    # C-41 orange base Dmin and unequal dye slopes (gamma_R=0.52, gamma_G=0.66, gamma_B=0.84)
    dmin = np.array([0.86, 0.92, 0.33], dtype=np.float32)
    gammas = np.array([0.52, 0.66, 0.84], dtype=np.float32)
    neg = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        neg[:, :, c] = dmin[c] * np.power(scene_e / 0.05, -gammas[c])

    # Surround outer 10% perimeter with opaque black plastic film holder (transmission ~0.0035)
    by, bx = int(h * 0.10), int(w * 0.10)
    holder_px = np.array([0.0036, 0.0036, 0.0011], dtype=np.float32)
    neg[:by, :] = holder_px
    neg[-by:, :] = holder_px
    neg[:, :bx] = holder_px
    neg[:, -bx:] = holder_px

    src = tmp_path / 'c41_with_holder.tif'
    tif.imwrite(src, neg, photometric='rgb')
    res = xdr.export_xdr_pq_png(src, peak_nits=1000.0)
    rgb = cv.imread(res['xdr_png'], cv.IMREAD_UNCHANGED)[..., ::-1]
    nits = _pq_decode(rgb)

    # 1. Opaque plastic film-holder border must be suppressed to darkroom black (NOT 1000-nit glare!)
    assert float(np.median(nits[:by // 2])) < 1.0

    # 2. Central photograph midtones must be properly exposed (NOT crushed to 2 nits by holder!)
    core = nits[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)]
    assert float(np.median(core)) > 25.0

    # 3. High-density clouds inside core must be color-balanced (no 2.3x indigo blue cast!)
    cloud_patch = nits[h // 2, int(w * 0.82)]
    assert 0.80 <= float(cloud_patch[2] / max(cloud_patch[0], 1e-3)) <= 1.25


def test_expanded_film_presets_fuji_c400_and_xdr_preset_sync(tmp_path):
    from filmdesk_engine.color.darktable import FILM_STOCK_PRESETS, estimate_negadoctor_params, list_film_stock_presets

    presets = list_film_stock_presets()
    ids = {p['id'] for p in presets}
    assert len(presets) >= 16
    for expected in ('fuji_c400', 'fuji_superia_400', 'fuji_pro_400h', 'kodak_ultramax_400', 'cinestill_400d', 'kodak_trix_400'):
        assert expected in ids

    grad = np.geomspace(0.03, 0.90, 200, dtype=np.float32)
    neg = np.broadcast_to(grad[None, :, None] * np.array([0.88, 0.92, 0.34], np.float32), (120, 200, 3)).copy()
    src = tmp_path / 'preset_check.tif'
    tif.imwrite(src, neg, photometric='rgb')

    for pid in FILM_STOCK_PRESETS:
        est = estimate_negadoctor_params(src, preset_id=pid)
        assert len(est['params_hex']) == 152

    res_c400 = xdr.export_xdr_pq_png(src, out_png=tmp_path / 'c400.png', peak_nits=1000.0, preset_id='fuji_c400')
    res_bw = xdr.export_xdr_pq_png(src, out_png=tmp_path / 'trix.png', peak_nits=1000.0, preset_id='kodak_trix_400')
    assert Path(res_c400['xdr_png']).is_file()
    bw_rgb = cv.imread(res_bw['xdr_png'], cv.IMREAD_UNCHANGED)[..., ::-1]
    # B&W preset XDR output must have identical R == G == B monochrome code values
    np.testing.assert_allclose(bw_rgb[:, :, 0], bw_rgb[:, :, 1], atol=2)
    np.testing.assert_allclose(bw_rgb[:, :, 1], bw_rgb[:, :, 2], atol=2)


def test_xdr_pedestal_subtraction_delivers_true_darkroom_blacks_not_milky_grey(tmp_path):
    """Real C-41 scans with narrow ~0.85 optical density range must have < 2.5 nit shadows, not ~13 nit grey."""
    h, w = 180, 260
    dmin = np.array([0.50, 0.58, 0.20], dtype=np.float32)
    # Realistic C-41 core optical density spanning 0.08 (shadow fog) to 0.92 (clouds)
    dens_x = np.linspace(0.08, 0.92, w, dtype=np.float32)[None, :, None]
    slopes = np.array([0.82, 1.00, 1.18], dtype=np.float32)[None, None, :]
    neg = np.broadcast_to(dmin[None, None, :] * np.power(10.0, -dens_x * slopes), (h, w, 3)).copy()
    # Add a muted green pine strip in midtones to verify chroma restoration
    neg[60:120, 80:140, 1] *= 0.84

    src = tmp_path / 'realistic_c41.tif'
    tif.imwrite(src, neg, photometric='rgb')
    res = xdr.export_xdr_pq_png(src, peak_nits=1000.0, preset_id='fuji_superia_400')
    rgb = cv.imread(res['xdr_png'], cv.IMREAD_UNCHANGED)[..., ::-1]
    nits = _pq_decode(rgb)
    core_luma = nits[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)] @ np.array([0.2627, 0.6780, 0.0593])

    # Deepest core shadows must drop cleanly into darkroom black (< 2.5 nits), never floating at >10 nits
    assert float(np.percentile(core_luma, 1.0)) < 2.5
    # Bright highlights must still reach ~200+ nits paper white
    assert float(np.percentile(core_luma, 95.0)) > 175.0
    # Green foliage patch must be distinctly greener than red/blue
    pine_nits = nits[90, 110]
    assert pine_nits[1] > pine_nits[0] * 1.25 and pine_nits[1] > pine_nits[2] * 1.25
