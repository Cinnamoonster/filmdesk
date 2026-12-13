"""FilmDesk Sidecar Engine CLI entry point."""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path

import uvicorn

from filmdesk_engine.camera.gphoto import run_readonly_probe
from filmdesk_engine.runtime import FilmDeskEngine
from filmdesk_engine.server import create_app, generate_token
from filmdesk_engine.stitch import process_linear_stitch, stitch_tiff_folder
from filmdesk_engine.vision.qa import batch_analyze_jpegs


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description="FilmDesk Engine CLI & Local Sidecar")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="启动本地回环引擎服务（供桌面端或开发调试连接）")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=0, help="0 表示自动分配空闲端口")
    p_serve.add_argument("--token", default="", help="鉴权 Token，留空自动生成")
    p_serve.add_argument("--workspace", type=Path, default=None, help="翻拍工作目录")
    p_serve.add_argument("--initial-mode", choices=["idle", "demo"], default="idle", help="未自动连机时的初始状态")
    p_serve.add_argument("--scan-mode", choices=["free", "grid"], default="free", help="默认采集模式：自由边拍边拼 或 固定网格")
    p_serve.add_argument("--auto-usb", action="store_true", help="启动时自动检测并连接已插入的 USB 相机")
    p_serve.add_argument("--watch-stdin", action="store_true", help="父进程关闭 stdin 时自动优雅退出，防止孤儿进程")

    p_probe = sub.add_parser("probe", help="执行只读 USB 相机硬件体检（不触发快门）")
    p_probe.add_argument("--port", default=None)
    p_probe.add_argument("--frames", type=int, default=12)

    p_linear = sub.add_parser("linear", help="对已拍完的 RAW 组执行原生 16-bit 线性解码与试拼")
    p_linear.add_argument("folder", type=Path)

    p_join = sub.add_parser("join", help="对自备 16-bit 无压缩 RGB TIFF 目录执行拼接")
    p_join.add_argument("folder", type=Path)

    p_qa = sub.add_parser("jpeg-qa", help="离线批量分析目录或文件列表中的 JPEG")
    p_qa.add_argument("paths", nargs="+", type=Path)
    p_qa.add_argument("--width-mm", type=float, default=18.0)
    p_qa.add_argument("--pitch", type=float, default=4.75)

    p_dbg = sub.add_parser("debug-capture", help="执行一次带 libgphoto2 协议日志的单张快门诊断（会触发一次快门）")
    p_dbg.add_argument("--target", choices=["card", "ram"], default="card")
    p_dbg.add_argument("--keep-lv", action="store_true", help="拍照前不关闭 viewfinder")

    p_cal = sub.add_parser("calibrate", help="基于实拍空白片基与 ColorChecker 24 色卡拟合实测标定配置并生成 CIEDE2000 报告")
    p_cal.add_argument("--base", type=Path, required=True, help="同卷未曝光空白片基线性 TIFF")
    p_cal.add_argument("--chart", type=Path, required=True, help="ColorChecker 24 色卡线性 TIFF")
    p_cal.add_argument("--corners", required=True, help="色卡四角点坐标 'x0,y0;x1,y1;x2,y2;x3,y3'（顺时针左上起）")
    p_cal.add_argument("--val-chart", type=Path, default=None, help="可选：独立验证色卡线性 TIFF（不可与 --chart 相同）")
    p_cal.add_argument("--val-corners", default="", help="独立验证色卡四角点坐标（提供 --val-chart 时建议明确指定）")
    p_cal.add_argument("--val-ev", type=float, default=0.0, help="独立验证色卡相对训练色卡的胶片曝光差（如 +1.0 / -1.0 EV）")
    p_cal.add_argument("--flip-horizontal", action="store_true", help="按水平镜像（药膜面朝上）方向统一采样色卡")
    p_cal.add_argument("--rotation-deg", type=int, choices=[0, 90, 180, 270], default=0, help="色卡顺时针旋转角度（0/90/180/270）")
    p_cal.add_argument("--ref", default=None, help="可选：色卡参考表 ID（cc24_after2014 / cc24_before2014 / builtin_srgb_nominal_d65）或本地 JSON/CGATS 文件路径")
    p_cal.add_argument("--model", choices=["matrix3x3", "poly2"], default="poly2")
    p_cal.add_argument("--film", default="", help="胶卷型号标注（如 Fujifilm C400）")
    p_cal.add_argument("--camera", default="", help="翻拍相机标注（如 Canon EOS 5D Mark II）")
    p_cal.add_argument("--scene-light", default="", help="胶片拍摄色卡时的现场照明光源（如 D55 日光 / 5000K）")
    p_cal.add_argument("--scan-light", default="", help="数码翻拍透射灯板光源（如 LED-B5 6500K）")
    p_cal.add_argument("--light", default="", help="--scan-light 的兼容别名")
    p_cal.add_argument("--out", type=Path, required=True, help="输出 .filmdesk_calib.json 路径")

    p_eval = sub.add_parser("evaluate", help="在独立 ColorChecker 色卡线性 TIFF 上评测标定配置的 CIEDE2000 色差")
    p_eval.add_argument("--calib", type=Path, required=True, help="标定文件 .filmdesk_calib.json 路径")
    p_eval.add_argument("--chart", type=Path, required=True, help="待评测色卡线性 TIFF")
    p_eval.add_argument("--corners", required=True, help="色卡四角点坐标 'x0,y0;x1,y1;x2,y2;x3,y3'")
    p_eval.add_argument("--base", type=Path, default=None, help="可选：当前卷实测空白片基线性 TIFF（按纯线性增益容差校验后归一）")
    p_eval.add_argument("--ev", type=float, default=0.0, help="待评测色卡相对标定基准的已知胶片曝光差（EV）")
    p_eval.add_argument("--flip-horizontal", action="store_true", help="按水平镜像方向采样色卡")
    p_eval.add_argument("--rotation-deg", type=int, choices=[0, 90, 180, 270], default=0, help="色卡顺时针旋转角度")
    p_eval.add_argument("--ref", default=None, help="可选：覆盖标定文件内嵌参考表；省略时自动恢复训练所用参考表")

    sub.add_parser("list-priors", help="列出内置的 52 款相机光谱灵敏度（Apache-2.0）、8 种标准光源与 3 套 ColorChecker 参考表")

    p_sp = sub.add_parser("spectral-prior", help="基于公开相机 SSF 与标准背光 SPD 计算理论 C-41 解串扰矩阵（可对比白光 vs 窄带 RGB）")
    p_sp.add_argument("--camera", required=True, help="相机型号或 ID（如 'Canon EOS 5D Mark II' / 'Nikon D850' / 'Sony ILCE-7M4'）")
    p_sp.add_argument("--backlight", default="LED-B5", help="主背光标准光源 ID（默认 LED-B5）")
    p_sp.add_argument("--compare", default="", help="可选：对比光源 ID（如 LED-RGB1）")

    args = parser.parse_args()

    if args.command == "probe":
        report = run_readonly_probe(port=args.port, preview_frames=args.frames)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("ok") else 1

    if args.command == "linear":
        out = process_linear_stitch(args.folder)
        print(out)
        return 0

    if args.command == "join":
        out = stitch_tiff_folder(args.folder)
        print(out)
        return 0

    if args.command == "jpeg-qa":
        rows = batch_analyze_jpegs(args.paths, pitch=args.pitch, width_mm=args.width_mm)
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))
        return 0

    if args.command == "debug-capture":
        import logging
        import tempfile
        import gphoto2 as gp
        from filmdesk_engine.camera.gphoto import GPhotoCamera

        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
        gp.use_python_logging(mapping={
            gp.GP_LOG_ERROR: logging.ERROR,
            gp.GP_LOG_VERBOSE: logging.INFO,
            gp.GP_LOG_DEBUG: logging.DEBUG,
        })
        cam = GPhotoCamera()
        try:
            cam.open()
            target_val = "Memory card" if args.target == "card" else "Internal RAM"
            print(f"=== Setting capturetarget={target_val} ===", flush=True)
            cam.set_value("capturetarget", target_val)
            print("=== Grabbing 1 LiveView preview frame ===", flush=True)
            _ = cam.preview_jpeg()
            if args.keep_lv:
                cam._pause_liveview_for_capture = lambda: None  # type: ignore[method-assign]
            with tempfile.TemporaryDirectory(prefix="filmdesk-dbg-") as td:
                stem = Path(td) / "test_001"
                print(f"=== Firing 1 capture -> {stem} ===", flush=True)
                res = cam.capture(stem)
                print(f"=== SUCCESS: primary={res.primary_path} jpeg={res.jpeg_path} ===", flush=True)
            return 0
        except Exception as exc:
            print(f"=== FAILED: {exc} ===", file=sys.stderr, flush=True)
            return 1
        finally:
            cam.close()

    if args.command == "calibrate":
        from filmdesk_engine.color.calibration import (
            evaluate_calibration_patches,
            file_sha256,
            fit_calibration_profile,
            format_calibration_report_md,
            parse_corners_str,
            profile_sha256,
            sample_colorchecker_patches,
            sample_film_base_roi,
            save_calibration_profile,
        )
        from filmdesk_engine.color.colorimetry import load_colorchecker_reference

        chart_hash = file_sha256(args.chart)
        val_hash = None
        if args.val_chart is not None:
            val_hash = file_sha256(args.val_chart)
            if val_hash == chart_hash:
                raise SystemExit("错误：--val-chart 与 --chart 文件内容完全相同（SHA-256 一致），不能用同一帧兼作训练与独立验证。")

        ref = load_colorchecker_reference(args.ref)
        base_info = sample_film_base_roi(args.base)
        train_patches, _ = sample_colorchecker_patches(
            args.chart,
            parse_corners_str(args.corners),
            flip_horizontal=bool(args.flip_horizontal),
            rotation_deg=int(args.rotation_deg),
        )
        profile = fit_calibration_profile(
            train_patches,
            base_info["dmin"],
            model=args.model,
            film_stock=args.film,
            camera_model=args.camera,
            scene_illuminant=args.scene_light,
            scan_backlight=args.scan_light or args.light,
            reference=ref,
            capture_conditions={
                "base_source": str(Path(args.base).expanduser().resolve()),
                "flip_horizontal": bool(args.flip_horizontal),
                "rotation_deg": int(args.rotation_deg),
            },
        )
        profile["inputs"] = {
            "base_sha256": file_sha256(args.base),
            "train_chart_sha256": chart_hash,
            "val_chart_sha256": val_hash,
        }
        train_eval = evaluate_calibration_patches(train_patches, profile, reference=ref)
        val_eval = None
        if args.val_chart is not None:
            if not args.val_corners:
                print(
                    "警告：已指定 --val-chart 但未提供 --val-corners，正在沿用训练角点；手推翻拍建议为验证帧单独标注 --val-corners。",
                    file=sys.stderr,
                )
            val_corners = parse_corners_str(args.val_corners or args.corners)
            val_patches, _ = sample_colorchecker_patches(
                args.val_chart,
                val_corners,
                flip_horizontal=bool(args.flip_horizontal),
                rotation_deg=int(args.rotation_deg),
            )
            val_eval = evaluate_calibration_patches(
                val_patches,
                profile,
                exposure_ev_offset=args.val_ev,
                exposure_source="recorded",
                reference=ref,
            )
            profile["validation_metrics"] = {k: v for k, v in val_eval.items() if k != "per_patch"}
        out_path = save_calibration_profile(profile, args.out)
        report_path = out_path.with_name(f"{out_path.stem}_report.md")
        report_path.write_text(format_calibration_report_md(profile, train_eval, val_eval), encoding="utf-8")
        summary = {
            "ok": True,
            "calibration_file": str(out_path),
            "profile_sha256": profile_sha256(profile),
            "report_file": str(report_path),
            "dmin": profile["dmin"],
            "model": profile["model"],
            "ridge": profile["ridge"],
            "loocv_mean_de00": profile["loocv_mean_de00"],
            "train_metrics": profile["train_metrics"],
            "validation_metrics": profile.get("validation_metrics"),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "evaluate":
        from filmdesk_engine.color.calibration import (
            evaluate_calibration_patches,
            file_sha256,
            load_calibration_profile,
            parse_corners_str,
            sample_colorchecker_patches,
            sample_film_base_roi,
        )
        from filmdesk_engine.color.colorimetry import load_colorchecker_reference

        profile = load_calibration_profile(args.calib)
        ref = load_colorchecker_reference(args.ref) if args.ref is not None else None
        roll_dmin = sample_film_base_roi(args.base)["dmin"] if args.base is not None else None
        patches, _ = sample_colorchecker_patches(
            args.chart,
            parse_corners_str(args.corners),
            flip_horizontal=bool(args.flip_horizontal),
            rotation_deg=int(args.rotation_deg),
        )
        result = evaluate_calibration_patches(
            patches,
            profile,
            exposure_ev_offset=args.ev,
            exposure_source="recorded",
            reference=ref,
            current_roll_dmin=roll_dmin,
        )
        chart_hash = file_sha256(args.chart)
        train_hash = str((profile.get("inputs") or {}).get("train_chart_sha256") or "")
        result["chart_sha256"] = chart_hash
        if train_hash and chart_hash == train_hash:
            result["evaluation_scope"] = "train_replay"
            result["warning"] = (
                "待评测色卡与训练色卡文件内容完全一致（SHA-256 相同），"
                "本结果仅代表训练回放自检，不可作为独立验证精度。"
            )
        else:
            result["evaluation_scope"] = "independent_file"
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "list-priors":
        from filmdesk_engine.color.colorimetry import list_builtin_colorchecker_references
        from filmdesk_engine.color.spectral_prior import list_camera_ssfs, list_illuminants

        out = {
            "colorchecker_references": list_builtin_colorchecker_references(),
            "illuminants": list_illuminants(),
            "cameras_count": len(list_camera_ssfs()),
            "cameras": list_camera_ssfs(),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "spectral-prior":
        from filmdesk_engine.color.spectral_prior import compute_spectral_unmix_prior

        primary = compute_spectral_unmix_prior(args.camera, args.backlight)
        if args.compare:
            comp = compute_spectral_unmix_prior(args.camera, args.compare)
            print(json.dumps({"primary": primary, "compare": comp}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(primary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        import signal
        import threading

        port = args.port or pick_free_port(args.host)
        token = args.token or os.environ.get("FILMDESK_TOKEN") or generate_token()
        engine = FilmDeskEngine(
            workspace=args.workspace,
            initial_mode=args.initial_mode,
            auto_usb=args.auto_usb,
            default_scan_mode=args.scan_mode,
        )
        app = create_app(engine, token)
        if args.watch_stdin:
            def _watch_parent() -> None:
                try:
                    sys.stdin.read()
                except Exception:
                    pass
                engine.disabled.set()
                engine.done = True
                engine.close_camera()
                os.kill(os.getpid(), signal.SIGTERM)

            threading.Thread(target=_watch_parent, name="parent-watchdog", daemon=True).start()
        # Emit machine-readable handshake line on stdout for Tauri sidecar parent
        handshake = {"event": "ready", "host": args.host, "port": port, "token": token, "workspace": str(engine.workspace)}
        print("FILMDESK_READY " + json.dumps(handshake, ensure_ascii=False), flush=True)
        uvicorn.run(app, host=args.host, port=port, log_level="warning")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
