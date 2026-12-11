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
