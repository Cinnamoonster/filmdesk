"""Single-shutter RAW+JPEG atomic download & validation.

Iron rules:
- Never retry capture after sending shutter command.
- Never call file_delete on camera storage.
- Atomic write via temporary .part + fsync + hard-link/exclusive-create.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from ..config import SUPPORTED_RAW_EXTS


def is_dual_format(fmt: str) -> bool:
    """Full RAW + JPEG detection; rejects sRAW / mRAW / cRAW.

    Covers both older libgphoto2 names ('RAW + Large Normal JPEG', 'Small Normal JPEG+RAW')
    and libgphoto2 2.5.34+ Canon 5D2 names ('RAW + L', 'RAW + cL', 'RAW + M', 'RAW + cM', 'RAW + S', 'RAW + cS').
    """
    text = str(fmt).strip()
    parts = [s.strip() for s in text.split("+")]
    if len(parts) != 2:
        return False
    upper = text.upper()
    if re.search(r"\b[SMC]\s*RAW\b|\bRAW\s*[12]\b", upper):
        return False
    upper_parts = [p.upper() for p in parts]
    raw_idx = next(
        (i for i, p in enumerate(upper_parts) if p == "RAW" or re.fullmatch(r"(FULL\s*)?RAW(\s*\(CR2\))?", p)),
        None,
    )
    if raw_idx is None:
        return False
    other = parts[1 - raw_idx].strip()
    other_upper = other.upper()
    if re.search(r"\bJPE?G\b", other_upper):
        return True
    # Canon EOS compact labels in libgphoto2 (L / cL / M / cM / S / cS / S1 / S2 / S3)
    return bool(re.fullmatch(r"C?[LMS][1-3]?", other_upper))


def is_full_raw_only(fmt: str) -> bool:
    text = str(fmt).upper().strip()
    if re.search(r"\b[SMC]\s*RAW\b|\bRAW\s*[12]\b", text):
        return False
    return text in {"RAW", "RAW (CR2)", "CR2", "RAW ONLY", "NEF", "ARW", "RAF", "DNG"}


def is_card_target(target: str) -> bool:
    return str(target).strip().casefold() in {
        "memory card",
        "memorycard",
        "card",
        "cf card",
        "cf",
        "sd card",
        "sd",
        "存储卡",
        "記憶卡",
        "内存卡",
        "记忆卡",
        "儲存卡",
    }


def validate_file_bytes(ext: str, data: bytes) -> bool:
    ext = ext.upper()
    if ext == ".CR2":
        return (
            len(data) > 1_048_576
            and data[:11] == b"II*\x00\x10\x00\x00\x00CR\x02"
            and 16 <= int.from_bytes(data[12:16], "little") < len(data)
        )
    if ext in SUPPORTED_RAW_EXTS:
        # Generic TIFF/ISO-BMFF RAW sanity check (> 512 KB and valid magic)
        return len(data) > 524_288 and (
            data[:4] in (b"II*\x00", b"MM\x00*", b"IIRO")
            or data[4:8] == b"ftyp"
            or data[:8] == b"FUJIFILM"
        )
    if ext in (".JPG", ".JPEG"):
        return data.startswith(b"\xff\xd8") and b"\xff\xd9" in data[-65536:]
    return False


def publish_atomic(target: Path, data: bytes, valid: bool) -> Path:
    """Write data to a temporary .part file with fsync, validate, and publish without overwriting."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=f"recover_{target.stem}_",
        suffix=f"{target.suffix}.part",
        dir=target.parent,
        delete=False,
    ) as stream:
        tmp = Path(stream.name)
        if stream.write(data) != len(data):
            raise OSError("数据写入不完整")
        stream.flush()
        os.fsync(stream.fileno())

    if not valid:
        raise ValueError(f"文件头或内容异常，已原样保留在 {tmp.name}")

    try:
        os.link(tmp, target)
    except FileExistsError:
        raise
    except OSError:
        # Fallback for filesystems without hard-link support (e.g. exFAT)
        with target.open("xb") as dst:
            if dst.write(data) != len(data):
                raise OSError("目标文件未写完整")
            dst.flush()
            os.fsync(dst.fileno())

    try:
        tmp.unlink()
    except OSError:
        pass
    return target


def _normalize_ext(name: str) -> str:
    ext = Path(name).suffix.upper()
    return ".JPG" if ext == ".JPEG" else ext


def _download_one(cam, gp, remote, stem_path: Path) -> tuple[str, Path]:
    ext = _normalize_ext(remote.name)
    if ext not in SUPPORTED_RAW_EXTS and ext != ".JPG":
        raise ValueError(f"相机返回不受支持的文件类型：{remote.name}")
    obj = cam.file_get(remote.folder, remote.name, gp.GP_FILE_TYPE_NORMAL)
    buf = bytes(obj.get_data_and_size())
    valid = validate_file_bytes(ext, buf)
    out = stem_path.with_suffix(ext)
    publish_atomic(out, buf, valid)
    return ext, out


def _classify_gp_capture_logs(c_logs: list[str]) -> str:
    joined = " | ".join(c_logs)
    low = joined.casefold()
    if "perhaps no focus" in low:
        return " [机身拒绝释放快门：镜头未合焦，请确认镜头筒 AF/MF 开关已拨至 MF]"
    if "perhaps mirror up" in low:
        return " [机身拒绝释放快门：反光板未落下，请确认机身「反光镜预升」已关闭]"
    if "no more memory" in low or "store full" in low:
        return " [机身存储卡空间不足]"
    if joined:
        return f" [底层日志: {joined}]"
    return ""


def is_prerelease_mirror_or_busy(exc: Exception, c_logs: list[str]) -> bool:
    """Return True ONLY when Canon PTP firmware explicitly rejected release BEFORE actuating shutter."""
    code = getattr(exc, "code", None)
    if code == -110:
        return True
    if code != -7:
        return False
    low = " ".join(c_logs).casefold()
    return (
        "perhaps mirror up" in low
        or "device busy" in low
        or "devicebusy" in low
        or "0x2019" in low
    )


def capture_pair(
    cam,
    gp,
    stem_path: Path,
    timeout: float = 15.0,
    on_progress=None,
    *,
    gp_log_clear=None,
    gp_log_getter=None,
    on_prerelease_recover=None,
) -> tuple[Path, Path]:
    """Trigger one shutter and collect matching RAW + JPG from the same folder & file number."""
    stem_path = Path(stem_path)
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    existing = [
        stem_path.with_suffix(ext)
        for ext in (*SUPPORTED_RAW_EXTS, ".JPG", ".jpg")
        if os.path.lexists(stem_path.with_suffix(ext))
    ]
    if existing:
        raise FileExistsError(f"同名文件已存在（{existing[0].name}），未触发快门。请先核对上一张。")
    if shutil.disk_usage(stem_path.parent).free < 100_000_000:
        raise OSError("磁盘可用空间不足 100 MB，停止采集。")
    with tempfile.TemporaryFile(dir=stem_path.parent):
        pass

    saved: dict[str, Path] = {}
    stage = "drain_events"
    prerelease_rejected = False
    try:
        # Drain stale PTP events before triggering a fresh exposure
        for _ in range(250):
            ev_type, _ev_data = cam.wait_for_event(15)
            if ev_type == getattr(gp, "GP_EVENT_TIMEOUT", 0):
                break

        stage = "capture"
        if on_progress:
            on_progress("快门曝光中")
        if gp_log_clear is not None:
            gp_log_clear()
        try:
            first = cam.capture(gp.GP_CAPTURE_IMAGE)
        except Exception as cap_exc:
            c_logs = gp_log_getter() if gp_log_getter is not None else []
            if on_prerelease_recover is not None and is_prerelease_mirror_or_busy(cap_exc, c_logs):
                if on_progress:
                    on_progress("等待反光板复位后触发快门")
                on_prerelease_recover()
                if gp_log_clear is not None:
                    gp_log_clear()
                try:
                    first = cam.capture(gp.GP_CAPTURE_IMAGE)
                except Exception as retry_exc:
                    retry_logs = gp_log_getter() if gp_log_getter is not None else []
                    prerelease_rejected = is_prerelease_mirror_or_busy(retry_exc, retry_logs)
                    raise
            else:
                prerelease_rejected = is_prerelease_mirror_or_busy(cap_exc, c_logs) or any(
                    "failed to release" in line.casefold() for line in c_logs
                )
                raise
        folder, name = str(first.folder), str(first.name)
        remote_stem = Path(name).stem.casefold()
        stage = f"download_first({folder}/{name})"
        if on_progress:
            on_progress(f"回传文件 1/2 ({Path(name).suffix.upper()})")
        ext1, path1 = _download_one(cam, gp, first, stem_path)
        saved[ext1] = path1

        stage = "wait_second_event"
        wait_limit = max(float(timeout), 18.0)
        deadline = time.monotonic() + wait_limit
        while time.monotonic() < deadline:
            typ, item = cam.wait_for_event(180)
            if typ != gp.GP_EVENT_FILE_ADDED or item is None:
                continue
            if (
                str(item.folder) != folder
                or Path(item.name).stem.casefold() != remote_stem
                or str(item.name).casefold() == name.casefold()
            ):
                continue
            ext2 = _normalize_ext(item.name)
            if ext2 in saved or (ext2 != ".JPG" and ext2 not in SUPPORTED_RAW_EXTS):
                continue
            stage = f"download_second({item.folder}/{item.name})"
            if on_progress:
                on_progress(f"回传文件 2/2 ({ext2})")
            ext2, path2 = _download_one(cam, gp, item, stem_path)
            saved[ext2] = path2
            raw_path = next((p for e, p in saved.items() if e in SUPPORTED_RAW_EXTS), None)
            jpg_path = saved.get(".JPG")
            if raw_path and jpg_path:
                # Drain trailing EOS property/CF-status events so consecutive bracket shots stay clean
                for _ in range(60):
                    ev_t, _ = cam.wait_for_event(15)
                    if ev_t == getattr(gp, "GP_EVENT_TIMEOUT", 0):
                        break
                return raw_path, jpg_path

        raise TimeoutError(f"等待同目录同编号的第二个文件超时（{wait_limit:.0f}s）")
    except Exception as exc:
        code = getattr(exc, "code", None)
        c_logs = gp_log_getter() if gp_log_getter is not None else []
        log_hint = _classify_gp_capture_logs(c_logs)
        if isinstance(exc, (ValueError, OSError, TimeoutError)):
            detail = f"{exc}{log_hint}"
        elif code is not None:
            detail = f"驱动错误 {code} ({exc}) @ {stage}{log_hint}"
        else:
            detail = f"{type(exc).__name__}: {exc} @ {stage}{log_hint}"
        if prerelease_rejected and not saved:
            raise RuntimeError(
                f"机身在快门释放前拒绝了本次拍摄（未产生曝光）。{detail}。请检查状态后直接重拍本格。"
            ) from exc
        state = "、".join(sorted(saved.keys())) if saved else "未确认"
        raise RuntimeError(
            f"双文件未收齐。已请求一次快门，本地已保存 {state}。{detail}。"
            "请核对存储卡与本组目录，程序未重拍。"
        ) from exc
