"""LiveView RGB histogram & clipping monitor + bracket-aware Bayer RAW shutter recommendation."""
from __future__ import annotations

import math
from typing import Any

import cv2 as cv
import numpy as np

from ..camera.shutter import parse_shutter_seconds, plan_shutter_brackets


def analyze_live_exposure(
    bgr: np.ndarray,
    bins: int = 64,
    bracket_count: int = 1,
    bracket_step_ev: float = 2.0,
) -> dict[str, Any]:
    """Compute lightweight R/G/B histograms and highlight clipping stats from a LiveView BGR frame.

    Bracket-aware: when HDR bracketing is active (bracket_count > 1), moderate clipping on the 0 EV
    preview (up to ~22% in the thinnest shadows/film base) is expected because the -EV bracket frame
    recovers those highlights while +EV penetrates dense highlights.
    """
    h, w = bgr.shape[:2]
    step = max(1, w // 320)
    sub = bgr[::step, ::step]
    sh, sw = sub.shape[:2]
    inner = sub[int(sh * 0.10) : int(sh * 0.90), int(sw * 0.10) : int(sw * 0.90)]
    if inner.size == 0:
        inner = sub

    channels_data = [("R", inner[:, :, 2]), ("G", inner[:, :, 1]), ("B", inner[:, :, 0])]
    hist_out: dict[str, list[float]] = {}
    clip_pcts: dict[str, float] = {}
    p99s: dict[str, float] = {}
    p50s: dict[str, float] = {}

    total_px = float(inner.shape[0] * inner.shape[1])
    for name, plane in channels_data:
        hist = cv.calcHist([plane], [0], None, [bins], [0, 256]).ravel()
        peak = float(hist.max()) if hist.size else 1.0
        hist_out[name] = [round(float(v / max(peak, 1.0)), 3) for v in hist]
        clip_pcts[name] = round(100.0 * float(np.count_nonzero(plane >= 250)) / max(1.0, total_px), 2)
        p99s[name] = round(float(np.percentile(plane, 99.0)) / 255.0 * 100.0, 1)
        p50s[name] = round(float(np.percentile(plane, 50.0)) / 255.0 * 100.0, 1)

    max_clip = max(clip_pcts.values())
    max_p99 = max(p99s.values())
    max_p50 = max(p50s.values())
    top_ch = max(clip_pcts, key=lambda k: (clip_pcts[k], p99s[k]))
    is_hdr = bracket_count > 1
    under_ev = 0.0 if not is_hdr else (bracket_step_ev if bracket_count == 3 else 2.0 * bracket_step_ev)

    if is_hdr:
        if max_clip >= 24.0:
            level = "clip"
            ev_hint = -1.5
            advice = (
                f"HDR {bracket_count}×±{bracket_step_ev:g}EV：0EV 预览 {top_ch} 触顶达 {max_clip:.1f}%（面积过大影响对位且逼近 -{under_ev:g}EV 极限），"
                "建议缩短基准快门并拍校准 RAW"
            )
        elif max_clip >= 1.5:
            level = "ok"
            ev_hint = 0.0
            advice = (
                f"HDR {bracket_count}×±{bracket_step_ev:g}EV：0EV 预览局部触顶 {max_clip:.1f}% 属合理区间"
                f"（最薄处将由 -{under_ev:g}EV 欠曝档保护，建议拍校准 RAW 精确核实）"
            )
        elif max_p99 < 60.0 and max_p50 < 28.0:
            level = "dark"
            ev_hint = 1.0
            advice = (
                f"HDR {bracket_count}×±{bracket_step_ev:g}EV：0EV 预览偏保守（最高 P99={max_p99:.0f}%，-{under_ev:g}EV 档会浪费动态范围），"
                "可适当调亮 0EV 基准快门"
            )
        else:
            level = "ok"
            ev_hint = 0.0
            advice = f"HDR {bracket_count}×±{bracket_step_ev:g}EV：0EV 预览分布良好（{top_ch} P99={max_p99:.0f}%，触顶 {max_clip:.1f}%）"
    else:
        if max_clip >= 2.0:
            level = "clip"
            ev_hint = -1.5 if max_clip >= 10.0 else -0.7
            advice = f"单张模式：预览 {top_ch} 通道 {max_clip:.1f}% 触顶（过曝风险），建议缩短快门约 {ev_hint:+.1f} EV 并拍校准 RAW"
        elif max_clip >= 0.3 or max_p99 >= 96.0:
            level = "bright"
            ev_hint = -0.3
            advice = f"单张模式：预览 {top_ch} 通道接近饱和（P99={max_p99:.0f}%），建议略微缩短快门或拍校准 RAW 确认"
        elif max_p99 < 42.0 and max_p50 < 20.0:
            level = "dark"
            ev_hint = 1.0
            advice = f"单张模式：预览整体偏暗（最高 P99={max_p99:.0f}%），可适当延长快门提升信噪比"
        else:
            level = "ok"
            ev_hint = 0.0
            advice = f"单张模式：预览亮度正常（最高通道 {top_ch} P99={max_p99:.0f}%，触顶 {max_clip:.1f}%）"

    return {
        "bins": bins,
        "hist": hist_out,
        "clip_pct": clip_pcts,
        "p99": p99s,
        "p50": p50s,
        "max_clip_pct": max_clip,
        "level": level,
        "ev_hint": ev_hint,
        "bracket_count": bracket_count,
        "bracket_step_ev": bracket_step_ev,
        "advice": advice,
    }


def _closest_shutter(parsed: list[tuple[str, float]], target_sec: float) -> tuple[str, float]:
    target_log = math.log2(max(1e-6, target_sec))
    return min(parsed, key=lambda item: abs(math.log2(item[1]) - target_log))


def _format_bracket_roles(
    base_shutter: str,
    choices: list[str],
    bracket_count: int,
    bracket_step_ev: float,
) -> list[dict[str, Any]]:
    if bracket_count <= 1:
        return []
    try:
        steps = plan_shutter_brackets(base_shutter, choices, count=bracket_count, step_ev=bracket_step_ev)
    except ValueError:
        return []
    ordered = sorted(steps, key=lambda s: s.actual_ev)
    roles: list[dict[str, Any]] = []
    for idx, st in enumerate(ordered):
        if idx == 0:
            role = "守最薄处/片基零削波"
        elif idx == len(ordered) - 1:
            role = "穿最厚云层/高光降噪"
        elif abs(st.actual_ev) < 1e-4:
            role = "0EV 中心配准与中间调"
        elif st.actual_ev < 0:
            role = "次薄暗部过渡"
        else:
            role = "次厚亮部过渡"
        roles.append(
            {
                "ev": round(st.actual_ev, 2),
                "shutter": st.shutter,
                "role": role,
            }
        )
    return roles


def recommend_shutter_from_raw(
    raw_stats: dict[str, Any],
    current_shutter: str,
    shutter_choices: list[str],
    *,
    measured_shutter: str | None = None,
    bracket_count: int = 1,
    bracket_step_ev: float = 2.0,
    target_p999: float = 86.0,
    prior_calib_shots: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compute exact single-shot or HDR-bracketed 0 EV base shutter from 14-bit Bayer RAW stats.

    Guarantees:
    1. Single-shot (bracket_count == 1): 0 EV keeps thinnest areas at P99.9 ~= 86% (0% clip).
    2. HDR bracketed (bracket_count > 1): -EV guards thinnest film base with 0% clip, while 0 EV
       may shift brighter ONLY up to min(+0.75 * under_stops, +1.5 EV) AND subject to the 0 EV
       LiveView/ORB texture guard (P92 <= 78%), so uniform clear film base or shadow-heavy frames
       never blow out >10% of 0 EV or oscillate between bright and dark recommendations.
    3. Monotonic convergence: remembers prior calibration shots in the same pre-shot session so it
       never recommends a shutter >= any known over-clipped shutter.
    """
    channels = raw_stats.get("channels") or {}
    if not channels:
        return None

    exif_sec = raw_stats.get("exif_exposure_sec")
    exif_shutter = raw_stats.get("exif_shutter")
    exif_iso = raw_stats.get("exif_iso")

    meas_label = str(exif_shutter or measured_shutter or raw_stats.get("measured_shutter") or current_shutter)
    meas_sec = float(exif_sec) if (isinstance(exif_sec, (int, float)) and exif_sec > 0) else parse_shutter_seconds(meas_label)
    cur_sec = parse_shutter_seconds(current_shutter)
    if meas_sec is None or cur_sec is None:
        return None

    parsed: list[tuple[str, float]] = []
    for c in shutter_choices:
        sec = parse_shutter_seconds(c)
        if sec is not None:
            parsed.append((c, sec))
    if not parsed:
        return None
    sorted_by_sec = sorted(parsed, key=lambda x: x[1])
    min_cam_sec, max_cam_sec = sorted_by_sec[0][1], sorted_by_sec[-1][1]

    worst_ch = max(channels.keys(), key=lambda k: (channels[k]["clip_pct"], channels[k]["p999"]))
    st = channels[worst_ch]
    clip_pct = float(st["clip_pct"])
    p999 = float(st["p999"])
    p92_vals = [float(c["p92"]) for c in channels.values() if isinstance(c.get("p92"), (int, float))]
    max_p92: float | None = max(p92_vals) if p92_vals else None

    is_hdr = bracket_count in (3, 5)
    under_stops = 0.0 if not is_hdr else (float(bracket_step_ev) if bracket_count == 3 else 2.0 * float(bracket_step_ev))
    max_allowed_0ev_clip = 14.0 if (is_hdr and under_stops >= 1.5) else 0.15

    def _clamp_hdr_range(sec_val: float) -> float:
        if not is_hdr:
            return min(max(sec_val, min_cam_sec), max_cam_sec)
        lo = min_cam_sec * (2.0 ** under_stops) * 1.15
        hi = max_cam_sec / (2.0 ** under_stops) / 1.15
        return max(lo, min(hi, sec_val))

    def _solve_from_clean(a_sec: float, a_p999: float, a_p92: float | None) -> tuple[float, str, float]:
        safe_single = a_sec * (target_p999 / max(a_p999, 1.0))
        s_label, _ = _closest_shutter(parsed, safe_single)
        if not is_hdr:
            return _clamp_hdr_range(safe_single), s_label, 0.0
        cap_boost = min(0.75 * under_stops, 1.50)
        sec_under = safe_single * (2.0 ** cap_boost)
        if a_p92 is not None and a_p92 > 1.0:
            # Keep >=92% of 0 EV pixels in the unclipped linear range (<=78%) so LiveView & ORB stay crisp
            sec_texture = a_sec * (78.0 / a_p92)
            ideal = max(safe_single, min(sec_under, sec_texture))
        else:
            ideal = sec_under
        ideal = _clamp_hdr_range(ideal)
        eff_boost = max(0.0, math.log2(max(ideal, 1e-6) / max(safe_single, 1e-6)))
        return ideal, s_label, eff_boost

    history_list = list(prior_calib_shots or [])

    def _is_consistent_clean_prior(h: dict[str, Any]) -> bool:
        if not (
            float(h.get("clip_pct", 100.0)) < 0.15
            and float(h.get("p999", 0.0)) > 0.5
            and float(h.get("sec", 0.0)) > 0
        ):
            return False
        # Guard against backlight brightness / framing changes mid-calibration:
        # if the current shot is heavily clipped, a prior taken under the SAME illumination
        # must linearly extrapolate well past 100% saturation at meas_sec.
        if clip_pct > max_allowed_0ev_clip:
            ratio = meas_sec / float(h["sec"])
            pred_p999 = float(h["p999"]) * ratio
            if pred_p999 < 115.0 + 0.60 * clip_pct:
                return False
            h_p92 = h.get("p92")
            if clip_pct >= 12.0 and isinstance(h_p92, (int, float)) and float(h_p92) * ratio < 82.0:
                return False
        return True

    clean_priors = [h for h in history_list if _is_consistent_clean_prior(h)]

    single_safe_label: str | None = None
    hdr_boost_ev = 0.0
    needs_retest = False

    if clip_pct < 0.15 and p999 > 0.5:
        # Exact physical transmittance known from current unclipped RAW!
        ideal_base_sec, single_safe_label, hdr_boost_ev = _solve_from_clean(meas_sec, p999, max_p92)
    elif is_hdr and 0.15 <= clip_pct <= max_allowed_0ev_clip:
        # Moderate thin-shadow clipping on 0 EV is healthy in HDR mode
        if clean_priors:
            best_p = min(clean_priors, key=lambda h: abs(math.log2(float(h["sec"]) / meas_sec)))
            _, single_safe_label, hdr_boost_ev = _solve_from_clean(
                float(best_p["sec"]), float(best_p["p999"]), best_p.get("p92")
            )
        ideal_base_sec = _clamp_hdr_range(meas_sec)
    elif clean_priors:
        # Current shot over-clipped (e.g. user tested a too-bright shutter), but we ALREADY have
        # an unclipped measurement from earlier in this calibration session -> exact jump back, zero guessing!
        best_p = min(clean_priors, key=lambda h: abs(math.log2(float(h["sec"]) / meas_sec)))
        ideal_base_sec, single_safe_label, hdr_boost_ev = _solve_from_clean(
            float(best_p["sec"]), float(best_p["p999"]), best_p.get("p92")
        )
    else:
        # Censored clipped shot (or dead-dark frame) with no prior unclipped reference yet
        needs_retest = True
        if clip_pct >= 40.0:
            step_back_ev = -2.3 if not is_hdr else -1.8
        elif clip_pct >= 12.0:
            step_back_ev = -1.7 if not is_hdr else -1.4
        elif clip_pct >= 1.5:
            step_back_ev = -1.0
        elif clip_pct >= 0.15:
            step_back_ev = -0.67
        else:
            step_back_ev = 2.0
        step_sec = meas_sec * (2.0 ** step_back_ev)
        b_ch = channels.get("B")
        if clip_pct >= 12.0 and b_ch and float(b_ch.get("clip_pct", 100.0)) < 0.10 and 2.0 < float(b_ch.get("p999", 0.0)) < 97.0:
            # Cross-check with unclipped Blue channel (C-41 orange mask R/B ratio >= 3.1x)
            est_rg_p999 = max(180.0, float(b_ch["p999"]) * 3.2)
            b_sec = meas_sec * (target_p999 / est_rg_p999)
            ideal_base_sec = _clamp_hdr_range(min(step_sec, b_sec))
        else:
            ideal_base_sec = _clamp_hdr_range(step_sec)

    # Strict monotonic anti-oscillation ceiling: never recommend >= any shutter proven to over-clip
    # under the current illumination (ignore stale ceilings if current shot at >= that shutter is clean).
    overclipped_secs = [
        float(h["sec"])
        for h in history_list
        if float(h.get("clip_pct", 0.0)) > max_allowed_0ev_clip
        and float(h.get("sec", 0.0)) > 0
        and not (clip_pct < 0.15 and float(h["sec"]) <= meas_sec * 1.05)
    ]
    if clip_pct > max_allowed_0ev_clip:
        overclipped_secs.append(meas_sec)
    if overclipped_secs:
        bad_ceiling = min(overclipped_secs)
        if ideal_base_sec >= bad_ceiling * 0.89:
            below = [item for item in sorted_by_sec if item[1] < bad_ceiling * 0.89]
            if below:
                ideal_base_sec = below[-1][1]

    rec_label, rec_sec = _closest_shutter(parsed, ideal_base_sec)
    delta_from_current = round(math.log2(rec_sec / cur_sec), 2)
    bracket_roles = _format_bracket_roles(rec_label, shutter_choices, bracket_count, bracket_step_ev)
    exif_tag = (
        f"（CR2 EXIF 核实：{exif_shutter or meas_label}s / {meas_sec:.3g}s"
        + (f" · ISO {exif_iso}" if exif_iso else "")
        + "）"
        if exif_sec
        else ""
    )

    # Lock hysteresis: 1/3-stop (<= 0.43 EV) tolerance when exposure is already clean and well-utilized
    well_utilized = clip_pct <= max_allowed_0ev_clip and (p999 >= 68.0 or clip_pct >= 0.15)
    lock_tol = 0.43 if (not needs_retest and well_utilized) else 0.22

    if abs(delta_from_current) <= lock_tol:
        if needs_retest and clip_pct > max_allowed_0ev_clip:
            status = "bright"
            msg = (
                f"机身快门已切至 {current_shutter}。上一张校准照在 {meas_label} 时曾削波 {clip_pct:.1f}%{exif_tag}，"
                "可再点一次「拍校准 RAW」最终确认，或直接开拍。"
            )
        else:
            status = "ok"
            active_roles = _format_bracket_roles(current_shutter, shutter_choices, bracket_count, bracket_step_ev) or bracket_roles
            if is_hdr:
                role_summary = " / ".join(f"{r['shutter']}({r['ev']:+g}EV)" for r in active_roles)
                msg = (
                    f"HDR {bracket_count}×±{bracket_step_ev:g}EV 测光已锁定：{current_shutter} "
                    f"（{worst_ch} P99.9={p999:.1f}%，触顶 {clip_pct:.2f}%，序列：{role_summary}）{exif_tag}，可直接开拍！"
                )
            else:
                msg = (
                    f"单张基准测光已锁定：{current_shutter} "
                    f"（{worst_ch} 通道 P99.9={p999:.1f}%，触顶 {clip_pct:.3f}%）{exif_tag}，可直接开拍！"
                )
            bracket_roles = active_roles
        return {
            "status": status,
            "mode": "hdr" if is_hdr else "single",
            "worst_channel": worst_ch,
            "measured_shutter": meas_label,
            "exif_shutter": exif_shutter,
            "exif_exposure_sec": exif_sec,
            "exif_iso": exif_iso,
            "current_shutter": current_shutter,
            "single_safe_shutter": single_safe_label,
            "recommended_shutter": current_shutter,
            "delta_ev": 0.0,
            "hdr_boost_ev": round(hdr_boost_ev, 2),
            "brackets_preview": bracket_roles,
            "message": msg,
        }

    if delta_from_current < 0:
        status = "overexposed" if clip_pct > max_allowed_0ev_clip else "bright"
        if is_hdr:
            role_summary = " / ".join(f"{r['shutter']}({r['ev']:+g}EV)" for r in bracket_roles)
            tail = "切换后复拍 1 张校准 RAW 即可锁定。" if needs_retest else f"（序列：{role_summary}）"
            msg = (
                f"HDR {bracket_count}×±{bracket_step_ev:g}EV 测光：{meas_label} 下 {worst_ch} 触顶 {clip_pct:.1f}%{exif_tag}，"
                f"建议将 0EV 设为 {rec_label}（{delta_from_current:+.2f} EV）。{tail}"
            )
        else:
            tail = "切换后复拍 1 张确认。" if needs_retest else f"（目标 P99.9≈{target_p999:.0f}% 零削波）。"
            msg = (
                f"单张测光：{meas_label} 下 {worst_ch} 触顶 {clip_pct:.2f}%（P99.9={p999:.1f}%）{exif_tag}，"
                f"建议快门设为 {rec_label}（{delta_from_current:+.2f} EV）{tail}"
            )
    else:
        status = "underexposed"
        if is_hdr:
            role_summary = " / ".join(f"{r['shutter']}({r['ev']:+g}EV)" for r in bracket_roles)
            msg = (
                f"HDR {bracket_count}×±{bracket_step_ev:g}EV 测光：当前 {current_shutter} 仍有余量{exif_tag}，"
                f"建议将 0EV 提亮至 {rec_label}（{delta_from_current:+.2f} EV，单张档 {single_safe_label}，序列：{role_summary}）。"
            )
        else:
            msg = (
                f"单张测光：最高 {worst_ch} 通道 P99.9={p999:.1f}% 偏暗{exif_tag}，"
                f"建议延长快门至 {rec_label}（{delta_from_current:+.2f} EV）吃满动态范围。"
            )

    return {
        "status": status,
        "mode": "hdr" if is_hdr else "single",
        "worst_channel": worst_ch,
        "measured_shutter": meas_label,
        "exif_shutter": exif_shutter,
        "exif_exposure_sec": exif_sec,
        "exif_iso": exif_iso,
        "current_shutter": current_shutter,
        "single_safe_shutter": single_safe_label,
        "recommended_shutter": rec_label,
        "delta_ev": delta_from_current,
        "hdr_boost_ev": round(hdr_boost_ev, 2),
        "brackets_preview": bracket_roles,
        "message": msg,
    }
