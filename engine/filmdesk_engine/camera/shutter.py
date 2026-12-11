"""Shutter speed parsing and camera-verified exposure bracketing planner."""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BracketStep:
    target_ev: float
    actual_ev: float
    shutter: str
    seconds: float
    suffix: str  # "" for base 0 EV, e.g. "_ev-2" or "_ev+2"

    def to_dict(self) -> dict:
        return asdict(self)


def parse_shutter_seconds(label: str) -> float | None:
    """Parse camera shutter label ('1/50', '0.3', '10.3', '15\"') into seconds."""
    s = str(label).strip().lower().replace('"', "").replace("s", "").strip()
    if not s or "bulb" in s or "auto" in s or "sync" in s:
        return None
    m_frac = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m_frac:
        num, den = float(m_frac.group(1)), float(m_frac.group(2))
        return num / den if den > 0 and num > 0 else None
    try:
        val = float(s)
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def _ev_suffix(ev: float) -> str:
    if abs(ev) < 1e-4:
        return ""
    sign = "+" if ev > 0 else "-"
    mag = abs(ev)
    if abs(mag - round(mag)) < 0.05:
        return f"_ev{sign}{int(round(mag))}"
    return f"_ev{sign}{mag:.1f}".replace(".", "p")


def plan_shutter_brackets(
    base_shutter: str,
    choices: list[str],
    count: int = 3,
    step_ev: float = 2.0,
) -> list[BracketStep]:
    """Build a verified shutter bracket sequence from the camera's actual enum choices.

    Order starts at 0 EV (so tile_NNN.CR2/JPG stays the primary reference), followed by
    under-exposed (-) and over-exposed (+) frames.
    """
    if count not in (1, 3, 5):
        raise ValueError("包围张数仅支持 1（关闭）、3 张或 5 张。")
    if count == 1:
        sec = parse_shutter_seconds(base_shutter) or 1.0
        return [BracketStep(target_ev=0.0, actual_ev=0.0, shutter=base_shutter, seconds=sec, suffix="")]

    step_ev = float(step_ev)
    if not (0.5 <= step_ev <= 3.5):
        raise ValueError("包围步长需在 0.5 到 3.5 EV 之间（推荐 2.0 EV）。")

    base_sec = parse_shutter_seconds(base_shutter)
    if base_sec is None:
        raise ValueError(f"当前快门「{base_shutter}」无法进行包围曝光，请切到 M 档并选择限时快门。")

    parsed: list[tuple[str, float]] = []
    for c in choices:
        sec = parse_shutter_seconds(c)
        if sec is not None:
            parsed.append((c, sec))
    if not parsed:
        raise ValueError("相机未提供可用的限时快门选项，无法执行软件包围曝光。")

    if count == 3:
        offsets = [0.0, -step_ev, step_ev]
    else:
        offsets = [0.0, -2.0 * step_ev, -step_ev, step_ev, 2.0 * step_ev]

    steps: list[BracketStep] = []
    used_shutters: set[str] = set()
    for ev in offsets:
        if abs(ev) < 1e-6:
            chosen_label, chosen_sec = base_shutter, base_sec
        else:
            target_sec = base_sec * (2.0 ** ev)
            target_log = math.log2(target_sec)
            chosen_label, chosen_sec = min(parsed, key=lambda item: abs(math.log2(item[1]) - target_log))
            actual_ev = math.log2(chosen_sec / base_sec)
            if abs(actual_ev - ev) > 0.65:
                raise ValueError(
                    f"基准快门 {base_shutter} 无法向 {ev:+.1f} EV 扩展（最接近选项 {chosen_label}，仅 {actual_ev:+.2f} EV），请调整基准快门或 ISO。"
                )
        if chosen_label in used_shutters:
            raise ValueError(f"包围步长过小或已触及快门极限，导致档位重复（{chosen_label}）。")
        used_shutters.add(chosen_label)
        actual_ev = round(math.log2(chosen_sec / base_sec), 3)
        steps.append(
            BracketStep(
                target_ev=ev,
                actual_ev=actual_ev,
                shutter=chosen_label,
                seconds=chosen_sec,
                suffix=_ev_suffix(ev),
            )
        )
    return steps
