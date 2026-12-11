"""Vision planning, tracking, stillness detection, perforation calibration, coverage map, exposure, and post-shot QA."""
from .coverage import CoverageMap
from .exposure import analyze_live_exposure, recommend_shutter_from_raw
from .perfs import detect_perforations, raw_channel_stats
from .planner import build_plan
from .qa import analyze_jpeg, batch_analyze_jpegs
from .tracker import StillnessDetector, extract_features, focus_scores, match_features, to_tracking_gray

__all__ = [
    "CoverageMap",
    "StillnessDetector",
    "analyze_jpeg",
    "analyze_live_exposure",
    "batch_analyze_jpegs",
    "build_plan",
    "detect_perforations",
    "extract_features",
    "focus_scores",
    "match_features",
    "raw_channel_stats",
    "recommend_shutter_from_raw",
    "to_tracking_gray",
]
