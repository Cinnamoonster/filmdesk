"""Color pipeline integration: automated Darktable negadoctor presets, fast negative preview, and Apple XDR HDR."""
from .darktable import (
    FILM_STOCK_PRESETS,
    build_negadoctor_xmp,
    detect_darktable,
    estimate_negadoctor_params,
    export_with_darktable_cli,
    generate_quick_negative_preview,
    grade_with_darktable_preset,
    list_film_stock_presets,
    open_in_darktable,
    pack_negadoctor_params,
)
from .density_engine import (
    SCANNER_PROFILES,
    compute_auto_crop_box,
    estimate_dmin_from_file,
    render_fast_adjusted_preview,
    grade_with_density_engine,
    list_scanner_profiles,
)
from .xdr import export_xdr_avif, export_xdr_pq_png

__all__ = [
    "FILM_STOCK_PRESETS",
    "SCANNER_PROFILES",
    "build_negadoctor_xmp",
    "detect_darktable",
    "compute_auto_crop_box",
    "estimate_dmin_from_file",
    "render_fast_adjusted_preview",
    "estimate_negadoctor_params",
    "export_with_darktable_cli",
    "export_xdr_avif",
    "export_xdr_pq_png",
    "generate_quick_negative_preview",
    "grade_with_darktable_preset",
    "grade_with_density_engine",
    "list_film_stock_presets",
    "list_scanner_profiles",
    "open_in_darktable",
    "pack_negadoctor_params",
]
