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
from .xdr import export_xdr_avif, export_xdr_pq_png

__all__ = [
    "FILM_STOCK_PRESETS",
    "build_negadoctor_xmp",
    "detect_darktable",
    "estimate_negadoctor_params",
    "export_with_darktable_cli",
    "export_xdr_avif",
    "export_xdr_pq_png",
    "generate_quick_negative_preview",
    "grade_with_darktable_preset",
    "list_film_stock_presets",
    "open_in_darktable",
    "pack_negadoctor_params",
]
