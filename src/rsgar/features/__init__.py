"""Five-domain physics-informed feature extraction (Module C)."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

from ..preprocessing import PreprocessedImage
from . import color_luminance, edge_structural, filter_bank, frequency_domain, local_contrast, spatial_ghosting
from ._base import FeatureResult, normalize_subfeatures

FAMILIES = {
    spatial_ghosting.NAME: spatial_ghosting,
    edge_structural.NAME: edge_structural,
    local_contrast.NAME: local_contrast,
    frequency_domain.NAME: frequency_domain,
    color_luminance.NAME: color_luminance,
}
FAMILY_NAMES = tuple(FAMILIES.keys())  # ('spatial', 'edge', 'contrast', 'frequency', 'color')
FAMILY_LABELS = {
    "spatial": "Spatial/Ghosting",
    "edge": "Edge/Structural",
    "contrast": "Local Contrast",
    "frequency": "Frequency",
    "color": "Colour/Luminance",
}
SUBFEATURES = {name: mod.SUBFEATURES for name, mod in FAMILIES.items()}
# ``filter_bank`` (multi-scale Laplacian / LoG columns) is deliberately *not* a family: it adds design
# columns to the gradient-boosted fusion only (see rsgar.features.filter_bank).


def extract_all(pp: PreprocessedImage, cfg: Optional[Mapping] = None, norm_table: Optional[Mapping] = None,
                family_weights: Optional[Mapping] = None,
                families: Sequence[str] = FAMILY_NAMES) -> Dict[str, FeatureResult]:
    """Run every requested feature family and return ``{family: FeatureResult}``."""
    cfg = dict(cfg or {})
    out = {}
    for name in families:
        out[name] = FAMILIES[name].extract(pp, cfg.get(name, {}), norm_table, family_weights)
    return out


__all__ = ["FAMILIES", "FAMILY_NAMES", "FAMILY_LABELS", "SUBFEATURES", "FeatureResult", "extract_all",
           "normalize_subfeatures", "filter_bank"]
