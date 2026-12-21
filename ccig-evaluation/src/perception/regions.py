from __future__ import annotations

from .types import BBox


def bbox_center(bbox: BBox) -> tuple[float, float]:
    return (bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2


def region_of(cx: float, cy: float, image_w: int, image_h: int) -> str:
    """2x2 grid: r0=top-left, r1=top-right, r2=bottom-left, r3=bottom-right,
    matching REGION_LAYOUT in ccig-dataset-gen's domain_clevr.py/domain_coco.py."""
    left = cx < image_w / 2
    top = cy < image_h / 2
    if top and left:
        return "r0"
    if top and not left:
        return "r1"
    if not top and left:
        return "r2"
    return "r3"
