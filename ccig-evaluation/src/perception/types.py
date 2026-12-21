from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float  # pixel coordinates, absolute (not normalized)
    label: str  # the class_prompts text this box matched, e.g. "cube" or "bicycle"
    score: float


@dataclass
class DetectedObject:
    obj_id: int  # 0..N-1, assignment order only -- ASP rules use free variables, not literal ids
    bbox: BBox
    properties: dict[str, str]  # e.g. {"color": "red", "shape": "cube", "material": "rubber"}
    region: str  # "r0".."r3"
