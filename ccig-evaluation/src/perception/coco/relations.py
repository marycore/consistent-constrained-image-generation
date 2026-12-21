from __future__ import annotations

from ..types import DetectedObject
from .geneval import evaluate_images as geneval

geneval.POSITION_THRESHOLD = 0.1  # GenEval's default

_DIRECTION = {"left of": "left", "right of": "right", "above": "above", "below": "below"}


def pairwise_relations(objects: list[DetectedObject]) -> list[tuple[int, int, str]]:
    """GenEval's relative_position() for every ordered pair. Returns (from_id, to_id, direction).
    A pair can have two relations (e.g. left and above), one, or none."""
    relations: list[tuple[int, int, str]] = []
    for obj1 in objects:
        for obj2 in objects:
            if obj1.obj_id == obj2.obj_id:
                continue
            a, b = obj1.bbox, obj2.bbox
            found = geneval.relative_position(
                ([a.x0, a.y0, a.x1, a.y1],), ([b.x0, b.y0, b.x1, b.y1],))
            relations += [(obj1.obj_id, obj2.obj_id, name)
                          for key, name in _DIRECTION.items() if key in found]
    return relations
