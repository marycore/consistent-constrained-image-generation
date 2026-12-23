from __future__ import annotations

from ..regions import bbox_center
from ..types import DetectedObject


def pairwise_relations(objects: list[DetectedObject]) -> list[tuple[int, int, str]]:
    """Compares the box centers. Returns (from_id, to_id, direction) for every ordered pair.
    y grows downwards in an image, so the object with the smaller y is above the other."""
    relations: list[tuple[int, int, str]] = []
    for obj1 in objects:
        id_a = obj1.obj_id
        c1_x, c1_y = bbox_center(obj1.bbox)
        for obj2 in objects:
            id_b = obj2.obj_id
            if id_a == id_b:
                continue
            c2_x, c2_y = bbox_center(obj2.bbox)
            if c1_x<c2_x:
                relations.append((id_a, id_b, "left"))
                relations.append((id_b, id_a, "right"))
            if c1_y<c2_y:
                relations.append((id_a, id_b, "above"))
                relations.append((id_b, id_a, "below"))
    return relations

'''
# Alternative, not used: GenEval's position rule, which gives no relation for near-ties.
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
'''