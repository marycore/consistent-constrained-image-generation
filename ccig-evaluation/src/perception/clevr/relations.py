from __future__ import annotations

from ..regions import bbox_center
from ..types import DetectedObject


def pairwise_relations(objects: list[DetectedObject]) -> list[tuple[int, int, str]]:
    """objects: from bb. Returns (from_id, to_id, direction) for every
    ordered pair whose regions are related by the background.lp adjacency table."""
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
                relations.append((id_a, id_b, "behind"))
                relations.append((id_b, id_a, "front"))
    return relations
