"""ASP facts for a human-annotated COCO image.

Uses the same relations as COCO perception, so that the human and the
automatic evaluation of an image differ only in the objects, not in how relations are defined.
"""
from __future__ import annotations

from ..perception.coco.relations import pairwise_relations
from ..perception.scene_graph import build_scene_facts
from ..perception.types import BBox, DetectedObject


def build_scene_facts_human(objects: dict) -> str:
    """objects: id -> {shape, color, material, pattern, region, bbox}, as saved by the annotation app."""
    detected = [
        DetectedObject(
            obj_id=obj,
            bbox=BBox(*props["bbox"][:4], props["shape"], 1.0),
            properties={p: (props[p], 1.0) for p in ("color", "shape", "material", "pattern") if p in props},
            region=props["region"],
        )
        for obj, props in objects.items()
    ]
    return build_scene_facts(detected, pairwise_relations)
