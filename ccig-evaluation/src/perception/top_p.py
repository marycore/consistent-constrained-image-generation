"""Top-p (nucleus) selection of property values, and the scenes these values can form."""
from __future__ import annotations

from dataclasses import replace

from .types import DetectedObject

# possible_scenes() never returns more scenes than this.
TOP_SCENES = 3


# Keeps the most likely values until their probabilities add up to at least p. The best value is
# always kept, so a very sure prediction gives a list with one pair.
def nucleus(pairs: list[tuple[str, float]], p: float) -> list[tuple[str, float]]:
    kept: list[tuple[str, float]] = []
    total = 0.0
    for value, confidence in sorted(pairs, key=lambda pair: pair[1], reverse=True):
        kept.append((value, confidence))
        total += confidence
        if total >= p - 1e-9:
            break
    return kept


# All value combinations of one object, with their probability (the product of the confidences).
# A property is either a list of pairs, or a dictionary with one such list per possible shape,
# because CLIP is asked about "a red cube" or "a red sphere" and its answer depends on the shape.
def _object_variants(obj: DetectedObject) -> list[tuple[DetectedObject, float]]:
    variants = []
    for shape, shape_confidence in obj.properties["shape"]:
        combinations = [({"shape": (shape, shape_confidence)}, shape_confidence)]
        for prop, values in obj.properties.items():
            if prop == "shape":
                continue
            pairs = values[shape] if isinstance(values, dict) else values
            combinations = [
                ({**properties, prop: (value, confidence)}, probability * confidence)
                for properties, probability in combinations
                for value, confidence in pairs
            ]
        variants += [(replace(obj, properties=properties), probability) for properties, probability in combinations]
    return variants


# The most likely scenes of one image, best first, as (objects, probability). In each scene every
# property has a single (value, confidence) pair again, like without top-p. Objects are added one by
# one and only the best TOP_SCENES are kept each time, which never loses one of the best scenes.
# A max_scenes below TOP_SCENES lowers the limit further.
def possible_scenes(objects: list[DetectedObject], max_scenes: int) -> list[tuple[list[DetectedObject], float]]:
    limit = min(max_scenes, TOP_SCENES)
    scenes: list[tuple[list[DetectedObject], float]] = [([], 1.0)]
    for obj in objects:
        variants = _object_variants(obj)
        scenes = [
            ([*scene, variant], probability * variant_probability)
            for scene, probability in scenes
            for variant, variant_probability in variants
        ]
        scenes.sort(key=lambda scene: scene[1], reverse=True)
        scenes = scenes[:limit]
    return scenes
