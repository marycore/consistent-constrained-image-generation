"""CLEVR perception: an open-vocabulary detector finds the objects, CLIP names their properties."""
from __future__ import annotations

from PIL import Image

from ...common.dataset_gen import load_domain
from ..regions import bbox_center, region_of
from ..types import DetectedObject
from .attributes.registry import build_attribute_classifier
from .crop import make_object_views
from .detectors.registry import build_detector
from .relations import pairwise_relations


def _build_property_classifiers(domain_module, attribute_classifier: str, device: str | None) -> dict:
    """One classifier instance per property, built once per run (not per object --
    reloading a CLIP checkpoint per crop would be prohibitively slow). Properties
    come from domain_module.PROPERTIES, never hardcoded, so this generalizes to
    whatever properties a domain defines (e.g. CLEVR's "size", which some
    constraints reference despite the sibling pipeline's ASP generator excluding it
    from its own choice rules)."""
    properties = ["shape", "color", "material"]
    return {
        prop: build_attribute_classifier(attribute_classifier, prop, domain_module.PROPERTIES[prop], device)
        for prop in properties
    }


def _classify_object_properties(
    views: dict[str, Image.Image],
    classifiers: dict,
) -> dict[str, str]:
    """
    Classification order for CLEVR:
      1. shape
      2. color conditioned on predicted shape
      3. material
      4. size

    Different attributes use different image views.
    """

    properties: dict[str, str] = {}

    # Shape: emphasize geometry with tighter views.
    predicted_shape, conf_shape = classifiers["shape"].classify_ensemble(
        [
            views["tight"],
            views["medium"],
        ]
    )
    properties["shape"] = (predicted_shape, conf_shape)

    # Color: use multiple views, conditioned on predicted shape.
    # Example competing prompts:
    #   "a red cube"
    #   "a blue cube"
    #   "a green cube"
    #   ...
    predicted_color, conf_color = classifiers["color"].classify_ensemble([views["tight"],views["medium"],views["wide"],],
        context=predicted_shape,
    )
    properties["color"] = (predicted_color, conf_color)

    # Material: preserve RGB information because lighting,
    # highlights and reflections can be useful.
    predicted_material, conf_material = classifiers["material"].classify_ensemble(
        [
            views["rgb"],
            #views["medium"],
        ]
    )
    properties["material"] = (predicted_material, conf_material)

    # Size: use medium/wide views.
    #predicted_size, _ = classifiers["size"].classify_ensemble(
    #    [
    #        views["medium"],
    #        views["wide"],
    #    ]
    #)
    #properties["size"] = predicted_size

    return properties


# Same views and order as _classify_object_properties, but each property gets a list of
# (value, confidence) pairs: the top-p values. The color is asked separately for each possible
# shape, so "color" is a dictionary: shape -> list of pairs.
def _classify_object_properties_top_p(views: dict[str, Image.Image], classifiers: dict, p: float) -> dict:
    shapes = classifiers["shape"].classify_ensemble([views["tight"], views["medium"]], top_p=p)
    return {
        "shape": shapes,
        "color": {
            shape: classifiers["color"].classify_ensemble(
                [views["tight"], views["medium"], views["wide"]], context=shape, top_p=p)
            for shape, _ in shapes
        },
        "material": classifiers["material"].classify_ensemble([views["rgb"]], top_p=p),
    }


# top_p is a flag: false gives one (value, confidence) pair per property, as before. If it is true,
# each property has the list of values that together reach the probability top_p_value.
def _perceive_scene(
    image,
    domain_module,
    detector,
    classifiers: dict,
    top_p: bool = False,
    top_p_value: float = 0.9,
) -> list[DetectedObject]:

    
    class_prompts = domain_module.PROPERTIES["shape"]

    boxes = detector.detect(image, class_prompts)

    objects: list[DetectedObject] = []

    for obj_id, bbox in enumerate(boxes):

        # Generate multiple representations of the detected object.
        views = make_object_views(image, bbox)

        if top_p:
            properties = _classify_object_properties_top_p(views, classifiers, top_p_value)
        else:
            properties = _classify_object_properties(
                views,
                classifiers,
            )

        cx, cy = bbox_center(bbox)
        region = region_of(
            cx,
            cy,
            image.width,
            image.height,
        )

        objects.append(
            DetectedObject(
                obj_id=obj_id,
                bbox=bbox,
                properties=properties,
                region=region,
            )
        )

    return objects


class ClevrPerception:
    """What run.py needs from a domain."""

    def __init__(self, detector_name: str, attribute_classifier: str, device: str | None) -> None:
        self.detector_name = detector_name
        self.attribute_classifier = attribute_classifier
        self.pairwise_relations = pairwise_relations
        self._domain_module = load_domain("clevr")
        self._detector = build_detector(detector_name, device=device)
        self._classifiers = _build_property_classifiers(self._domain_module, attribute_classifier, device)

    def perceive_scene(self, image, image_path, object_list=None, top_p=False, top_p_value=0.9) -> list[DetectedObject]:
        return _perceive_scene(
            image, self._domain_module, self._detector, self._classifiers, top_p, top_p_value)
