"""COCO perception: an open-vocabulary detector (Grounding DINO or OWLv2) finds the objects, CLIP names their properties."""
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
    """One classifier per property of the domain. Built once per run, because loading CLIP is slow."""
    return {
        prop: build_attribute_classifier(attribute_classifier, prop, labels, device)
        for prop, labels in domain_module.PROPERTIES.items()
    }


def _classify_object_properties(
    views: dict[str, Image.Image],
    classifiers: dict,
    object_list: list[str] | None = None,
) -> dict[str, tuple[str, float]]:
    """Property -> (value, confidence). The type comes first, because the phrases for the other
    properties name it: "a red tie", "a tie made of metal".

    object_list: the types to choose from; None for all types of the domain.
    """
    tight_medium = [views["tight"], views["medium"]]
    shape, confidence = classifiers["shape"].classify_ensemble(tight_medium, labels=object_list)
    return {
        "shape": (shape, confidence),
        "color": classifiers["color"].classify_ensemble([*tight_medium, views["wide"]], context=shape),
        "material": classifiers["material"].classify_ensemble(tight_medium, context=shape),
        "pattern": classifiers["pattern"].classify_ensemble(tight_medium, context=shape),
    }


def _perceive_scene(
    image,
    domain_module,
    detector,
    classifiers: dict,
    object_list: list[str] | None = None,
) -> list[DetectedObject]:

    # Search for all types, so that an object that is not on the prompt's list is still found and counted.
    class_prompts = domain_module.PROPERTIES["shape"]

    boxes = detector.detect(image, class_prompts)

    objects: list[DetectedObject] = []

    for obj_id, bbox in enumerate(boxes):

        # Generate multiple representations of the detected object.
        views = make_object_views(image, bbox)

        properties = _classify_object_properties(
            views,
            classifiers,
            object_list,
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


class CocoPerception:
    """What run.py needs from a domain."""

    def __init__(self, detector_name: str, attribute_classifier: str, device: str | None) -> None:
        self.detector_name = detector_name
        self.attribute_classifier = attribute_classifier
        self.pairwise_relations = pairwise_relations
        self._domain_module = load_domain("coco")
        self._detector = build_detector(detector_name, device=device)
        self._classifiers = _build_property_classifiers(self._domain_module, attribute_classifier, device)

    def perceive_scene(self, image, image_path, object_list=None) -> list[DetectedObject]:
        return _perceive_scene(image, self._domain_module, self._detector, self._classifiers, object_list)
