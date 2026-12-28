from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

from .detectors.base import BBox
from .types import DetectedObject

_EVALUATION_SRC = Path(__file__).resolve().parents[3] / "ccig-evaluation" / "src"
_ALIAS = "ccig_evaluation_src"


def _evaluation_module(name: str) -> ModuleType:
    """Both pipelines are called `src`, so ccig-evaluation's is loaded under another name."""
    if not _EVALUATION_SRC.is_dir():
        raise RuntimeError(f"COCO perception needs ccig-evaluation next to this folder: {_EVALUATION_SRC}")
    if _ALIAS not in sys.modules:
        package = ModuleType(_ALIAS)
        package.__path__ = [str(_EVALUATION_SRC)]
        sys.modules[_ALIAS] = package
    return importlib.import_module(f"{_ALIAS}.{name}")


class CocoPerception:
    """The perception of ccig-evaluation, without the confidences of the properties."""

    def __init__(self, detector_name: str, attribute_classifier: str, device: str | None) -> None:
        self._is_empty = _evaluation_module("perception.run").is_empty_white_image
        self._perception = _evaluation_module("perception.registry").build_perception(
            "coco", detector_name, attribute_classifier, device
        )

    def perceive_scene(self, image, image_path, object_list: list[str] | None) -> list[DetectedObject]:
        if self._is_empty(image):
            return []
        return [
            DetectedObject(
                obj_id=obj.obj_id,
                bbox=BBox(obj.bbox.x0, obj.bbox.y0, obj.bbox.x1, obj.bbox.y1, obj.bbox.label, obj.bbox.score),
                properties={name: value for name, (value, _) in obj.properties.items()},
                region=obj.region,
            )
            for obj in self._perception.perceive_scene(image, image_path, object_list)
        ]
