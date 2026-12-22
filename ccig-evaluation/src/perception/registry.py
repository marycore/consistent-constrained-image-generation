"""Which perception each domain uses.

The imports are inside the function so that running one domain does not require the packages of
the other. A domain's perception has:

  perceive_scene(image, image_path)    -> list of DetectedObject
  pairwise_relations(objects)          -> list of (from_id, to_id, direction)
  detector_name, attribute_classifier  -> names of the models, for the results file
"""
from __future__ import annotations

from pathlib import Path


def build_perception(
    domain: str,
    detector_name: str,
    attribute_classifier: str,
    device: str | None,
    geneval_models: str | Path | None = None,
):
    """detector_name and attribute_classifier are for CLEVR, geneval_models is for COCO."""
    if domain == "clevr":
        from .clevr.perception import ClevrPerception

        return ClevrPerception(detector_name, attribute_classifier, device)
    if domain == "coco":
        from .coco.perception-gdino import CocoPerception
        #from .coco.perception-mask2trans import CocoPerception
        return CocoPerception(geneval_models, device)
    raise ValueError(f"No perception for domain '{domain}'")
