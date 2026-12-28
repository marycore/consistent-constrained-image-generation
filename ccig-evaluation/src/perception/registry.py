"""Which perception each domain uses.

The imports are inside the function so that running one domain does not require the packages of
the other. A domain's perception has:

  perceive_scene(image, image_path, object_list, top_p, top_p_value)
                                       -> list of DetectedObject. object_list: the object types the
                                          prompt may use, or None (used by COCO with Grounding DINO).
                                          top_p: several values per property instead of the best one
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
    """detector_name picks the model: "mask2former" is for COCO only, the others are for both domains.
    attribute_classifier is not used by mask2former; geneval_models is used only by it."""
    if domain == "clevr":
        if detector_name == "mask2former":
            raise ValueError("--detector mask2former is only available for --domain coco")
        from .clevr.perception import ClevrPerception

        return ClevrPerception(detector_name, attribute_classifier, device)
    if domain == "coco":
        if detector_name == "mask2former":
            from .coco.perception_mask2trans import CocoPerception

            return CocoPerception(geneval_models, device)
        from .coco.perception_gdino import CocoPerception

        return CocoPerception(detector_name, attribute_classifier, device)
    raise ValueError(f"No perception for domain '{domain}'")
