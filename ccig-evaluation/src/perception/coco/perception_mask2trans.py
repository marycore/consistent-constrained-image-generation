"""COCO perception: GenEval's detector and color classifier (see geneval/), extended to material and pattern."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from ...common.dataset_gen import load_domain
from ..regions import bbox_center, region_of
from ..top_p import nucleus
from ..types import BBox, DetectedObject
from .attributes.clip_zero_shot import _PROMPT_TEMPLATES, as_words
from .geneval import evaluate_images as geneval
from .relations import pairwise_relations

DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
CLIP_MODEL = "ViT-L-14"

# GenEval's defaults. It uses the stricter COUNTING_THRESHOLD for prompts about a number of objects.
# All our prompts state how many objects the scene has, so they are all counting prompts.
geneval.THRESHOLD = 0.3
geneval.COUNTING_THRESHOLD = 0.9
geneval.MAX_OBJECTS = 16
geneval.NMS_THRESHOLD = 1.0
_METADATA = {"tag": "counting"}


def _detector_config() -> str:
    """The detector's configuration file, which comes with mmdet."""
    import mmdet

    package = Path(mmdet.__file__).parent
    for configs in (package / ".mim" / "configs", package.parent / "configs"):
        path = configs / "mask2former" / f"{DETECTOR}.py"
        if path.exists():
            return str(path)
    raise FileNotFoundError(f"mmdet {mmdet.__version__} has no configuration for {DETECTOR}")


class CocoPerception:
    """What run.py needs from a domain."""

    def __init__(self, models_dir: str | Path | None, device: str | None) -> None:
        domain_module = load_domain("coco")
        self.detector_name = f"geneval:{DETECTOR}"
        self.attribute_classifier = f"geneval:{CLIP_MODEL}"
        self.pairwise_relations = pairwise_relations
        if geneval.MISSING_PACKAGE is not None:
            raise RuntimeError(
                "COCO perception needs GenEval's packages: see src/perception/coco/README.md"
            ) from geneval.MISSING_PACKAGE
        if models_dir is None or not (Path(models_dir) / f"{DETECTOR}.pth").exists():
            raise FileNotFoundError(
                f"{DETECTOR}.pth not found in {models_dir}. Download it with "
                "src/perception/coco/geneval/download_models.sh and pass --geneval-models <folder>.")

        # GenEval keeps its models and settings in module variables, which its main() sets.
        geneval.args = SimpleNamespace(
            model_config=_detector_config(), model_path=str(models_dir),
            options={"model": DETECTOR, "clip_model": CLIP_MODEL})
        geneval.DEVICE = device or geneval.DEVICE
        (geneval.object_detector,
         (geneval.clip_model, geneval.transform, geneval.tokenizer),
         geneval.classnames) = geneval.load_models(geneval.args)

        # CLIP chooses only among our colors: GenEval's without white.
        geneval.COLORS = list(domain_module.PROPERTIES["color"])
        geneval.COLOR_CLASSIFIERS.clear()
        self._values = {prop: domain_module.PROPERTIES[prop] for prop in ("material", "pattern")}
        self._text_features = {}
        # GenEval writes "traffic light", our domain writes traffic_light.
        self._objects = {name.replace("_", " "): name for name in domain_module.PROPERTIES["shape"]}
        unknown = set(self._objects) - set(geneval.classnames)
        if unknown:
            raise ValueError(f"GenEval's detector does not know: {sorted(unknown)}")

    # all_confidences returns every value with its probability, for each object. The top-p mode needs
    # it, because it chooses several values per object instead of only the best one.
    def _classify(self, image, found, classname: str, prop: str, all_confidences: bool = False) -> list:
        """(value, confidence) of one property for each object. Works like geneval.color_classification,
        with the phrases of the Grounding DINO pipeline."""
        import torch

        values = self._values[prop]
        if (classname, prop) not in self._text_features:
            templates = [t.format(label="{c}", context=classname) for t in _PROMPT_TEMPLATES[prop]]
            self._text_features[classname, prop] = geneval.zsc.zero_shot_classifier(
                geneval.clip_model, geneval.tokenizer, [as_words(v) for v in values], templates, geneval.DEVICE)
        crops = torch.utils.data.DataLoader(geneval.ImageCrops(image, found), batch_size=16)
        with torch.no_grad():
            logits, _ = geneval.zsc.run_classification(
                geneval.clip_model, self._text_features[classname, prop], crops, geneval.DEVICE)
        if all_confidences:
            return [list(zip(values, row)) for row in logits.softmax(1).tolist()]
        confidences, indices = logits.softmax(1).max(1)
        return [(values[i], c) for i, c in zip(indices.tolist(), confidences.tolist())]

    # top_p is a flag: false gives one (value, confidence) pair per property, as before. If it is
    # true, color, material and pattern have the list of values that together reach top_p_value.
    # The shape comes from the detector, so its list always has one value with confidence 1.
    def perceive_scene(self, image, image_path, object_list=None, top_p=False, top_p_value=0.9) -> list[DetectedObject]:
        # object_list is not used: the detector gives the type.
        # GenEval opens the file itself.
        image, detected = geneval.detect_objects(str(image_path), _METADATA)
        objects: list[DetectedObject] = []
        for classname, found in detected.items():
            if classname not in self._objects:
                continue
            shape = (self._objects[classname], 1.0)
            colors = geneval.color_classification(
                image, found, classname, with_confidence=True, all_confidences=top_p)
            materials = self._classify(image, found, classname, "material", all_confidences=top_p)
            patterns = self._classify(image, found, classname, "pattern", all_confidences=top_p)
            if top_p:
                shape = [shape]
                colors, materials, patterns = (
                    [nucleus(pairs, top_p_value) for pairs in objects_pairs]
                    for objects_pairs in (colors, materials, patterns))
            for (box, _mask), color, material, pattern in zip(found, colors, materials, patterns):
                bbox = BBox(*(float(v) for v in box[:4]), classname, float(box[4]))
                objects.append(DetectedObject(
                    obj_id=len(objects),
                    bbox=bbox,
                    # (value, confidence) pairs. The type comes from the detector, whose confidence
                    # is already bbox.score, so it is not counted a second time here.
                    properties={"shape": shape, "color": color,
                                "material": material, "pattern": pattern},
                    region=region_of(*bbox_center(bbox), image.width, image.height),
                ))
        ignored = Counter({c: len(f) for c, f in detected.items() if c not in self._objects})
        if ignored:
            print(f"[info] {Path(image_path).name}: ignored, not in our COCO domain: {dict(ignored)}")
        return objects
