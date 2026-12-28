from __future__ import annotations

from pathlib import Path

from ..common.dataset_gen import solve
from ..common.io import write_json
from ..common.types import MatchedItem, PerceptionResult
from .registry import build_perception
from .scene_graph import build_scene_facts, to_graph_dict
from .top_p import possible_scenes
import json
import numpy as np

def is_empty_white_image(image, threshold=245, fraction=0.99):
    arr = np.asarray(image.convert("RGB"))

    white = np.all(arr >= threshold, axis=2)

    return white.mean() >= fraction

# The score of one image. Without top-p there is one scene, so the list has one
# result. With top-p there is one result for each of the max_scenes most likely combinations of
# property values, best first; the boxes and the number of objects are the same in all of them.
def evaluate_scenes(
    item: MatchedItem,
    scenes_per_image: list,
    pairwise_relations,
    top_p: bool = False,
    max_scenes: int = 50,
) -> list[PerceptionResult]:
    scenes = possible_scenes(scenes_per_image, max_scenes) if top_p else [(scenes_per_image, None)]
    results = [
        _evaluate_scene(item, objects, pairwise_relations, probability)
        for objects, probability in scenes
    ]
    if top_p:
        print(f"[ok]   {item.id}: {len(results)} scene(s), {sum(r.score for r in results)} with score 1")
    return results


# One scene, where every property has one value. These are the lines that were in run_perception
# before; only scene_probability is new.
def _evaluate_scene(
    item: MatchedItem, objects: list, pairwise_relations, probability: float | None,
) -> PerceptionResult:
    if len(objects) != item.record.number_of_objects:
        if probability is None:
            print('Number of objects do not match')
        return PerceptionResult(
            id=item.id,
            prompt_field=item.prompt_field,
            image_path=str(item.image_path),
            instantiated_rule=item.record.instantiated_rule,
            dataset_status=item.record.status,
            score = 0,
            objects = objects,
            scene_graph= None,
            clingo_program=None,
            success=True,
            error='number of objects not satisfied',
            scene_probability=probability,
        )

    facts = build_scene_facts(objects, pairwise_relations)
    # instantiated_rule uses free ASP variables (X, Y, ...) bound over object(X),
    # not literal object ids -- it applies unchanged no matter how perception
    # numbered the detected objects here.
    program = f"{facts}\n" + "\n".join(item.record.instantiated_rule)

    predicted_status, _ = solve(program, n_models=1, time_limit=10)
    if predicted_status == item.record.status:
        score = 1
    else:
        score = 0
    if probability is None:
        print(f"[ok]   {item.id}: predicted={predicted_status} dataset={item.record.status}")
    return PerceptionResult(
        id=item.id,
        prompt_field=item.prompt_field,
        image_path=str(item.image_path),
        instantiated_rule=item.record.instantiated_rule,
        dataset_status=item.record.status,
        score = score,
        objects = objects,
        scene_graph=to_graph_dict(objects, pairwise_relations),
        clingo_program=program,
        success=True,
        error=None,
        scene_probability=probability,
    )


# top_p: false works as before; true evaluates several possible scenes per image. top_p_value is the
# cumulative probability to reach per property, and max_scenes limits the scenes per image. In both
# modes "results" is a list with one list per image.
def run_perception(
    items: list[MatchedItem],
    domain: str,
    detector_name: str,
    attribute_classifier: str,
    device: str | None,
    out_path: str | Path,
    manifest:str|Path, 
    geneval_models: str | Path | None = None,
    use_object_list: bool = True,
    top_p: bool = False,
    top_p_value: float = 0.9,
    max_scenes: int = 50,
) -> None:
    from PIL import Image

    perception = build_perception(domain, detector_name, attribute_classifier, device, geneval_models)

    results: list[list[PerceptionResult]] = []
    with open(manifest, "r") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    for item in manifest:
        if item["error"] is not None:
            print('No image generated:', item['id'])
            results.append(
                    [PerceptionResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=str(item['image_path']),
                    instantiated_rule=None,
                    dataset_status=None,
                    score = 0,
                    objects = None,
                    scene_graph=None,
                    clingo_program=None,
                    success=False,
                    error='No image generated',
                )])

    for item in items:
        try:
            image = Image.open(item.image_path).convert("RGB")
            print('Processing:', item.id, flush=True)
            if is_empty_white_image(image):
                print('white image generated:', item.id)
                if item.record.status == 'SAT':
                    results.append(
                    [PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 0,
                    objects = None,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='white image but SAT',
                )])
                else:#UNSAT
                    results.append(
                    [PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 1,
                    objects = None,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='white image and UNSAT',
                )])
                continue
            if item.record.status == 'UNSAT':
                results.append(
                    [PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 0,
                    objects = None,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='not a white image', )])
                continue
            
            scenes_per_image = perception.perceive_scene(
                image, item.image_path, item.record.object_list if use_object_list else None,
                top_p=top_p, top_p_value=top_p_value)
            results.append(evaluate_scenes(
                item, scenes_per_image, perception.pairwise_relations, top_p, max_scenes))
        except Exception as e:
            results.append(
                [PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = None,
                    objects = None,
                    scene_graph=None,
                    clingo_program=None,
                    success=False,
                    error=repr(e),
                )]
            )
            print(f"[fail] {item.id}: {e}")
        
    write_json(
        out_path,
        {
            "method": "perception",
            "domain": domain,
            "detector": perception.detector_name,
            "attribute_classifier": perception.attribute_classifier,
            "top_p": top_p_value if top_p else None,
            "results": [[r.to_json() for r in image_results] for image_results in results],
        },
    )
