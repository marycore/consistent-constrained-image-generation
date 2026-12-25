from __future__ import annotations

from pathlib import Path

from ..common.dataset_gen import solve
from ..common.io import write_json
from ..common.types import MatchedItem, PerceptionResult
from .registry import build_perception
from .scene_graph import build_scene_facts, to_graph_dict
import json
import math
import numpy as np

def is_empty_white_image(image, threshold=245, fraction=0.99):
    arr = np.asarray(image.convert("RGB"))

    white = np.all(arr >= threshold, axis=2)

    return white.mean() >= fraction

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
) -> None:
    from PIL import Image

    perception = build_perception(domain, detector_name, attribute_classifier, device, geneval_models)

    results: list[PerceptionResult] = []
    lam = 0.5 #test with different values
    with open(manifest, "r") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    for item in manifest:
        if item["error"] is not None:
            print('No image generated:', item['id'])
            results.append(
                    PerceptionResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=str(item['image_path']),
                    instantiated_rule=None,
                    dataset_status=None,
                    score = 0,
                    conf_score = 0,
                    objects = None,
                    scene_graph=None,
                    clingo_program=None,
                    success=False,
                    error='No image generated',
                ))

    for item in items:
        try:
            image = Image.open(item.image_path).convert("RGB")
            print('Processing:', item.id, flush=True)
            if is_empty_white_image(image):
                print('white image generated:', item.id)
                if item.record.status == 'SAT':
                    results.append(
                    PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 0,
                    conf_score = 0, 
                    objects = None,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='white image but SAT',
                ))
                else:#UNSAT
                    results.append(
                    PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 1,
                    conf_score = 1,
                    objects = None,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='white image and UNSAT',
                ))
                continue
            if item.record.status == 'UNSAT':
                results.append(
                    PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 0,
                    conf_score = 0,
                    objects = None,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='not a white image', ))
                continue
            
            objects = perception.perceive_scene(
                image, item.image_path, item.record.object_list if use_object_list else None)
            #GM of confidences of each prediction
            confidences = []
            for o in objects:
                confidences.append(o.bbox.score)
                props_val = o.properties
                for prop in props_val:
                    (val, conf_val) = props_val[prop]
                    confidences.append(conf_val)    
            
            log_reliability = sum(math.log(p) if p > 0 else float("-inf") for p in confidences)
            # n-th root of the product; 0 if nothing was detected
            reliability = math.exp(log_reliability / len(confidences)) if confidences else 0.0
    
            
            
            if (len(objects) != item.record.number_of_objects):
                print('Number of objects do not match')
                if item.record.status == 'SAT':
                    results.append(
                    PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = 0,
                    conf_score = lam * (1-reliability)*(1-0),
                    objects = objects,
                    scene_graph= None,
                    clingo_program=None,
                    success=True,
                    error='number of objects not satisfied', ))
                    
                
                continue
               

            facts = build_scene_facts(objects, perception.pairwise_relations)
            # instantiated_rule uses free ASP variables (X, Y, ...) bound over object(X),
            # not literal object ids -- it applies unchanged no matter how perception
            # numbered the detected objects here.
            program = f"{facts}\n" + "\n".join(item.record.instantiated_rule)

            predicted_status, _ = solve(program, n_models=1, time_limit=10)
            if predicted_status == item.record.status:
                score = 1
            else:
                score = 0
            conf_score = reliability*score+lam*(1-reliability)*(1-score)
            results.append(
                PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = score,
                    conf_score = conf_score,
                    objects = objects,
                    scene_graph=to_graph_dict(objects, perception.pairwise_relations),
                    clingo_program=program,
                    success=True,
                    error=None,
                )
            )
            print(f"[ok]   {item.id}: predicted={predicted_status} dataset={item.record.status}")
        except Exception as e:
            results.append(
                PerceptionResult(
                    id=item.id,
                    prompt_field=item.prompt_field,
                    image_path=str(item.image_path),
                    instantiated_rule=item.record.instantiated_rule,
                    dataset_status=item.record.status,
                    score = None,
                    conf_score = None,
                    objects = None,
                    scene_graph=None,
                    clingo_program=None,
                    success=False,
                    error=repr(e),
                )
            )
            print(f"[fail] {item.id}: {e}")
        
    write_json(
        out_path,
        {
            "method": "perception",
            "domain": domain,
            "detector": perception.detector_name,
            "attribute_classifier": perception.attribute_classifier,
            "results": [r.to_json() for r in results],
        },
    )
