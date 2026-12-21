from __future__ import annotations

from pathlib import Path

from ..common.dataset_gen import solve
from ..common.io import write_json
from ..common.types import MatchedItem, HumanResult
from .scene_facts_clevr import build_scene_facts_human as clevr_facts
from .scene_facts_coco import build_scene_facts_human as coco_facts
import json

# How the annotated objects become ASP facts: the properties and relations differ per domain.
_SCENE_FACTS = {"clevr": clevr_facts, "coco": coco_facts}

def get_ground_item(ground_items, item_id, item_prompt_field):
    for item in ground_items:
        if int(item.id) == int(item_id) and item.prompt_field.strip() == item_prompt_field.strip():
            return item


def run_human_eval(
    ground_items: list[MatchedItem],
    domain: str,
    annotation_file: str | Path,
    out_path: str | Path,
    manifest:str|Path, 
) -> None:
    from PIL import Image

    build_scene_facts_human = _SCENE_FACTS[domain]
    
    results: list[HumanResult] = []
    with open(manifest, "r") as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    #items with no image generated
    for item in manifest:
        if item["error"] is not None:
            print('No image generated:', item['id'])
            results.append(
                    HumanResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=None,
                    instantiated_rule=None,
                    dataset_status = None,
                    predicted_status=None,
                    score = 0,
                    objects = None,
                    pred_number_of_objects = None,
                    actual_number_of_objects = None, 
                    scene_graph=None,
                    clingo_program=None,
                    success=False,
                    error='No image generated',
                    unreasonable=0,
                ))

    unreasonable = 0
    #items with images generated
    with open(annotation_file, "r") as f:
        file_annotations = json.load(f)
    annotations = file_annotations['annotations']
    for item in annotations:
            g_item = get_ground_item(ground_items, item['id'], item['prompt_field'])
            print('Processing:', item['id'], flush=True)
            if item['number_of_objects'] == 0: 
                print('white image generated:', g_item.id)
                if g_item.record.status == 'SAT':
                    results.append(
                    HumanResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=str(g_item.image_path),
                    instantiated_rule=g_item.record.instantiated_rule,
                    dataset_status = g_item.record.status,
                    predicted_status='UNSAT',
                    score = 0,
                    objects = None,
                    pred_number_of_objects = 0,
                    actual_number_of_objects = g_item.record.number_of_objects,
                    scene_graph=None,
                    clingo_program=None,
                    success=True,
                    error=None,
                    unreasonable=0,
                ))
                else:#UNSAT
                    results.append(
                    HumanResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=str(g_item.image_path),
                    instantiated_rule=g_item.record.instantiated_rule,
                    dataset_status = g_item.record.status,
                    predicted_status='UNSAT',
                    score = 1,
                    objects = None,
                    pred_number_of_objects = 0,
                    actual_number_of_objects = 0,
                    scene_graph=None,
                    clingo_program=None,
                    success=True,
                    error=None,
                    unreasonable=0,
                ))
                continue
            
            #reasonable:- check
            
            if not item["reasonable_scene"]: 
                unreasonable = unreasonable + 1
                results.append(
                    HumanResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=str(g_item.image_path),
                    instantiated_rule=g_item.record.instantiated_rule,
                    dataset_status = g_item.record.status,
                    predicted_status='UNSAT',
                    score = 0,
                    objects = None,
                    pred_number_of_objects = None,
                    actual_number_of_objects = g_item.record.number_of_objects,
                    scene_graph=None,
                    clingo_program=None,
                    success=True,
                    error=None,
                    unreasonable=1,
                ))    
                continue

            objects = item['scene_graph']['objects']
            
            
            facts = build_scene_facts_human(objects)
            # instantiated_rule uses free ASP variables (X, Y, ...) bound over object(X),
            # not literal object ids -- it applies unchanged no matter how perception
            # numbered the detected objects here.
            program = f"{facts}\n" + "\n".join(g_item.record.instantiated_rule)

            predicted_status, _ = solve(program, n_models=1, time_limit=10)
        
            
            if g_item.record.status == 'SAT':
                if predicted_status == g_item.record.status:
                    if item['number_of_objects'] == g_item.record.number_of_objects: 
                        score = 1
                    else:
                        score = 0
                else:
                    score = 0
            else:
                score = 0
           
            
            results.append(
                HumanResult(
                    id=item['id'],
                    prompt_field=item['prompt_field'],
                    image_path=str(g_item.image_path),
                    instantiated_rule=g_item.record.instantiated_rule,
                    dataset_status = g_item.record.status,
                    predicted_status=predicted_status,
                    score = score,
                    objects = objects,
                    pred_number_of_objects = item['number_of_objects'],
                    actual_number_of_objects = g_item.record.number_of_objects,
                    scene_graph=item['scene_graph'],
                    clingo_program=program,
                    success=True,
                    error=None,
                    unreasonable=0,
                )
            )
               
    write_json(
        out_path,
        {
            "method": "human_eval",
            "domain": domain,
            "results": [r.to_json() for r in results],
        },
    )
