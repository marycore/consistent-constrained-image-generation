# perception

The core new capability: turn a generated image into a scene graph, then check it
against the original logical constraint with clingo.

## CLEVR and COCO

Each domain has its own perception, in its own folder. The rest is shared.

| Where | What |
|---|---|
| `clevr/` | Detector (Grounding DINO or OWLv2), CLIP classifiers, left/right/front/behind |
| `coco/` | Two choices: Mask2Former (GenEval's code) or Grounding DINO with CLIP. **How to run each: [coco/README.md](coco/README.md)** |
| this folder | Everything shared: the loop over images, regions, scene graph, clingo check, scoring |

`registry.py` picks the folder from `--domain` and the model from `--detector`. The rest of this page describes the shared steps and
the CLEVR models.

Entry point: `run_perception()` in `run.py`, called once per `--method perception` run
from `src/run.py`. It loops over matched `(image, PromptRecord)` pairs and calls
the domain's `perceive_scene()` once per image, then does the ASP solve + comparison itself.

## Running it

Three inputs are required, run from `ccig-evaluation/` (paths below are
relative to the repo root, `CCIG_Eval/`):

```
python -m src.run \
  --images-dir     data/generated_images/<batch>/          \  # generated PNGs
  --prompts-file   data/ccig_eval_dataset/<domain>_<combo>_scenes_{SAT,UNSAT}.json \  # ground truth
  --method perception \
  --domain clevr \
  --detector owlv2 \          # or grounding-dino (GPU)
  --manifest <images>/manifest.jsonl \ # required: tells which images failed to generate
  --device cpu                # or cuda; omit to auto-detect
```

- **`--images-dir`** — a folder of `{id}-{short|medium|long}.png` files, e.g.
  `data/generated_images/flux.1-dev-batch1-step001921/`. Images are
  matched to records by their filename.
- **`--manifest`** — the `manifest.jsonl` next to the images (written by
  `ccig-image-generation`). Prompts whose image failed to generate score 0.
- **`--prompts-file`** — the ground-truth records for that same domain/batch, e.g.
  `data/ccig_eval_dataset/clevr_1_scenes_SAT.json` (despite the `.json` extension,
  it's one JSON record per line). This is what supplies `instantiated_rule` and
  `status` — it comes from `ccig-dataset-gen`, not from image generation, and there
  is no default path for it; it must always be passed explicitly and match the
  batch `--images-dir` was generated from.

## Pipeline, in order

```
run_perception()                                        run.py
  │
  ├─ build_perception(domain, ...)                        registry.py
  │     -> ClevrPerception                                 clevr/perception.py
  │          detector: GroundingDino | Owlv2               clevr/detectors/
  │          one CLIP classifier per property              clevr/attributes/
  │     -> CocoPerception, one of:
  │          Mask2Former and CLIP (GenEval)                coco/perception_mask2trans.py
  │          Grounding DINO | Owlv2 and CLIP               coco/perception_gdino.py
  │
  └─ for each MatchedItem (image + its PromptRecord):
        │
        ├─ 1-3. FIND OBJECTS AND THEIR PROPERTIES
        │      perception.perceive_scene(image, image_path)
        │      CLEVR: detect boxes, crop each one, then       clevr/perception.py
        │             classify shape -> color -> material     clevr/crop.py
        │      COCO:  mask2former: the detector gives the     coco/perception_mask2trans.py
        │             type, CLIP the color
        │             grounding-dino: CLIP gives both         coco/perception_gdino.py
        │      region_of(cx, cy, W, H) -> "r0".."r3"          regions.py
        │      => one DetectedObject per object               types.py
        │
        ├─ 4. RELATIONS (every pair)
        │      CLEVR: left/right/front/behind                 clevr/relations.py
        │             (compares the box centers)
        │      COCO:  left/right/above/below                  coco/relations.py
        │             (compares the box centers)
        │
        ├─ 5. BUILD ASP FACTS                                scene_graph.py
        │      build_scene_facts(objects)
        │      -> object/1, hasProperty/3, hasRelationship/3 text,
        │         in the exact atom shapes ccig-dataset-gen's
        │         format_scene() parses
        │
        ├─ 6. SOLVE                                          run.py (calls out to)
        │      program = facts + "\n" + item.record.instantiated_rule
        │      solve(program, ...)                           ../common/dataset_gen.py
        │                                                     -> ccig-dataset-gen/src/eval_dataset_gen/solve.py
        │      -> predicted_status ("SAT" | "UNSAT")          (subprocess call to the clingo binary)
        │
        └─ 7. COMPARE + RECORD                                run.py
               agrees_with_dataset = predicted_status == item.record.status
               to_graph_dict(objects)                         scene_graph.py (JSON-friendly scene graph)
               -> PerceptionResult                             ../common/types.py
                  (one per image; appended to results list)

  write_json(out_path, {method, domain, detector, attribute_classifier, results})
                                                               ../common/io.py
```

## Scores

- **`score`**: 1 if the image has the right number of objects and satisfies the constraint, otherwise 0.

### Several scenes per image (`--top-p`)

Without `--top-p`, each property has only its most likely value. With `--top-p`, it keeps the most likely
values until their probabilities add up to `--top-p-value` (default 0.9), for example red 0.60 and orange
0.33. Every combination of the values of all objects is a possible scene with its own `score`.
Only the `--max-scenes` (default 50) most likely scenes are kept.

- CLIP is asked about the color of each possible shape separately, because its answer depends on the shape
  (COCO: also material and pattern).
- `scene_probability` is the product of the confidences of the scene's property values. The analysis uses it
  as the weight when it averages the scenes of an image. The average `score` (0 to 1) is used for
  the means, the correlation and the ROC curve; metrics that need a yes/no answer use `score >= 0.5`.
- The output file is `results-gen-top-p.json` instead of `results-gen.json`.

In both files, `results` has one list per image: with one result, or with one result per scene.

In these cases `score` is set without looking for objects:

| Case | `score` |
|---|---|
| Image generation failed | 0 |
| SAT prompt, blank white image | 0 |
| UNSAT prompt, blank white image | 1 |
| UNSAT prompt, any other image | 0 |

## File-by-file summary

| File | Role |
|---|---|
| `run.py` | Orchestrates the whole pipeline per image; the only place that calls `solve()` and writes `PerceptionResult`s. |
| `registry.py` | Picks the perception of the domain. |
| `top_p.py` | Chooses the top-p values and builds the possible scenes (`--top-p`). |
| `types.py` | `BBox` and `DetectedObject`. |
| `regions.py` | Box center -> quadrant region. |
| `scene_graph.py` | `build_scene_facts()` (ASP text for clingo) and `to_graph_dict()` (JSON for the output file). |
| `clevr/perception.py` | CLEVR objects and properties. |
| `clevr/relations.py` | CLEVR relations. |
| `clevr/detectors/`, `clevr/attributes/`, `clevr/crop.py` | CLEVR models and image crops. See their READMEs. |
| `clevr/perception_accuracy.py` | Measures CLEVR perception against the true CLEVR scenes. |
| `coco/` | See [coco/README.md](coco/README.md). |
| `../common/dataset_gen.py` | Live import shim into `ccig-dataset-gen/src` for `load_domain`, `solve`, `format_scene`. |
| `../common/types.py` | `MatchedItem` (image + `PromptRecord` in), `PerceptionResult` (out). |
| `../common/io.py` | Matches images to prompt records by `id`; writes the final results JSON. |

## Object numbering

`DetectedObject.obj_id` is just the detector's output order (0, 1, 2, ...) — it has
no relationship to any id in the original CLEVR/COCO scene the prompt was generated
from. That's fine because `instantiated_rule` constraints (step 6) use free ASP
variables (`X`, `Y`, ...) bound over `object(X)`, not literal object ids, so they
apply unchanged no matter how perception numbered the detected objects.
