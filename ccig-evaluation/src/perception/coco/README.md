# COCO perception

Finds the objects in a COCO image, with their type, color, material, pattern and position. There are two ways to do it.
Choose one with `--detector`:

| | `--detector mask2former` | `--detector grounding-dino` (default) |
|---|---|---|
| Finds objects | Mask2Former, trained on COCO's 80 objects | Grounding DINO base, searches for the names of our 76 objects |
| Object type | From the detector | CLIP chooses among the 10 objects in the prompt; the detector's own label is ignored |
| Color, material, pattern | CLIP on the object cut out along its outline | CLIP on the whole box, background included |
| Keeps detections above | 0.9 | 0.15 |
| Overlapping boxes | Kept: a couch can also be counted as a chair | Merged |
| Environment | Its own, with older packages | The normal one |
| Code | `perception_mask2trans.py`, `geneval/` | `perception_gdino.py`, `detectors/`, `attributes/` |

`mask2former` uses the code and models of [GenEval](https://github.com/djghosh13/geneval).
`--detector owlv2` is a third, lighter option. It works like `grounding-dino`, with another detector.

## Before you start

- Run everything from the `ccig-evaluation` folder. `ccig-dataset-gen` must be next to it.
- `clingo` must be installed (`pip install clingo`).
- A GPU is strongly recommended, above all for Grounding DINO.
- `--prompts-file` must be the file the images were generated from. Images are matched by id only, so a
  different file gives wrong scores without a warning.

## Run Grounding DINO

Install once:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-open.txt clingo
```

Run:

```bash
source .venv/bin/activate
python -m src.run --method perception --domain coco --detector grounding-dino \
  --images-dir <images> --manifest <images>/manifest.jsonl \
  --prompts-file ../data/ccig_eval_dataset/coco_1_scenes_SAT.jsonl \
  --out-dir outputs/<name>/grounding-dino
```

The models are downloaded on the first run (about 2.6 GB).

## Run Mask2Former

Install once, in a separate environment (Python 3.10), because it needs older packages:

```bash
python3.10 -m venv .venv-mask2former && source .venv-mask2former/bin/activate
# torch 2.0 for your CUDA version, for example 11.8. Without a GPU, write cpu instead of cu118.
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html
pip install -r requirements-coco.txt clingo
pip install --no-deps clip-benchmark==1.4.0   # --no-deps: it would otherwise downgrade torch

# detector weights (280 MB)
bash src/perception/coco/geneval/download_models.sh <models folder>
```

Run:

```bash
source .venv-mask2former/bin/activate
python -m src.run --method perception --domain coco --detector mask2former \
  --geneval-models <models folder> \
  --images-dir <images> --manifest <images>/manifest.jsonl \
  --prompts-file ../data/ccig_eval_dataset/coco_1_scenes_SAT.jsonl \
  --out-dir outputs/<name>/mask2former
```

CLIP is downloaded on the first run (about 0.9 GB). `--attribute-classifier` is ignored.

## Output

`<out-dir>/perception/results-gen.json`. Both models use this file name, so give each its own
`--out-dir`; otherwise the second run overwrites the first. Add `--limit 5` for a quick test.

`results` has one list per image, with one result in it. With `--top-p` there are several, one per possible
scene, and the file is `results-gen-top-p.json`. See [Scores](../README.md#scores). Each result has:

- `score`: 1 if the image has the right number of objects and satisfies the constraint, otherwise 0.
- `objects`: what was found. Properties are `[value, confidence]`. For Mask2Former the confidence of the
  type is always 1.0, because it is already in the `score` of the box.
- `scene_graph`: objects and relations. Empty if the number of objects is wrong.

## Good to know

- **Relations** compare the centers of the boxes: left, right, above, below. "Above" means higher in the
  image. GenEval's own rule, which gives no relation for near-ties, is kept in `relations.py` but not used.
- **Mask2Former's threshold.** GenEval uses 0.9 for prompts about a number of objects and 0.3 for the
  others. We always use 0.9, because all our prompts say how many objects the scene has.
- **Choosing among 10 objects.** Each prompt names the 10 objects it may use, and CLIP chooses the type from
  them. If the image shows something else, it gets the closest name on the list. Add `--all-object-types` to
  choose among all 76. Only for Grounding DINO.
- **The phrases CLIP compares** are in `attributes/clip_zero_shot.py`. Both ways use the same ones for material
  and pattern.
- **People, oranges (the fruit), zebras and giraffes** are known to Mask2Former but not in our COCO domain. They
  are ignored.
- **GenEval's code** is in `geneval/`. Our few changes are marked `CCIG`.
