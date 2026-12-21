# COCO perception

Uses [GenEval](https://github.com/djghosh13/geneval)'s own code and models, so that COCO images are
judged the way GenEval judges them.

| Step | What is used |
|---|---|
| Find objects | GenEval's Mask2Former detector, trained on COCO. It also gives the object type |
| Name the color | CLIP ViT-L/14 on the masked object, with GenEval's three prompts |
| Relations | GenEval's `relative_position()`: left, right, above, below. A pair can have none |
| Region | Quarter of the image that holds the center of the box (shared with CLEVR) |

## Files

| File | Role |
|---|---|
| `perception.py` | Calls GenEval and returns the objects in our format |
| `relations.py` | Calls GenEval's position rule |
| `geneval/evaluate_images.py` | GenEval's code. Our few changes are marked `CCIG` |
| `geneval/object_names.txt`, `download_models.sh`, `LICENSE` | Copied from GenEval unchanged |

## Our choices

- **Threshold.** GenEval keeps detections above 0.3, or above 0.9 for prompts about a number of
  objects. We always use 0.9, because all our prompts say how many objects the scene has.
- **Other objects.** The detector also knows people and oranges (the fruit), which are not in our
  COCO domain. They are ignored and do not count as objects.

## Install

Use a separate environment, because GenEval needs older packages than CLEVR perception:

```bash
# torch 2.0 for your CUDA version, for example 11.8
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html
pip install -r requirements-coco.txt
pip install --no-deps clip-benchmark==1.4.0

bash src/perception/coco/geneval/download_models.sh <models folder>
```

`clip-benchmark` is installed with `--no-deps` because it would otherwise downgrade torch.

## Run

```bash
python -m src.run --method perception --domain coco \
  --images-dir <images> --prompts-file ../data/ccig_eval_dataset/coco_1_scenes_SAT.jsonl \
  --manifest <images>/manifest.jsonl --geneval-models <models folder>
```

`--detector` and `--attribute-classifier` are ignored for COCO.
