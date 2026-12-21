# Fine-tuning captions

This pipeline writes captions for existing CLEVR images. Every caption states a constraint (C1 to
C9) that is true of its image. The wording is the same as in the CLEVR
[evaluation prompts](../eval_dataset_gen/README.md), because both use
`../common/verbalize_clevr.py`.

Only CLEVR is supported. No images are created or read: all facts come from the CLEVR scenes file,
which lists the objects in each image and their positions.

## How it works

For each image:

1. **Read the scene**: each object's color, shape, size and material, and which objects are left
   of, right of, in front of or behind others. The region (r0 to r3) is computed from the
   object's position in the image.
2. **Find true constraints**: for example, if the image has a small object, "A small object is in
   the scene" is true. At most one constraint is kept per type.
3. **Write the captions**: each constraint gives three captions (short, medium and long), all
   starting with the number of objects.

## Run

Run from the `ccig-dataset-gen` folder:

```bash
mkdir -p my_captions
python -m src.finetune_dataset_gen.compile_dataset \
    --scenes /path/to/CLEVR_v1.0/scenes/CLEVR_train_scenes.json \
    --out my_captions
```

| Option | Meaning |
|---|---|
| `--scenes` | The CLEVR scenes file |
| `--out` | Output **folder**. It must already exist, and the default does not work, so always set it |
| `--seed` | Random seed (default 0) |

It stops after about 20,000 images.

## Output

One file, `clip_pretraining_clevr_train_20k.json`, containing a list of captions:

```json
{
  "id": 0,
  "image_id": 0,
  "image_filename": "CLEVR_train_000000.png",
  "prompt": " There are 3 objects in the scene. A small object is in the scene.",
  "n_objects": 3,
  "style": "short",
  "class": "C1",
  "variant": "1prop"
}
```

`style` is short, medium or long. `class` and `variant` give the type of constraint.

## Files

| File | Role |
|---|---|
| `compile_dataset.py` | Runs the pipeline: reads the scenes and writes the captions |
| `grounders.py` | Finds true constraints, with one function per class |
| `scene_queries.py` | Small helpers, such as "which objects are cubes?" |
