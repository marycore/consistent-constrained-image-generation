# ccig-dataset-gen

Creates the CCIG text prompts. Each prompt states one or more constraints on a scene, for example
"There is at most one cylinder object." There are nine classes of constraints, C1 to C9, listed in
[constraint_templates/README.txt](src/eval_dataset_gen/constraint_templates/README.txt).

The package has two independent pipelines:

| Pipeline | What it does | Domains |
|---|---|---|
| [eval_dataset_gen](src/eval_dataset_gen/README.md) | Writes new prompts for image generation, and checks with a solver whether each one can be satisfied | CLEVR, COCO |
| [finetune_dataset_gen](src/finetune_dataset_gen/README.md) | Writes captions that are true of existing CLEVR images, for fine-tuning | CLEVR |

Neither pipeline creates images.

## Shared code

The files in `src/common/` define what prompts can talk about and how they are worded:

| File | Contents |
|---|---|
| `domain_clevr.py` | CLEVR objects, properties and relations |
| `domain_coco.py` | COCO objects, properties and relations, plus the rules that keep scenes realistic |
| `verbalize_clevr.py` | Turns CLEVR constraints into English, for both pipelines |
| `verbalize_coco.py` | Turns COCO constraints into English |

[Why there are two verbalizers](src/eval_dataset_gen/README.md#two-verbalizers) is explained in the
evaluation README.

## Requirements

- Python 3
- `eval_dataset_gen`: the `clingo` solver, available on your `PATH`
- `finetune_dataset_gen`: `numpy`, `Pillow` and `matplotlib`

Generated data is stored in the `data/` folder at the root of the repository.
