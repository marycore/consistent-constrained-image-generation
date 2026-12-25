# Evaluation prompts

This pipeline writes prompts for image generation and labels each one:

- **SAT**: at least one scene satisfies the prompt.
- **UNSAT**: no scene can satisfy it, because it contradicts itself.

## How it works

1. Pick a constraint template, such as "every object must have property P = V".
2. Fill it with random values from the domain: "every object must be red".
3. Write it in English, in a short, a medium and a long version, with questions for evaluation.
4. Ask the solver (clingo) whether a scene with 3 to 9 objects can satisfy it.
5. Save the prompt to the SAT or the UNSAT file.

## Run

Run from the `ccig-dataset-gen` folder:

```bash
# One SAT prompt per template: 71 prompts for COCO, one constraint each
python -m src.eval_dataset_gen.run --domain coco --samples 1 --output my_prompts

# The same in 5 rounds: 71 prompts per round, so the first 71 lines are a complete set
python -m src.eval_dataset_gen.run --domain coco --samples 1 --rounds 5 --output my_prompts

# Only some constraint classes
python -m src.eval_dataset_gen.run --classes C1 C3 --output my_prompts

# 20 SAT prompts that each combine 3 constraints
python -m src.eval_dataset_gen.run --combo 3 --samples 20 --output my_prompts
```

| Option | Meaning | Default |
|---|---|---|
| `--domain` | `clevr` or `coco` | `clevr` |
| `--samples` | SAT prompts per usable template. With `--combo` above 1: SAT prompts in total | 10 |
| `--rounds` | Complete passes over all templates, written one after the other. Only works with `--combo 1` | 1 |
| `--combo` | Constraints per prompt | 1 |
| `--classes` | Constraint classes to use. Only works with `--combo 1` | all |
| `--output` | Output **folder** | `data/ccig_eval_dataset` |
| `--seed` | Random seed; change it to get different prompts | 42 |

**Existing files are overwritten.** Use another `--output` folder to keep earlier results.

`--no_solve`, `--mode` and `--n_objects` are accepted but currently do nothing.

## Output

Two files, `<domain>_<combo>_scenes_SAT.jsonl` and `<domain>_<combo>_scenes_UNSAT.jsonl`. UNSAT
prompts are the contradictions found while searching for SAT ones, so their number varies.

Each line is one prompt:

```json
{
  "id": 1,
  "domain": "clevr",
  "complexity_class": ["C1"],
  "constraint_family": ["1prop"],
  "prompts": {
    "short": "A gray object is in the scene.",
    "medium": "The scene contains at least one gray object.",
    "long": "Among all objects placed in the scene, at least one must be gray. "
  },
  "subqa": {
    "Does the image contain at least one gray object?": "yes",
    "How many objects are gray in the image?": "> 0",
    "State True or False: No object is gray.": "False"
  },
  "instantiated_rule": [":- #count { X : object(X), hasProperty(X, color, gray)} = 0."],
  "asp_template_file": ["C1_1prop.txt"],
  "status": "SAT",
  "number_of_objects": 5
}
```

COCO records also have `object_list`, the 10 objects the prompt may use. With `--rounds` above 1,
records have `round`, the round they belong to.

The other fields in lists have one entry per constraint. `subqa` holds the questions and expected
answers used by the Soft-TIFA evaluation. `id` restarts at 1 in each file.

## Domains

| | CLEVR | COCO |
|---|---|---|
| Properties | shape, color, material, region | shape (the object type), color, material, pattern |
| Relations | left, right, front, behind | left, right, above, below |

CLEVR also has sizes, but this pipeline does not use them.

**Regions** (CLEVR only) are the four quarters of the image:

```
r0 | r1
---+---
r2 | r3
```

**COCO relations** describe positions in the image, as in GenEval. "Above" means higher in the
image, not resting on top. Two objects that are too close together may have no relation at all.

**COCO values.** Material is wooden, metal or stone; pattern is plain, striped or polka-dotted. Stripes and
dots are always white, so white is not a color an object can have. The reasons for these lists are in
`../common/domain_coco.py`.

**Object lists.** COCO has 76 objects, too many to name in a prompt. Each COCO prompt therefore draws
10 of them at random (`OBJECT_LIST_SIZE` in `../common/domain_coco.py`), and both its constraint and
the solver use only those. The list is saved in the record as `object_list`. The text placed before
the prompt during image generation and evaluation names these objects and the possible colors, materials and patterns.

**Every object is named.** COCO prompts always say what an object is: "a car" or "a red car", never
"a red object". Where a template has one property per object, that property is therefore the shape.
Negated descriptions name the shape too: "an object that is not a car". Draws that break this rule
are repeated.

**No realism rules.** Any object can have any color, number and position, so a prompt can ask for a
purple elephant. UNSAT always means a logical contradiction.

**No always-true prompts.** "At most three cups" cannot fail in a scene with 3 objects. For COCO, the
solver checks that some scene breaks each rule; if none does, new values are drawn. CLEVR is not
checked, so that its existing prompts can still be reproduced.

**Templates.** Some templates need up to four different properties. A domain with fewer would skip them.
COCO has four, so it uses all 71.

## Two verbalizers

A verbalizer turns a constraint into English. Each domain has its own, because objects are named
differently:

- **CLEVR** objects are simple shapes, so every value works as a description of an "object":
  "a red object", "a cube object".
- **COCO** objects are real things, so the object type has to be the noun. "A car object" or "an
  object that is car and orange" is not something people would write.

| Domain | File | Example |
|---|---|---|
| CLEVR | `../common/verbalize_clevr.py` | There exists at least one object that is cylinder and cyan in the scene. |
| COCO | `../common/verbalize_coco.py` | There is an orange car in the scene. |

We keep them in separate files for two reasons:

1. **CLEVR wording must not change.** Existing CLEVR prompts, images, results and fine-tuning
   captions all depend on it. With separate files, editing COCO cannot affect CLEVR.
2. **Each file stays simpler.** The sentences are built differently, so one shared file would need
   two versions of most of them.

Only the wording differs. The constraint templates and the solver are the same for both domains.

Keep in mind:

- When you add a constraint template, add its wording to both files.
- When you compare CLEVR and COCO scores, part of the difference can come from the wording.

## Files

| File | Role |
|---|---|
| `run.py` | Runs the whole pipeline |
| `constraint_templates/` | The 71 constraint templates |
| `instantiate.py` | Fills templates with random values |
| `domain.py` | Loads a domain and builds its rules for the solver |
| `solve.py` | Calls clingo |
| `../common/verbalize_<domain>.py` | Turns constraints into English |
| `asp_background/background.lp` | Scene rules shared by all domains |
| `asp_background/background_<domain>.lp` | Extra scene rules for one domain |

## Add a domain

1. Create `../common/domain_<name>.py`, using `domain_clevr.py` as a model.
2. If its relations need their own rules, add `asp_background/background_<name>.lp`.
3. Create `../common/verbalize_<name>.py`. For real-world objects, start from
   `verbalize_coco.py`.
4. Add the name to the `--domain` choices in `run.py`.
