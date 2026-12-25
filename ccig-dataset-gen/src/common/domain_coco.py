"""
COCO domain: real-world objects, their color, material and pattern, and their positions in the image.

There are no rules about what is realistic: any object can have any color, material, pattern,
number and position.

Vocabulary: objects, colors and relations follow GenEval (https://github.com/djghosh13/geneval),
which uses COCO's 80 object classes. Differences:
  - no "person": every object here has a color, which GenEval avoids for people
  - no zebra or giraffe: they have a pattern of their own
  - no white: stripes and dots are always white. Otherwise a black object with white stripes
    would look like a white object with black stripes.
  - no fruit "orange": "an orange object" would be ambiguous with the color

Materials and patterns come from GenEval 2 (https://github.com/facebookresearch/GenEval2). The lists
are short so that perception can tell the values apart: no plastic, which looks like metal once
painted, and no checkered, which looks like crossed stripes and has no clear main color.

This file must stay importable on its own (no relative imports): ccig-image-generation loads it
by path. Names are also used as ASP constants, hence the underscores.
"""

from __future__ import annotations

# ═══ 1. Vocabulary ══════════════════════════════════════════════════════════

_OBJECTS: list[str] = [  # 76
    "airplane", "bird", "kite", "car", "bus", "train", "truck", "boat", "bicycle", "motorcycle",
    "traffic_light", "stop_sign", "fire_hydrant", "parking_meter", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "backpack", "handbag", "suitcase",
    "umbrella", "tie", "scissors", "hair_drier", "toothbrush", "frisbee", "sports_ball", "skis",
    "snowboard", "baseball_bat", "baseball_glove", "skateboard", "surfboard", "tennis_racket",
    "bottle", "wine_glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "bench", "chair",
    "couch", "bed", "dining_table", "potted_plant", "vase", "clock", "book", "teddy_bear", "tv",
    "laptop", "computer_mouse", "computer_keyboard", "tv_remote", "cell_phone", "microwave",
    "toaster", "oven", "refrigerator", "sink", "toilet",
]

PROPERTIES: dict[str, list[str]] = {
    "color": ["red", "orange", "yellow", "green", "blue", "purple", "pink",
              "brown", "black"],
    "shape": _OBJECTS,  # the object category; the evaluators look it up as "shape"
    "material": ["wooden", "metal", "stone"],
    "pattern": ["plain", "striped", "polka_dotted"],
}

# Each prompt uses only this many objects, drawn at random; naming all 76 would make it too long.
OBJECT_LIST_SIZE = 10

# Positions in the image, as in GenEval: they compare the centers of the two objects' boxes.
# "Above" means higher in the image, not physically higher. The rules for relations are
# in eval_dataset_gen/asp_background/.
DIRECTIONS: list[str] = ["left", "right", "above", "below"]
DIRECTIONS_INV: dict[str, str] = {"left": "right", "right": "left", "above": "below", "below": "above"}

# Wording used in prompts, where it differs from the name
LABELS: dict[str, str] = {
    **{name: name.replace("_", " ") for name in _OBJECTS if "_" in name},
    "scissors": "pair of scissors", "skis": "pair of skis", "broccoli": "head of broccoli",
    "tv": "TV", "tv_remote": "TV remote", "polka_dotted": "polka-dotted",
}
# Plurals that do not simply end in -s or -es
PLURALS: dict[str, str] = {
    "scissors": "pairs of scissors", "skis": "pairs of skis", "broccoli": "heads of broccoli",
    "knife": "knives", "sheep": "sheep", "computer_mouse": "computer mice",
}

# ═══ 2. Prompt text ═════════════════════════════════════════════════════════


# The text placed before every prompt. Like CLEVR's, it names the possible values, but only
# the objects drawn for this prompt (its "object_list"). Image models tend to draw a whole list, so the
# text says that not everything on it has to appear.
# with_background asks for a white background. That suits CLEVR renders but contradicts a
# photo, so it is ignored here; it is part of the interface shared with CLEVR.

def _values(names: list[str]) -> str:
    return ", ".join(LABELS.get(name, name) for name in names)


def system_prompt_text(with_background: bool = False, n_objects: int | None = None,
                       objects: list[str] | None = None) -> str:
    count = "" if n_objects is None else f" with exactly {n_objects} objects and nothing else"
    vocabulary = ""
    if objects:  # absent in datasets generated before prompts had an object list
        vocabulary = (
            f"Each object is one of: {_values(objects)}. "
            f"Each object has one main color, one of: {_values(PROPERTIES['color'])}. "
            f"Each object has one material, one of: {_values(PROPERTIES['material'])}. "
            f"Each object has one pattern, one of: {_values(PROPERTIES['pattern'])}. "
            f"Stripes and dots are always white, and the main color is the other color of the object. "
            f"Objects and their properties can repeat, and not all of them have to appear. "
        )
    return (
        f"A single realistic photo of a scene{count}. "
        f"{vocabulary}"
        f"Left, right, above and below refer to positions in the photo. "
        f"The photo must satisfy this constraint: "
    )


def scene_setup_text(n_objects: int = 4, with_background: bool = False,
                     objects: list[str] | None = None) -> str:
    return system_prompt_text(with_background, n_objects, objects)


def scene_unsat_text(with_unsat: bool = False) -> str:
    if with_unsat:
        return " If the scene description is invalid or contains a contradiction, generate an empty scene with white background."
    return ""
