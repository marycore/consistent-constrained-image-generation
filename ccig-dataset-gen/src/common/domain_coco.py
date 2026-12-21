"""
COCO domain: real-world objects, plus rules that keep the prompts realistic.

The file has three parts:
  1. Vocabulary: objects, colors, regions, relations
  2. Realism: colors, scenes, above/below, counts   <- edit here to loosen or tighten the rules
  3. Prompt text

Vocabulary: objects, colors and relations follow GenEval (https://github.com/djghosh13/geneval),
which uses COCO's 80 object classes. Differences:
  - no "person": every object here has a color, which GenEval avoids for people
  - no fruit "orange": "an orange object" would be ambiguous with the color
  - "gray" added to the colors: elephants and metal objects need it

Realism: these rules are hand-written, not derived from COCO or GenEval. Prompts that only an
unrealistic scene could satisfy are dropped. eval_dataset_gen/domain.py turns the rules into ASP.

This file must stay importable on its own (no relative imports): ccig-image-generation loads it
by path. Names are also used as ASP constants, hence the underscores.
"""

from __future__ import annotations

# ═══ 1. Vocabulary ══════════════════════════════════════════════════════════

# The 78 objects. The kinds only serve as shorthand in the rules below.
_KINDS: dict[str, str] = {
    "flying":          "airplane bird kite",
    "vehicle":         "car bus train truck boat",
    "cycle":           "bicycle motorcycle",
    "street_sign":     "traffic_light stop_sign",
    "street_post":     "fire_hydrant parking_meter",
    "pet":             "cat dog",
    "large_animal":    "horse sheep cow elephant bear zebra giraffe",
    "luggage":         "backpack handbag suitcase",
    "personal":        "umbrella tie scissors hair_drier toothbrush",
    "sports":          "frisbee sports_ball skis snowboard baseball_bat baseball_glove "
                       "skateboard surfboard tennis_racket",
    "tableware":       "bottle wine_glass cup fork knife spoon bowl",
    "food":            "banana apple sandwich broccoli carrot hot_dog pizza donut cake",
    "furniture":       "bench chair couch bed dining_table",
    "decoration":      "potted_plant vase clock book teddy_bear",
    "electronics":     "tv laptop computer_mouse computer_keyboard tv_remote cell_phone",
    "small_appliance": "microwave toaster",
    "large_appliance": "oven refrigerator sink toilet",
}
_OBJECTS: list[str] = list(dict.fromkeys(" ".join(_KINDS.values()).split()))

PROPERTIES: dict[str, list[str]] = {
    "color": ["red", "orange", "yellow", "green", "blue", "purple", "pink",
              "brown", "black", "white", "gray"],
    "shape": _OBJECTS,  # the object category; the evaluators look it up as "shape"
    "region": ["r0", "r1", "r2", "r3"],
}

REGION_LAYOUT: dict[str, str] = {
    "r0": "top-left",
    "r1": "top-right",
    "r2": "bottom-left",
    "r3": "bottom-right",
}

# Positions in the image, as in GenEval: they compare the centers of the two objects' boxes.
# "Above" means higher in the image, not physically higher. How relations and regions fit
# together is defined in eval_dataset_gen/asp_background/.
DIRECTIONS: list[str] = ["left", "right", "above", "below"]
DIRECTIONS_INV: dict[str, str] = {"left": "right", "right": "left", "above": "below", "below": "above"}

# Wording used in prompts, where it differs from the name
LABELS: dict[str, str] = {
    **{name: name.replace("_", " ") for name in _OBJECTS if "_" in name},
    "scissors": "pair of scissors", "skis": "pair of skis", "broccoli": "head of broccoli",
    "tv": "TV", "tv_remote": "TV remote",
}
# Plurals that do not simply end in -s or -es
PLURALS: dict[str, str] = {
    "scissors": "pairs of scissors", "skis": "pairs of skis", "broccoli": "heads of broccoli",
    "knife": "knives", "sheep": "sheep", "computer_mouse": "computer mice",
}

# ═══ 2. Realism ═════════════════════════════════════════════════════════════


def _expand(names: str) -> list[str]:
    """The objects meant by a list of kinds and object names, e.g. "pet car" -> cat, dog, car."""
    objects = " ".join(_KINDS.get(name, name) for name in names.split()).split()
    unknown = set(objects) - set(_OBJECTS)
    if unknown:
        raise ValueError(f"Not an object or a kind: {sorted(unknown)}")
    return list(dict.fromkeys(objects))


# ── Colors ──────────────────────────────────────────────────────────────────
# Objects not listed can have any color.

_COLORS: dict[str, str] = {
    # animals
    "cat": "black white gray orange brown",
    "dog": "black white gray brown yellow",
    "horse": "black white brown gray",
    "sheep": "white black brown gray",
    "cow": "black white brown gray",
    "elephant": "gray brown",
    "bear": "brown black white",
    "zebra": "black white",
    "giraffe": "brown orange yellow",
    # food and plants
    "banana": "yellow green brown",
    "apple": "red green yellow",
    "sandwich": "brown white yellow",
    "broccoli": "green purple",
    "carrot": "orange yellow purple",
    "hot_dog": "brown red",
    "pizza": "red yellow orange brown green white",
    "donut": "brown pink white yellow red orange purple blue green black",
    "cake": "brown pink white yellow red orange purple blue green black",
    "potted_plant": "green red pink purple yellow white orange",
    # objects made in few colors
    "stop_sign": "red",
    "traffic_light": "yellow black gray green",
    "tv": "black gray white",
    "tv_remote": "black gray white",
    "oven": "white black gray red blue green yellow",
    "microwave": "white black gray red blue green yellow",
    "sink": "white gray black brown pink blue green",
    "toilet": "white gray black brown pink blue green yellow",
}

ALLOWED_VALUES: dict[tuple[str, str], dict[str, list[str]]] = {
    ("shape", name): {"color": colors.split()} for name, colors in _COLORS.items()
}

# ── Scenes ──────────────────────────────────────────────────────────────────
# All objects of an image must fit in at least one scene.

SCENES: dict[str, list[str]] = {scene: _expand(names) for scene, names in {
    # outdoors
    "street": "airplane bird vehicle cycle street_sign street_post pet horse luggage umbrella tie "
              "sports_ball skateboard bench chair potted_plant clock book cell_phone "
              "bottle cup hot_dog sandwich pizza donut banana apple",
    "cafe_terrace": "bird car cycle street_sign pet luggage umbrella furniture tableware food "
                    "potted_plant vase book cell_phone laptop",
    "park": "flying car truck boat cycle street_sign fire_hydrant pet horse luggage umbrella "
            "frisbee sports_ball baseball_bat baseball_glove skateboard tennis_racket "
            "bench chair dining_table tableware food potted_plant clock book teddy_bear "
            "cell_phone laptop",
    "beach": "flying car truck boat cycle pet horse luggage umbrella frisbee sports_ball surfboard "
             "bench chair bottle wine_glass cup food book cell_phone",
    "snow": "flying vehicle bicycle street_sign fire_hydrant pet horse bear luggage umbrella "
            "skis snowboard bench bottle cup cell_phone",
    "farm": "flying car truck cycle pet horse sheep cow backpack umbrella bench chair bottle cup "
            "banana apple broccoli carrot potted_plant cell_phone",
    "wild": "flying car truck bus boat large_animal backpack",
    "zoo": "bird car large_animal luggage umbrella bench bottle cup banana apple hot_dog sandwich "
           "teddy_bear cell_phone",
    "airport": "airplane bird car bus truck luggage umbrella tie bench chair clock book tv laptop "
               "cell_phone bottle cup sandwich potted_plant",
    # indoors
    "kitchen": "pet bench chair dining_table tableware food small_appliance oven refrigerator sink "
               "potted_plant vase clock book scissors tv laptop cell_phone handbag backpack",
    "living_room": "pet bird bicycle luggage umbrella tie scissors sports_ball baseball_bat "
                   "baseball_glove skateboard tennis_racket tableware food bench chair couch "
                   "dining_table decoration electronics",
    "bedroom": "pet bird luggage umbrella tie scissors hair_drier sports_ball baseball_bat "
               "baseball_glove skateboard surfboard snowboard skis tennis_racket "
               "bottle cup wine_glass bowl food bench chair couch bed decoration electronics",
    "office": "pet bicycle luggage umbrella tie scissors chair couch dining_table decoration "
              "electronics tableware food microwave refrigerator",
    "bathroom": "pet sink toilet toothbrush hair_drier scissors bottle cup handbag chair "
                "potted_plant vase clock book cell_phone",
}.items()}

# ── Above / below ───────────────────────────────────────────────────────────
# Prompts asking for one of these are dropped: (what, is never above what). "Below" follows.
# Everything else is allowed, e.g. "a giraffe above a zebra": it can stand farther back.
# This applies only to what a prompt says, not to every pair of objects in the image.

_HEAVY = "vehicle cycle street_post large_animal furniture large_appliance"
_ON_SURFACES = "tableware food electronics small_appliance vase scissors hair_drier toothbrush"

_NEVER_ABOVE: list[tuple[str, str]] = [
    # a bed above a cup, a car above a sandwich
    (_HEAVY, _ON_SURFACES + " clock"),
    # a cup above a car, a pizza above a horse
    (_ON_SURFACES, "vehicle large_animal"),
    # only flying objects are above airplanes and kites
    (" ".join(set(_OBJECTS) - set(_expand("flying"))), "airplane kite"),
    # only flying objects and other signs are above street signs
    (" ".join(set(_OBJECTS) - set(_expand("flying street_sign"))), "street_sign"),
]

_never_above = {(a, b) for uppers, lowers in _NEVER_ABOVE
                for a in _expand(uppers) for b in _expand(lowers)}

ALLOWED_RELATIONS: dict[tuple[str, str], dict[str, list[str]]] = {
    ("shape", a): {"above": [b for b in _OBJECTS if (a, b) not in _never_above]} for a in _OBJECTS
}

# ── Counts ──────────────────────────────────────────────────────────────────
# The most of one object an image can plausibly hold (images have 3 to 9 objects).

MAX_COUNT: dict[tuple[str, str], int] = {("shape", name): limit for name, limit in {
    "refrigerator": 2,
    "oven": 2,
    "microwave": 2,
    "toaster": 2,
    "train": 3,
    "bed": 4,
    "toilet": 4,
}.items()}

# ═══ 3. Prompt text ═════════════════════════════════════════════════════════


def system_prompt_text(with_background: bool = False) -> str:
    # with_background asks for a white background. That suits CLEVR renders but contradicts a
    # realistic photo, so it is ignored here; it is part of the interface shared with CLEVR.
    regions = "; ".join(f"{r} ({pos})" for r, pos in REGION_LAYOUT.items())
    categories = ", ".join(LABELS.get(name, name) for name in PROPERTIES["shape"])
    colors = ", ".join(PROPERTIES["color"])
    return (
        f"Generate a realistic photo of a plausible everyday scene, divided into 4 regions arranged in a 2x2 grid: {regions}. "
        f"Each object belongs to one category (one of: {categories}), "
        f"has a main color (one of: {colors}), "
        f"and is placed in one of the 4 regions. "
        f"Left, right, above and below refer to positions in the image. "
        f"The scene must additionally satisfy the following constraint: "
    )


def scene_setup_text(n_objects: int = 4, with_background: bool = False) -> str:
    return f"{system_prompt_text(with_background=with_background)} The scene is with {n_objects} objects. "


def scene_unsat_text(with_unsat: bool = False) -> str:
    if with_unsat:
        return " If the scene description is invalid or contains a contradiction, generate an empty scene with white background."
    return ""
