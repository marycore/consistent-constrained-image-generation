"""
Natural language wording of COCO constraints.

Given a template name (e.g. 'C1_2prop_neg') and its values, verbalize() returns the constraint in
three lengths (short, medium, long) plus the evaluation questions with their expected answers.

An object is described by a list of conditions, each (property, value, holds). _noun() turns such
a list into one phrase, with the object type as the noun:

    color=orange, shape=car                     ->  orange car
    all four properties                         ->  red striped metal car, plain red metal car
    shape=car, not color=red                    ->  car that is not red
    not color=red, not shape=computer_keyboard  ->  object that is neither red nor a computer keyboard
    color=red                                   ->  rejected, see below

Every description must name the object type: "a red car" or "an object that is not a car", never
"a red object". verbalize() returns None for values that break this, and run.py then draws others.

CLEVR has its own wording in verbalize_clevr.py; see "Two verbalizers" in
eval_dataset_gen/README.md.
"""

from __future__ import annotations

from .domain_coco import DIRECTIONS_INV, LABELS, PLURALS

Condition = tuple[str, str, bool]  # (property, value, holds)

_DIRECTION = {
    "left":  "to the left of",
    "right": "to the right of",
    "above": "above",
    "below": "below",
}
_PROPERTY = {"shape": "category"}
_NUMBER = {"1": "one", "2": "two", "3": "three", "4": "four"}


class _NoSensibleWording(Exception):
    """The values cannot be put into a sensible prompt."""


def _require_shape(conditions: list[Condition]) -> None:
    """Reject descriptions that do not say what the object is.

    A negated type is enough only if nothing else is known: "an object that is not a car" is fine,
    "a red object that is not a car" is not.
    """
    wanted, unwanted = _split(conditions)
    if not any(prop == "shape" for prop, _, _ in wanted or unwanted):
        raise _NoSensibleWording


# ── Phrases ─────────────────────────────────────────────────────────────────

def _article(phrase: str) -> str:
    return f"{'an' if phrase[0].lower() in 'aeiou' else 'a'} {phrase}"


def _name(value: str, plural: bool = False) -> str:
    """The name of an object type: 'knife' or 'knives'."""
    name = LABELS.get(value, value)
    if not plural:
        return name
    if value in PLURALS:
        return PLURALS[value]
    return name + ("es" if name.endswith(("s", "x", "ch", "sh")) else "s")


def _word(condition: Condition, plural: bool = False) -> str:
    """One value as it follows 'is': 'red', 'a car'."""
    prop, value, _ = condition
    if prop == "shape":
        return _name(value, True) if plural else _article(_name(value))
    return LABELS.get(value, value)


def _list(words: list[str]) -> str:
    """'red', 'red and metal', 'red, metal, and striped'."""
    if len(words) < 3:
        return " and ".join(words)
    return f"{', '.join(words[:-1])}, and {words[-1]}"


def _describe(values: dict[str, str], noun: str) -> str:
    """Put the adjectives in front of the noun: 'red striped metal car', 'pair of red skis'."""
    pattern = values.get("pattern")
    words = ["plain" if pattern == "plain" else None, values.get("color"),
             LABELS.get(pattern, pattern) if pattern != "plain" else None, values.get("material")]
    adjectives = " ".join(w for w in words if w)
    if not adjectives:
        return noun
    for pair in ("pair of ", "pairs of "):
        if noun.startswith(pair):
            return f"{pair}{adjectives} {noun[len(pair):]}"
    return f"{adjectives} {noun}"


def _not(conditions: list[Condition], plural: bool = False) -> str:
    """'not red', 'neither red nor a car', 'not red, blue, or green'."""
    words = [_word(c, plural) for c in conditions]
    if len(words) == 1:
        return f"not {words[0]}"
    if len(words) == 2:
        return f"neither {words[0]} nor {words[1]}"
    return f"not {', '.join(words[:-1])}, or {words[-1]}"


def _split(conditions: list[Condition]) -> tuple[list[Condition], list[Condition]]:
    return [c for c in conditions if c[2]], [c for c in conditions if not c[2]]


def _clashes(conditions: list[Condition]) -> bool:
    """Whether two conditions give the same property different values, e.g. a cat and a dog."""
    props = [prop for prop, _, _ in conditions]
    return len(props) != len(set(props))


def _noun(conditions: list[Condition], plural: bool = False) -> str:
    """The object without an article: 'orange car that is not ...'."""
    _require_shape(conditions)
    wanted, unwanted = _split(conditions)
    be = "are" if plural else "is"
    if _clashes(wanted):
        phrase = ("objects" if plural else "object") + f" that {be} both " + " and ".join(
            _word(c, plural) for c in wanted)
        return phrase + (f" but {_not(unwanted, plural)}" if unwanted else "")
    values = {prop: value for prop, value, _ in wanted}
    noun = _name(values["shape"], plural) if "shape" in values else ("objects" if plural else "object")
    phrase = _describe(values, noun)
    if unwanted:
        phrase += f" that {be} {_not(unwanted, plural)}"
    return phrase


def _nouns(conditions: list[Condition]) -> str:
    return _noun(conditions, plural=True)


def _a(conditions: list[Condition]) -> str:
    return _article(_noun(conditions))


def _is(conditions: list[Condition]) -> str:
    """What follows 'is': 'red', 'a red car', 'red but not a car'."""
    wanted, unwanted = _split(conditions)
    if not wanted:
        return _not(unwanted)
    if any(prop == "shape" for prop, _, _ in wanted):
        return _a(conditions)
    phrase = _list([_word(c) for c in wanted])
    return phrase + (f" but {_not(unwanted)}" if unwanted else "")


def _count(op: str, n: str, conditions: list[Condition]) -> str:
    """'at most two orange cars'."""
    return f"{op} {_NUMBER.get(n, n)} {_noun(conditions, plural=n != '1')}"


def _every(target: list[Condition], subject: list[Condition]) -> str:
    """'every red object', or 'every other red object' if the subject could be one of them."""
    return f"{'every other' if _can_overlap(target, subject) else 'every'} {_noun(target)}"


def _can_overlap(a: list[Condition], b: list[Condition]) -> bool:
    """Whether one object could match both descriptions."""
    for prop_a, value_a, holds_a in a:
        for prop_b, value_b, holds_b in b:
            if prop_a != prop_b:
                continue
            if holds_a and holds_b and value_a != value_b:
                return False
            if holds_a != holds_b and value_a == value_b:
                return False
    return True


def _capital(text: str) -> str:
    return text[0].upper() + text[1:]


# ── Reading the assignment ──────────────────────────────────────────────────

def _has(a: dict, i: int) -> Condition:
    """Condition i of the template: P<i>' = V<i>'."""
    return a[f"P{i}'"], a[f"V{i}'"], True


def _lacks(a: dict, i: int, value: int | None = None) -> Condition:
    """The negated condition P<i>' != V<value>'. `value` is i unless given."""
    return a[f"P{i}'"], a[f"V{value or i}'"], False


def _dir(a: dict, i: int) -> str:
    return _DIRECTION[a[f"D{i}'"]]


def _op(variant: str) -> tuple[str, str]:
    """The kind of limit in a C8 template, in words and as a sign."""
    if "exact" in variant:
        return "exactly", "="
    return ("at least", ">=") if "atleast" in variant else ("at most", "<=")


# ── One function per constraint class ───────────────────────────────────────

def _c1(variant: str, a: dict) -> dict | None:
    """Some object matches the description."""
    x = {
        "1prop":              lambda: [_has(a, 1)],
        "1prop_neg":          lambda: [_lacks(a, 1)],
        "1prop_2val_neg":     lambda: [_lacks(a, 1), _lacks(a, 1, 2)],
        "1prop_3val_neg":     lambda: [_lacks(a, 1), _lacks(a, 1, 2), _lacks(a, 1, 3)],
        "2prop":              lambda: [_has(a, 1), _has(a, 2)],
        "2prop_neg":          lambda: [_lacks(a, 1), _lacks(a, 2)],
        "2prop_mix_neg":      lambda: [_has(a, 1), _lacks(a, 2)],
        "3prop":              lambda: [_has(a, 1), _has(a, 2), _has(a, 3)],
        "4prop":              lambda: [_has(a, 1), _has(a, 2), _has(a, 3), _has(a, 4)],
        "4prop_mix_neg":      lambda: [_has(a, 1), _has(a, 2), _lacks(a, 3), _lacks(a, 4)],
        "3prop_val_mix_neg":  lambda: [_has(a, 1), _has(a, 2), _lacks(a, 3), _lacks(a, 3, 4)],
    }.get(variant)
    if x is None:
        return None
    x = x()
    subqa = {
        f"Does the image contain at least one {_noun(x)}?": "yes",
        f"How many {_nouns(x)} are in the image?": "> 0",
    }
    if variant != "3prop_val_mix_neg":
        subqa[f"State True or False: The image does not contain any {_noun(x)}."] = "False"
    return dict(
        short=f"There is {_a(x)} in the scene." if not _split(x)[1] else f"There is {_a(x)}.",
        medium=f"The scene contains at least one {_noun(x)}.",
        long=f"Among all the objects in the scene, there must be at least one {_noun(x)}. "
             f"There may be more than one.",
        subqa=subqa,
    )


def _c2(variant: str, a: dict) -> dict | None:
    """Every object, or no object, matches the description."""
    if variant in ("1prop", "2prop", "3prop", "4prop"):
        parts = [_has(a, i) for i in range(1, int(variant[0]) + 1)]
        # The number of objects is asked first: it defines n for the questions after it.
        many = lambda: {  # three or four properties
            "How many objects are in the image?": "n",
            f"Is every object in the image {_is(parts)}?": "yes",
            **{f"How many objects are not {_word(p)}?": " = 0" for p in parts},
            f"How many {_nouns(parts)} are in the image?": "= n",
        }
        subqa = {
            "1prop": lambda: {
                "How many objects are in the image?": "n",
                f"Is there any object in the image that is not {_word(parts[0])}?": "no",
                f"How many {_nouns(parts)} are in the image?": "= n",
                f"State True or False: No object is {_is(parts)}.": "False",
            },
            "2prop": lambda: {
                "How many objects are in the image?": "n",
                f"Is every object in the image {_is(parts)}?": "yes",
                f"Is it true that every object in the image is {_word(parts[0])}?": "yes",
                f"Is it true that every object in the image is {_word(parts[1])}?": "yes",
                f"How many objects are not {_word(parts[1])}?": " = 0",
                f"How many {_nouns(parts)} are in the image?": "= n",
                f"State True or False: Every object is {_is(parts)}.": "True",
            },
            "3prop": many,
            "4prop": many,
        }[variant]()
        return dict(
            short=f"Every object is {_is(parts)}.",
            medium=f"Every single object in the scene must be {_is(parts)}.",
            long=f"All the objects in the scene follow the same rule: each of them must be "
                 f"{_is(parts)}. There are no exceptions.",
            subqa=subqa,
        )

    if variant == "1prop_2val_neg":
        x, y = [_has(a, 1)], [(a["P1'"], a["V2'"], True)]
        neither = _not(x + y)
        return dict(
            short=f"There are no {_nouns(x)} and no {_nouns(y)}.",
            medium=f"The scene contains no {_nouns(x)} and no {_nouns(y)}.",
            long=f"Every object in the scene must be {neither}. "
                 f"Not even one {_noun(x)} or one {_noun(y)} may appear.",
            subqa={
                f"Does the image contain any {_noun(x)}?": "no",
                f"Does the image contain any {_noun(y)}?": "no",
                f"How many objects in the image are either {_is(x)} or {_is(y)}?": " = 0",
                f"State True or False: Every object is {neither}.": "True",
            },
        )

    x = {
        "1prop_neg":     lambda: [_has(a, 1)],
        "2prop_neg":     lambda: [_has(a, 1), _has(a, 2)],
        "2prop_mix_neg": lambda: [_has(a, 1), _lacks(a, 2)],
        "4prop_neg":     lambda: [_has(a, 1), _has(a, 2), _lacks(a, 3), _lacks(a, 4)],
    }.get(variant)
    if x is None:
        return None
    x = x()
    return dict(
        short=f"There are no {_nouns(x)}.",
        medium=f"The scene does not contain any {_nouns(x)}.",
        long=f"The scene must not contain any {_nouns(x)}. Not even one {_noun(x)} may appear.",
        subqa={
            f"Does the image contain any {_noun(x)}?": "no",
            f"How many {_nouns(x)} are in the image?": " = 0",
            f"State True or False: The image does not contain any {_noun(x)}.": "True",
        },
    )


def _c3(variant: str, a: dict) -> dict | None:
    """Every object matching x also matches y."""
    if variant in ("1propA_1prop_neg", "3propA_1propC_neg"):
        n = int(variant[0])
        x, y = [_has(a, i) for i in range(1, n + 1)], [_has(a, n + 1)]
        if _clashes(x + y):
            return None  # "no donut is a dog" is always true
        return dict(
            short=f"There is at least one {_noun(x)}, and no {_noun(x)} is {_is(y)}.",
            medium=f"The scene contains at least one {_noun(x)}. No {_noun(x)} may be {_is(y)}.",
            long=f"The scene must contain at least one {_noun(x)}. "
                 f"Whenever an object is {_is(x)}, it must not be {_is(y)}.",
            subqa={
                f"How many {_nouns(x)} are in the image?": "c > 0",
                f"How many {_nouns(x + y)} are in the image?": " = 0",
                f"How many {_nouns(x + [_lacks(a, n + 1)])} are in the image?": " = c",
                f"State True or False: At least one {_noun(x)} is {_is(y)}.": "False",
            },
        )

    sides = {
        "1propA_1propC":     lambda: ([_has(a, 1)], [_has(a, 2)]),
        "1propA_2propC":     lambda: ([_has(a, 1)], [_has(a, 2), _has(a, 3)]),
        "1propA_neg_1propC": lambda: ([_lacks(a, 1)], [_has(a, 2)]),
        "2propA_1propC":     lambda: ([_has(a, 1), _has(a, 2)], [_has(a, 3)]),
        "1propA_3propC":     lambda: ([_has(a, 1)], [_has(a, 2), _has(a, 3), _has(a, 4)]),
        "2propA_2propC":     lambda: ([_has(a, 1), _has(a, 2)], [_has(a, 3), _has(a, 4)]),
        "2propA_neg_2propC": lambda: ([_has(a, 1), _lacks(a, 2)], [_has(a, 3), _has(a, 4)]),
        "3propA_1propC":     lambda: ([_has(a, 1), _has(a, 2), _has(a, 3)], [_has(a, 4)]),
    }.get(variant)
    if sides is None:
        return None
    x, y = sides()
    if variant == "1propA_1propC" and _clashes(x + y):
        return None  # "every donut is a dog" is impossible, "every donut is a donut" says nothing
    if variant == "1propA_neg_1propC" and x[0][:2] == y[0][:2]:
        return None  # "every object that is not a donut is a donut" is impossible
    subqa = {f"How many {_nouns(x)} are in the image?": "c > 0"}
    if len(y) > 1:
        prop, value, _ = y[0]
        subqa.update({
            **{f"How many {_nouns(x + [part])} are in the image?": " = c" for part in y},
            f"How many {_nouns(x + [(prop, value, False)])} are in the image?": " = 0",
            f"State True or False: At least one {_noun(x)} is not {_word(y[-1])}.": "False",
        })
    else:
        prop, value, _ = y[0]
        without_y = f"How many {_nouns(x + [(prop, value, False)])} are in the image?"
        with_y = f"How many {_nouns(x + y)} are in the image?"
        subqa.update({without_y: " = 0", with_y: " = c"} if variant == "1propA_neg_1propC"
                     else {with_y: " = c", without_y: " = 0"})
        if variant != "2propA_1propC":
            subqa[f"State True or False: At least one {_noun(x)} is not {_is(y)}."] = "False"
    return dict(
        short=f"There is at least one {_noun(x)}, and every {_noun(x)} is {_is(y)}.",
        medium=f"The scene contains at least one {_noun(x)}. Every {_noun(x)} must be {_is(y)}.",
        long=f"The scene must contain at least one {_noun(x)}. "
             f"Whenever an object is {_is(x)}, it must also be {_is(y)}.",
        subqa=subqa,
    )


def _c4(variant: str, a: dict) -> dict | None:
    """Three objects are linked by two relations."""
    if variant in ("1prop_2hop", "1prop_2hop_mix"):
        x, y = [_has(a, 1)], [_has(a, 2)]
        z = [_lacks(a, 3) if variant.endswith("mix") else _has(a, 3)]
        d1, d2 = _dir(a, 1), _dir(a, 2)
        chain = f"{_a(x)} that is {d1} {_a(y)}, which is itself {d2} {_a(z)}"
        return dict(
            short=f"There is {chain}.",
            medium=f"The scene contains three different objects: {chain}.",
            long=f"The scene must contain three different objects. The first is {_a(x)}, the second is "
                 f"{_a(y)}, and the third is {_a(z)}. The first is {d1} the second, and the second "
                 f"is {d2} the third.",
            subqa={
                f"State True or False: The image contains {_a(x)}.": "True",
                f"State True or False: The image does not contain any {_noun(y)}.": "False",
                **({f"State True or False: The image contains {_a(z)}.": "True"}
                   if variant.endswith("mix") else
                   {f"State True or False: The image does not contain any {_noun(z)}.": "False"}),
                f"Does the image contain {_a(x)} that is {d1} {_a(y)}?": "yes",
                f"State True or False: The image does not contain {_a(y)} that is {d2} {_a(z)}.": "False",
                f"Does the image contain {chain}?": "yes",
            },
        )

    if variant in ("1prop_shared", "1prop_shared_mix"):
        x, hub = [_has(a, 1)], [_has(a, 3)]
        y = [_lacks(a, 2) if variant.endswith("mix") else _has(a, 2)]
        d1, d2 = _dir(a, 1), _dir(a, 2)
        links = f"{_a(hub)} that is {d1} {_a(x)} and also {d2} {_a(y)}"
        return dict(
            short=f"There is {links}.",
            medium=f"The scene contains three different objects: {links}.",
            long=f"The scene must contain three different objects. The first is {_a(hub)}, the second "
                 f"is {_a(x)}, and the third is {_a(y)}. The first is {d1} the second and also {d2} "
                 f"the third.",
            subqa={
                f"State True or False: The image contains {_a(x)}.": "True",
                f"State True or False: The image does not contain any {_noun(y)}.": "False",
                f"State True or False: The image does not contain any {_noun(hub)}.": "False",
                f"Does the image contain {_a(hub)} that is {d1} {_a(x)}?": "yes",
                f"State True or False: The image does not contain {_a(hub)} that is {d2} {_a(y)}.": "False",
                f"Does the image contain {links}?": "yes",
            },
        )
    return None


def _c5(variant: str, a: dict) -> dict | None:
    """Every matching pair or triple also meets a condition."""
    d1 = _dir(a, 1)

    if variant == "pair_relA_propC":
        x = [_has(a, 1)]
        _require_shape(x)
        return dict(
            short=f"At least one object is {d1} another object. "
                  f"Every object that is {d1} another object is {_is(x)}.",
            medium=f"The scene contains at least one object that is {d1} another object. "
                   f"Every object that is {d1} another object must be {_is(x)}.",
            long=f"The scene must contain at least one pair of objects in which the first is {d1} the "
                 f"second. In every such pair, the first object must be {_is(x)}.",
            subqa={
                f"How many pairs of objects are in the image in which the first is {d1} the second?": "c > 0",
                f"Does the image contain an object that is {d1} another object?": "yes",
                f"How many objects that are {d1} another object are not {_word(x[0])}?": " = 0",
                f"State True or False: Every object that is {d1} another object is {_is(x)}.": "True",
            },
        )

    x, y = [_has(a, 1)], [_has(a, 2)]
    the_x, the_y = f"the {_noun(x)}", f"the {_noun(y)}"

    if variant == "pair_propA_relC":
        pair = f"pair made up of {_a(x)} and {_a(y)}"
        pairs = f"How many pairs made up of {_a(x)} and {_a(y)} are in the image"
        return dict(
            short=f"There is at least one {pair}. In every such pair, {the_x} is {d1} {the_y}.",
            medium=f"The scene contains at least one {pair}. "
                   f"In every such pair, {the_x} must be {d1} {the_y}.",
            long=f"The scene must contain at least one {pair}, which are two different objects. "
                 f"Whichever {_noun(x)} and {_noun(y)} are chosen, {the_x} must be {d1} {the_y}.",
            subqa={
                f"In every {pair}, is {the_x} {d1} {the_y}?": "yes",
                f"Is there {_a(x)} in the image?": "yes",
                f"State True or False: There is no {_noun(y)} in the image.": "False",
                f"{pairs} in which {the_x} is not {d1} {the_y}?": " = 0",
                f"{pairs}?": "c > 0",
                f"{pairs} in which {the_x} is {d1} {the_y}?": " = c",
            },
        )

    if variant in ("pair_propRelA_propC", "pair_propRelA_RelC"):
        linked = f"{_a(x)} is {d1} {_a(y)}"
        exists = f"at least one {_noun(x)} that is {d1} {_a(y)}"
        subqa = {
            f"Is there {_a(x)} in the image?": "yes",
            f"State True or False: There is no {_noun(y)} in the image.": "False",
        }
        if variant == "pair_propRelA_propC":
            prop, value, _ = _has(a, 3)
            then = f"{the_y} must also be {_word(_has(a, 3))}"
            subqa.update({
                f"State True or False: At least one {_noun(y)} is {_word(_has(a, 3))}.": "True",
                f"How many pairs are in the image in which {linked}?": "c > 0",
                # The answer stays the domain value: the scorer looks it up in PROPERTIES.
                f"If {linked}, what is the {_PROPERTY.get(prop, prop)} of {the_y}?": value,
            })
        else:
            if a["D2'"] in (a["D1'"], DIRECTIONS_INV[a["D1'"]]):
                return None  # "whenever left, also left" says nothing; "also right" is impossible
            d2 = _dir(a, 2)
            then = f"{the_x} must also be {d2} {the_y}"
            subqa.update({
                f"Does the image contain {_a(x)} that is {d1} {_a(y)}?": "yes",
                f"State True or False: Whenever {linked}, {the_x} is also {d2} {the_y}.": "True",
            })
        return dict(
            short=f"There is {exists}. Whenever {linked}, {then}.",
            medium=f"The scene contains {exists}. Each time this is the case, {then}.",
            long=f"The scene must contain {exists}. This has a consequence for every pair of objects "
                 f"in which {linked}: {then}.",
            subqa=subqa,
        )

    if variant in ("triple_propA_RelC", "triple_propRelA_relC"):
        z = [_has(a, 3)]
        the_z, d2 = f"the {_noun(z)}", _dir(a, 2)
        group = f"group of three different objects made up of {_a(x)}, {_a(y)}, and {_a(z)}"
        first, second = f"{the_x} is {d1} {the_y}", f"{the_y} is {d2} {the_z}"
        contains = {
            f"State True or False: The image contains at least one {_noun(x)}.": "True",
            f"State True or False: The image does not contain any {_noun(y)}.": "False",
            f"State True or False: The image contains at least one {_noun(z)}.": "True",
        }
        if variant == "triple_propA_RelC":
            then = f"{first}, and {second}"
            subqa = {
                f"State True or False: In every {group}, {first}.": "True",
                f"State True or False: In every {group}, {the_y} is not {d2} {the_z}.": "False",
            }
        else:
            then = second
            subqa = {
                f"State True or False: The image contains {_a(x)} that is {d1} {_a(y)}.": "True",
                f"State True or False: In every {group}, in which {first}, it is also true that "
                f"{second}.": "True",
            }
            group += f", in which {first}"
        return dict(
            short=f"There is at least one {group}. In every such group, {then}.",
            medium=f"The scene contains at least one {group}. "
                   f"It must be true in every such group that {then}.",
            long=f"The scene must contain at least one {group}. If there are several such groups, "
                 f"the following must be true in each of them: {then}.",
            subqa={**contains, **subqa},
        )
    return None


def _c6(variant: str, a: dict) -> dict | None:
    """One object is related to every object of a kind."""
    sides = {
        "1prop":     lambda: ([_has(a, 1)], [_has(a, 2)]),
        "1prop_neg": lambda: ([_has(a, 1)], [_lacks(a, 2)]),
        "2prop":     lambda: ([_has(a, 1), _has(a, 2)], [_has(a, 3), _has(a, 4)]),
        "2prop_neg": lambda: ([_has(a, 1), _has(a, 2)], [_has(a, 3), _lacks(a, 4)]),
    }.get(variant)
    if sides is None:
        return None
    x, y = sides()
    d, every = _dir(a, 1), _every(y, x)
    subqa = {
        f"How many {_nouns(y)} are in the image?": "c > 0",
        f"How many {_nouns(x)} are in the image?": "d > 0",
        f"Is there one {_noun(x)} that is {d} {every}?": "yes",
    }
    if variant != "1prop_neg":
        subqa[f"State True or False: There is no {_noun(x)} that is {d} {every}."] = "False"
    return dict(
        short=f"There is at least one {_noun(y)}. There is {_a(x)} that is {d} {every}.",
        medium=f"The scene contains at least one {_noun(y)}. "
               f"It also contains at least one {_noun(x)} that is {d} {every}.",
        long=f"The scene must contain at least one {_noun(y)}. There must also be one particular "
             f"{_noun(x)} that is {d} {every} in the scene.",
        subqa=subqa,
    )


def _c7(variant: str, a: dict) -> dict | None:
    """Every object of a kind has other objects related to it."""
    d = _dir(a, 1)

    if variant in ("propRel_propRel", "propRel_propRel_neg"):
        x, y, d2 = [_has(a, 1)], [_has(a, 2)], _dir(a, 2)
        z = [_lacks(a, 3) if variant.endswith("neg") else _has(a, 3)]
        such = f"{_noun(x)} that is {d} {_a(y)}"
        return dict(
            short=f"There is at least one {such}. "
                  f"{_capital(d2)} each such {_noun(x)}, there is {_a(z)}.",
            medium=f"The scene contains at least one {such}. "
                   f"{_capital(d2)} each such {_noun(x)}, there must be a third object: {_a(z)}.",
            long=f"The scene must contain at least one {such}. Whenever {_a(x)} is {d} {_a(y)}, "
                 f"there must also be a third object {d2} the {_noun(x)}: {_a(z)}.",
            subqa={
                f"State True or False: The image does not contain any {_noun(x)}.": "False",
                f"How many {_nouns(x)} that are {d} {_a(y)} are in the image?": "c > 0",
                f"State True or False: Whenever {_a(x)} is {d} {_a(y)}, there is also {_a(z)} "
                f"{d2} the {_noun(x)}.": "True",
                f"If {_a(x)} is {d} {_a(y)}, how many {_nouns(z)} are {d2} the {_noun(x)}?": "d > 0",
            },
        )

    x = [_lacks(a, 1) if variant == "1prop_propRel_neg" else _has(a, 1)]
    if variant in ("1prop_exact", "1prop_exact_neg"):
        y = [_lacks(a, 2) if variant.endswith("neg") else _has(a, 2)]
        n = a["N'"]
        amount, expected = _count("exactly", n, y), f"= {n}"
        there = "there is" if n == "1" else "there are"
    elif variant in ("1prop_propRel", "1prop_propRel_neg"):
        y = [_has(a, 2)]
        amount, expected, there = f"at least one {_noun(y)}", "d > 0", "there is"
    else:
        return None
    return dict(
        short=f"There is at least one {_noun(x)}. {_capital(d)} each {_noun(x)}, {there} {amount}.",
        medium=f"The scene contains at least one {_noun(x)}. "
               f"{_capital(d)} each {_noun(x)}, there must be {amount}.",
        long=f"The scene must contain at least one {_noun(x)}. This rule applies to every "
             f"{_noun(x)} in the scene: {d} it, there must be {amount}.",
        subqa={
            f"How many {_nouns(x)} are in the image?": "c > 0",
            f"State True or False: {_capital(d)} each {_noun(x)}, there is at least one "
            f"{_noun(y)}.": "True",
            f"For each {_noun(x)}, how many {_nouns(y)} are {d} it?": expected,
        },
    )


def _c8(variant: str, a: dict) -> dict | None:
    """The number of matching objects is limited."""
    op, sign = _op(variant)
    n = a["N'"]
    too_many = str(int(n) + 1)
    there = "There is" if n == "1" else "There are"

    if "relational" in variant:
        x, y, d = [_has(a, 1)], [_has(a, 2)], _dir(a, 1)
        amount = _count(op, n, x)
        if variant.endswith("neg"):
            # The rule counts each x for which some y exists that x is not <d>.
            some = f"at least one {_noun(y)}"
            one = n == "1"
            short = f"{_capital(amount)} {'has' if one else 'have'} {some} that " \
                    f"{'it is' if one else 'they are'} not {d}."
            medium = f"In the scene, {short[0].lower()}{short[1:]}"
            counted = f"{_nouns(x)} for which there is {some} that they are not {d}"
        else:
            short = f"{there} {amount} that {'is' if n == '1' else 'are'} {d} {_a(y)}."
            medium = f"The scene contains {amount} that {'is' if n == '1' else 'are'} {d} {_a(y)}."
            counted = f"{_nouns(x)} that are {d} {_a(y)}"
        # "At most" allows zero, so it says nothing about how many x there are in total.
        check = ({f"State True or False: There are at least {_NUMBER.get(too_many, too_many)} {counted}.": "False"}
                 if op == "at most" else
                 {f"State True or False: The image contains {_count('at least', n, x)}.": "True"})
        return dict(
            short=short,
            medium=medium,
            long=f"The scene must satisfy a condition on a number of objects. The number of {counted} "
                 f"must be {op} {_NUMBER.get(n, n)}.",
            subqa={f"How many {counted} are in the image?": f"c {sign} {n}", **check},
        )

    if variant.startswith("1prop"):
        x = [_lacks(a, 1) if variant.endswith("neg") else _has(a, 1)]
    else:
        x = [_has(a, 1), _lacks(a, 2) if variant.endswith("neg") else _has(a, 2)]
    how_many = f"How many {_nouns(x)} are in the image?"
    if variant.startswith("2prop"):
        subqa = {how_many: f"{sign} {n}"}
    elif op == "at least":
        subqa = {how_many: f"c >= {n}",
                 f"State True or False: The image contains {_count(op, n, x)}.": "True"}
    else:
        subqa = {how_many: f" {sign} {n}",
                 f"State True or False: The image contains {_count('at least', too_many, x)}.": "False"}
    return dict(
        short=f"{there} {_count(op, n, x)}.",
        medium=f"The scene contains {_count(op, n, x)}.",
        long=f"The scene must satisfy a condition on a number of objects. The number of {_nouns(x)} "
             f"must be {op} {_NUMBER.get(n, n)}.",
        subqa=subqa,
    )


def _c9(variant: str, a: dict) -> dict | None:
    """There are equally many objects of two kinds."""
    sides = {
        "1prop":     lambda: ([_has(a, 1)], [_has(a, 2)]),
        "2prop":     lambda: ([_has(a, 1), _has(a, 2)], [_has(a, 3), _has(a, 4)]),
        "2prop_mix": lambda: ([_lacks(a, 1), _has(a, 2)], [_lacks(a, 3), _has(a, 4)]),
    }.get(variant)
    if sides is None:
        return None
    x, y = sides()
    if set(x) == set(y):
        return None  # "as many red cars as red cars" says nothing
    subqa = {
        f"How many {_nouns(x)} are in the image?": "c > 0",
        f"How many {_nouns(y)} are in the image?": " = c",
    }
    if variant == "1prop":
        subqa[f"State True or False: The number of {_nouns(x)} is not equal to the number of "
              f"{_nouns(y)}."] = "False"
    return dict(
        short=f"There is at least one {_noun(x)}. "
              f"The number of {_nouns(x)} is equal to the number of {_nouns(y)}.",
        medium=f"The scene contains at least one {_noun(x)}. "
               f"The number of {_nouns(x)} must be equal to the number of {_nouns(y)}.",
        long=f"The scene must contain at least one {_noun(x)}. Two groups must have the same size: "
             f"the {_nouns(x)} and the {_nouns(y)}. There must be exactly as many of the first as of "
             f"the second.",
        subqa=subqa,
    )


_HANDLERS = {
    "C1": _c1, "C2": _c2, "C3": _c3, "C4": _c4,
    "C5": _c5, "C6": _c6, "C7": _c7, "C8": _c8, "C9": _c9,
}


def verbalize(template_stem: str, assignment: dict[str, str]) -> dict | None:
    """
    Describe an instantiated constraint in English.

    Args:
        template_stem: template file name without extension, e.g. 'C1_2prop_neg'.
        assignment:    the value of each placeholder, e.g. {"P1'": "color", "V1'": "red"}.

    Returns:
        {'short': ..., 'medium': ..., 'long': ..., 'subqa': {question: expected answer}},
        or None if the constraint cannot be put into a sensible prompt or the template is not covered.
    """
    cls, _, variant = template_stem.partition("_")
    handler = _HANDLERS.get(cls)
    try:
        return handler(variant, assignment) if handler else None
    except _NoSensibleWording:
        return None
