"""
Solve instantiated constraints, setting unrealistic ones apart from contradictory ones.

A constraint like "every elephant is purple" is logically satisfiable but not realistic.
Labelling it UNSAT would be wrong, and keeping it as SAT would ask for an absurd image, so it
gets the status UNREALISTIC and run.py drops it. UNSAT always means a logical contradiction.

Realism is checked at two levels:
  - the scene: some realistic scene satisfies all constraints together;
  - the wording: whatever a constraint mentions together must be able to occur together. This
    catches prompts that realistic scenes satisfy only trivially ("no elephant is purple").
"""

import re
from functools import lru_cache
from typing import List, Tuple

from .domain import realism_asp
from .solve import solve

_PROP_RE = re.compile(r"(not\s+)?(hasProperty\(\s*(\w+)\s*,\s*\w+\s*,\s*\w+\s*\))")
_REL_RE = re.compile(r"hasRelationship\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)")


def mentioned_patterns(rule_text: str) -> List[str]:
    """
    ASP constraints requiring what each rule of a constraint mentions to actually occur.

    The non-negated properties of a rule form its base pattern. Relations and negated
    properties are added to it one at a time, because a rule can mention alternatives that
    exclude each other (neither red nor blue; left but not right).

    Example: "no cat is red" gives one pattern, requiring that a red cat can exist. "Some object
    is neither red nor blue" gives two: a red object can exist, and a blue object can exist.
    """
    patterns = []
    for rule in rule_text.split("."):
        base, extras = [], []
        for negated, atom, _ in _PROP_RE.findall(rule):
            (extras if negated else base).append(atom)
        extras += [m.group(0) for m in _REL_RE.finditer(rule)]
        for extra in extras or [None]:
            atoms = list(dict.fromkeys(base + ([extra] if extra else [])))
            if not atoms:
                continue
            variables = sorted({v for a in atoms for v in _variables(a)})
            body = [f"object({v})" for v in variables] + atoms
            body += [f"{a} != {b}" for i, a in enumerate(variables) for b in variables[i + 1:]]
            # Pick one group of objects matching the pattern, so that realism.lp can check the
            # mentioned relation for those objects only.
            head = f"mentioned({', '.join(variables)})"
            pattern = f"1 {{ {head} : {', '.join(body)} }} 1.\n"
            relation = _REL_RE.fullmatch(extra) if extra else None
            if relation:
                x, y, direction = relation.groups()
                pattern += f"mentioned_relation({x}, {y}, {direction}) :- {head}.\n"
            if pattern not in patterns:
                patterns.append(pattern)
    return patterns


def _variables(atom: str) -> List[str]:
    return [a for a in re.findall(r"\w+", atom)[1:] if a[0].isupper()]


@lru_cache(maxsize=1024)
def _status(program: str, realism: str, time_limit: int, clingo_bin: str) -> str:
    return solve(program + realism, n_models=1, time_limit=time_limit, clingo_bin=clingo_bin)[0]


def solve_realistic(
    domain: str,
    background: str,
    rules: List[str],
    *,
    n_models: int = 1,
    time_limit: int = 10,
    clingo_bin: str = "clingo",
) -> Tuple[str, List[List[str]]]:
    """
    Like solve(), for background + rules, with the extra status UNREALISTIC:

      something mentioned cannot occur realistically   -> UNREALISTIC  ("no cat is red")
      a realistic scene satisfies all rules            -> SAT
      only an unrealistic scene does                   -> UNREALISTIC  ("at least 3 ovens")
      no scene does                                    -> UNSAT

    For a domain without realism rules this is exactly solve().
    """
    program = background + "".join(rule + "\n" for rule in rules)
    options = dict(time_limit=time_limit, clingo_bin=clingo_bin)
    realism = realism_asp(domain)
    if not realism:
        return solve(program, n_models=n_models, **options)

    def only_unrealistic(extra: str) -> bool:
        """No realistic scene satisfies it, but that is not because it is contradictory."""
        candidate = background + "\n" + extra
        return (_status(candidate, realism, **options) == "UNSAT"
                and _status(candidate, "", **options) != "UNSAT")

    if any(only_unrealistic(p) for rule in rules for p in mentioned_patterns(rule)):
        return "UNREALISTIC", []

    status, models = solve(program + realism, n_models=n_models, **options)
    if status != "UNSAT":
        return status, models
    status = _status(program, "", **options)
    if status != "UNSAT":
        return ("UNREALISTIC" if status == "SAT" else status), []
    # Contradictory together; each constraint on its own should still be realistic.
    if len(rules) > 1 and any(only_unrealistic(rule + "\n") for rule in rules):
        return "UNREALISTIC", []
    return "UNSAT", []
