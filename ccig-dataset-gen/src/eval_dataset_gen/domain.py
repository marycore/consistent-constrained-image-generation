"""Eval-side property domain and ASP background loader for CCIG scene generation.

The vocabulary comes from common/domain_<domain>.py, minus "size", which is not part of the ASP
constraint search space. A domain module can also define realism tables (ALLOWED_VALUES,
ALLOWED_RELATIONS, SCENES, MAX_COUNT -- see common/domain_coco.py); realism_asp() turns them into
ASP. All of them are optional: CLEVR defines none.
"""
import importlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

#from ..common.domain_clevr import PROPERTIES as _ALL_PROPERTIES, DIRECTIONS as RELATIONS

def load_domain(domain: str):
    """Load domain-specific vocabulary."""
    module = importlib.import_module(f"..common.domain_{domain}", package=__package__)
    return module


def load_verbalizer(domain: str):
    """Load the module that words the domain's constraints: common/verbalize_<domain>.py."""
    return importlib.import_module(f"..common.verbalize_{domain}", package=__package__)


COUNTS: List[str] = ["1", "2", "3"]

_ASP_DIR = Path(__file__).parent / "asp_background"


def background_asp(domain:str, n_objects: int = 4) -> str:
    """Return the full background ASP program for a scene with n_objects.

    Property facts and choice rules are generated from PROPERTIES (single source
    of truth). Structural rules (layout, relationships, axioms) come from background.lp
    (shared by all domains) plus background_<domain>.lp, if that file exists.
    """
    
    domain_module = load_domain(domain)
    # Domain-specific vocabulary
    _ALL_PROPERTIES = domain_module.PROPERTIES
    
    PROPERTIES: Dict[str, List[str]] = {k: v for k, v in _ALL_PROPERTIES.items() if k != "size"}

    
    lines = [f"object({i})." for i in range(n_objects)]
    for prop, vals in PROPERTIES.items():
        for val in vals:
            lines.append(f"property({prop}, {val}).")
        lines.append("")

    for prop in PROPERTIES:
        lines.append(f"1 {{ hasProperty(X, {prop}, V) : property({prop}, V) }} 1 :- object(X).")
    lines.append("")

    for name in ("background.lp", f"background_{domain}.lp"):
        path = _ASP_DIR / name
        if name != "background.lp" and not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for bl in f:
                bl = bl.strip()
                # Skip comment lines and comments
                if not (bl.startswith("%")):
                    lines.append(bl)

    return "\n".join(lines)


@lru_cache(maxsize=None)
def realism_asp(domain: str) -> str:
    """Return the ASP rules that exclude unrealistic scenes, or "" if the domain defines none.

    Kept separate from background_asp() so that callers can tell a contradictory constraint
    (unsatisfiable without these rules) from a merely unrealistic one.
    """
    module = load_domain(domain)
    allowed_values = getattr(module, "ALLOWED_VALUES", {})
    allowed_relations = getattr(module, "ALLOWED_RELATIONS", {})
    scenes = getattr(module, "SCENES", {})
    max_count = getattr(module, "MAX_COUNT", {})
    if not (allowed_values or allowed_relations or scenes or max_count):
        return ""

    lines = []
    for (prop, val), others in allowed_values.items():
        for other, allowed in others.items():
            lines.append(f"restricts_value({prop}, {val}, {other}).")
            if allowed:
                lines.append(f"allowed_value({prop}, {val}, {other}, ({'; '.join(allowed)})).")
    for (prop, val), relations in allowed_relations.items():
        for direction, partners in relations.items():
            lines.append(f"restricts_relation({prop}, {val}, {direction}).")
            if partners:
                lines.append(f"allowed_relation({prop}, {val}, {direction}, ({'; '.join(partners)})).")
    for scene, objects in scenes.items():
        lines.append(f"scene_type({scene}).")
        lines.append(f"found_in(({'; '.join(objects)}), {scene}).")
    for (prop, val), limit in max_count.items():
        lines.append(f"max_count({prop}, {val}, {limit}).")

    # A rule about a table the domain leaves out would only trigger clingo warnings.
    lines += [f"#defined {p}." for p in (
        "restricts_value/3", "allowed_value/4", "restricts_relation/3", "allowed_relation/4",
        "scene_type/1", "found_in/2", "max_count/3")]
    lines.append((_ASP_DIR / "realism.lp").read_text(encoding="utf-8"))
    return "\n".join(lines)
