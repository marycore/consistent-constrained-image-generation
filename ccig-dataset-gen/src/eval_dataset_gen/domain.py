"""Eval-side property domain and ASP background loader for CCIG scene generation.

The vocabulary comes from common/domain_<domain>.py, minus "size", which is not part of the ASP
constraint search space.
"""
import importlib
from pathlib import Path
from typing import Dict, List, Optional

#from ..common.domain_clevr import PROPERTIES as _ALL_PROPERTIES, DIRECTIONS as RELATIONS

def load_domain(domain: str):
    """Load domain-specific vocabulary."""
    module = importlib.import_module(f"..common.domain_{domain}", package=__package__)
    return module


def load_verbalizer(domain: str):
    """Load the module that words the domain's constraints: common/verbalize_<domain>.py."""
    return importlib.import_module(f"..common.verbalize_{domain}", package=__package__)


def eval_properties(domain: str, objects: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """The properties used for prompts and their values; `objects` narrows down the shapes."""
    properties = {k: v for k, v in load_domain(domain).PROPERTIES.items() if k != "size"}
    if objects:
        properties["shape"] = list(objects)
    return properties


def sample_object_list(domain: str, rng) -> Optional[List[str]]:
    """Draw the objects one prompt may use, or None if the domain always uses all (CLEVR)."""
    size = getattr(load_domain(domain), "OBJECT_LIST_SIZE", None)
    return rng.sample(load_domain(domain).PROPERTIES["shape"], size) if size else None


COUNTS: List[str] = ["1", "2", "3"]

_ASP_DIR = Path(__file__).parent / "asp_background"


def background_asp(domain:str, n_objects: int = 4, objects: Optional[List[str]] = None) -> str:
    """Return the full background ASP program for a scene with n_objects.
    If `objects` is given, the scene can contain only those object types.

    Property facts and choice rules are generated from PROPERTIES (single source
    of truth). Structural rules (layout, relationships, axioms) come from background.lp
    (shared by all domains) plus background_<domain>.lp, if that file exists.
    """
    PROPERTIES = eval_properties(domain, objects)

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
