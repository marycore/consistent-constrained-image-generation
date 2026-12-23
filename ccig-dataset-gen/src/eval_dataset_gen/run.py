#!/usr/bin/env python3
"""
CCIG Dataset Generation Pipeline
=================================
Reads ASP constraint template files, instantiates them with random valid
placeholder assignments, solves the resulting ASP programs with clingo,
verbalizes each constraint in short/medium/long natural language, and writes
records to two JSONL files — one for SAT, one for UNSAT.

Usage
-----
Run as a module from ccig-dataset-gen/ (needed for the package imports to resolve):

# 10 SAT prompts per template (default):
    python -m src.eval_dataset_gen.run

# 1 SAT prompt per template for COCO, in a custom output folder:
    python -m src.eval_dataset_gen.run --domain coco --samples 1 --output my_prompts

# Only C1 and C3 templates:
    python -m src.eval_dataset_gen.run --classes C1 C3

See README.md for all options.
"""

import argparse
import itertools
import json
import sys
import random
import re
import hashlib
from pathlib import Path
from collections import defaultdict
from .domain import background_asp, load_verbalizer, sample_object_list
from .instantiate import load_template, sample_assignment, apply_assignment, fits_domain
from .solve import solve


# ── Defaults ────────────────────────────────────────────────────────────────

_REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_DIR = Path(__file__).resolve().parent / "constraint_templates"
DEFAULT_OUTPUT = _REPO_ROOT / "data" / "ccig_eval_dataset"

# ── Record construction ──────────────────────────────────────────────────────

def build_record(
    template_path: Path,
    assignment: dict[str, str],
    rule_text: str,
    status: str,
    record_id: str,
    n_objects: int = 4,
    domain: str = "clevr",
) -> dict:
    stem = template_path.stem

    cls = stem.split("_")[0]

    family = stem.split("_", 1)[1] if "_" in stem else ""

    instantiated_rule = apply_assignment(rule_text, assignment)
    texts = load_verbalizer(domain).verbalize(stem, assignment)
    # verbalize() returns {"short", "medium", "long", "subqa"} -- subqa is a
    # dict[str, str] (question -> expected answer), not a str, so it can't live
    # inside "prompts" (typed dict[str, str] by ccig-evaluation's PromptRecord).
    # It gets its own top-level field instead; see build_combo_record below.
    subqa = texts.pop("subqa", {})

    return {
        "id": record_id,
        "domain": domain,
        "complexity_class": cls,
        "constraint_family": family,
        "prompts": texts,
        "subqa": subqa,
        "instantiated_rule": instantiated_rule,
        "asp_template_file": template_path.name,
        "status": status,
        "number_of_objects": n_objects,
    }

def build_combo_record(
    cls: list[str],
    template_pth: list[Path],
    prompts: list[dict[str,str]],
    instantiated_rules: list[str],
    status: str,
    record_id: str,
    n_objects: int = 4,
    domain: str = "clevr",
    subqas: list[dict[str, str]] | None = None,
    object_list: list[str] | None = None,
) -> dict:

    name_files = []
    for p in template_pth:
        name_files.append(p.name)

    families = []
    for p in template_pth:
        stem = p.stem
        family = stem.split("_", 1)[1] if "_" in stem else ""
        families.append(family)
    if not(isinstance(cls[0], int)):
        complexity_classes = cls
    else:
        complexity_classes = [f"C{c}" for c in cls]

    # Merge each constraint's subqa dict into one, prefixing questions with
    # "Constraint N: " when there's more than one constraint -- same convention
    # already used for the concatenated prompt text below -- so identical
    # questions from different constraints don't collide as duplicate keys.
    subqa: dict[str, str] = {}
    if subqas:
        multi = len(subqas) > 1
        for i, sq in enumerate(subqas, start=1):
            for question, answer in (sq or {}).items():
                key = f"Constraint {i}: {question}" if multi else question
                subqa[key] = answer

    record = {
        "id": record_id,
        "domain": domain,
        "complexity_class": complexity_classes,
        "constraint_family": families,
        "prompts": prompts,
        "subqa": subqa,
        "instantiated_rule": instantiated_rules,
        "asp_template_file": name_files,
        "status": status,
        "number_of_objects": n_objects,
    }
    if object_list:
        record["object_list"] = object_list  # the object types this prompt may use
    return record


def _record_id(template_name: str, assignment: dict, idx: int) -> str:
    content = json.dumps({"t": template_name, "a": assignment}, sort_keys=True)
    h = hashlib.md5(content.encode()).hexdigest()[:6]
    stem = template_name.replace(".txt", "").replace("_", "-")
    return f"{stem}-{h}-{idx:03d}"


def sample_prompt(domain: str, stem: str, rule_text: str, rng: random.Random,
                  object_list: list[str] | None) -> tuple[dict[str, str], dict | None]:
    """
    Fill a template with random values and word it: (assignment, texts).

    Values without a sensible wording are drawn again. The texts are None if no draw had one.
    """
    verbalize = load_verbalizer(domain).verbalize
    for _ in range(500):
        asgn = sample_assignment(domain, rule_text, rng, object_list)
        text = verbalize(stem, asgn)
        if text is not None:
            break
    return asgn, text


def is_always_true(background: str, rule: str, time_limit: int, clingo_bin: str) -> bool:
    """
    True if no scene can break the rule, e.g. "at most three cups" in a scene with 3 objects.

    ":- body." forbids body. Here it becomes "broken :- body.", and the solver looks for a scene
    in which something is broken.
    """
    breakable = re.sub(r"(^|\.\s*):-", r"\1 broken :-", rule)
    status, _ = solve(f"{background}\n{breakable}\n:- not broken.\n",
                      n_models=1, time_limit=time_limit, clingo_bin=clingo_bin)
    return status == "UNSAT"


# ── Main pipeline ────────────────────────────────────────────────────────────

def run(
    template_dir: Path,
    output_path: Path,
    n_samples: int,
    classes: list[str] | None,
    solve_programs: bool,
    n_models: int,
    time_limit: int,
    clingo_bin: str,
    seed: int,
    verbose: bool,
    domain: str = "clevr",
    combo: int = 1,
    rounds: int = 1,
) -> None:
    rng = random.Random(seed)
    random.seed(seed)  # scene sizes and combo templates are drawn from the global generator

    template_files = sorted(
        p for p in template_dir.glob("*.txt")
        if "OLD" not in p.name and p.name != "README.txt"
    )


    if classes:
        template_files = [p for p in template_files
                          if any(p.name.startswith(c + "_") for c in classes)]

    if not template_files:
        print(f"No template files found in {template_dir}", file=sys.stderr)
        sys.exit(1)

    n_found = len(template_files)
    template_files = [p for p in template_files if fits_domain(domain, load_template(p)[1])]
    if len(template_files) < n_found:
        print(f"Skipping {n_found - len(template_files)} templates that need more properties than "
              f"'{domain}' has; {len(template_files)} remain.")

    class_files = defaultdict(list)
    for p in template_files:
        class_num = int(p.name.split("_")[0][1:])  
        class_files[class_num].append(p)
    class_files = dict(class_files)
    output_dir = Path(output_path)  # directory path provided by user
    output_dir.mkdir(parents=True, exist_ok=True)

    sat_path = output_dir / f"{domain}_{combo}_scenes_SAT.jsonl"
    unsat_path = output_dir / f"{domain}_{combo}_scenes_UNSAT.jsonl"
    
    sat_count = unsat_count = total_count = 0
    
    max_attempts = 1000
    attempts = 0
    with open(sat_path, "w") as sat_f, open(unsat_path, "w") as unsat_f:
        #for combinations of templates 
        while(sat_count<n_samples and attempts<max_attempts):
                if combo==1:
                    break
                attempts  =attempts+1
                n_objects = random.randint(3, 9)
                classes = random.sample(range(1, 10), combo)
                selected_templates = []
                for c in classes:
                    file = random.choice(class_files[c])
                    selected_templates.append(file)
                
                
                asgns = []
                prompts = {'short': '', 'medium': '', 'long': ''}
                subqas = []
                instantiated_rules = []
                object_list = sample_object_list(domain, rng)
                background = background_asp(domain, n_objects, object_list)
                cons = 0
                text = None
                for tpl_path in selected_templates:
                    cons = cons+1
                    stem = tpl_path.stem
                    _, rule_text = load_template(tpl_path)
                    asgn, text = sample_prompt(domain, stem, rule_text, rng, object_list)
                    instantiated_rule = apply_assignment(domain, rule_text, asgn)
                    if text is None:
                        break  # no sensible wording for these values
                    prompts['short'] = prompts['short'] + ' Constraint ' + str(cons) + ':' + text['short'] + '\n'
                    prompts['medium'] = prompts['medium'] + ' Constraint ' + str(cons) + ':' + text['medium'] + '\n'
                    prompts['long'] = prompts['long'] + ' Constraint ' + str(cons) + ':' + text['long'] + '\n'
                    subqas.append(text.get('subqa', {}))
                    asgns.append(asgn)
                    instantiated_rules.append(instantiated_rule)
                if text is None:
                    continue
                if domain == "coco" and any(is_always_true(background, rule, time_limit, clingo_bin)
                                            for rule in instantiated_rules):
                    continue

                
                try:
                    status, raw_models = solve(
                            background + "".join(rule + "\n" for rule in instantiated_rules),
                            n_models=n_models,
                            time_limit=time_limit,
                            clingo_bin=clingo_bin,
                            )
                except RuntimeError as e:
                    print(f"  Solver error: {e}", file=sys.stderr)
                    status = "ERROR"

                if status == "SAT":
                    #record_id = _record_id(tpl_path.name, asgn, tpl_sat_count)
                    sat_count += 1
                    record_id = sat_count
                    total_count+=1
                    #for r_m in raw_models:
                    #    scene = format_scene(r_m)
                    #    print(scene)


                elif status == "UNSAT":
                    #record_id = _record_id(tpl_path.name, asgn, tpl_unsat_count)
                    unsat_count += 1
                    record_id = unsat_count
                    total_count+=1

                else:
                    continue  # TIMEOUT, ERROR: not a usable prompt

                record = build_combo_record(classes, selected_templates, prompts, instantiated_rules, status, record_id, n_objects, domain, subqas=subqas, object_list=object_list)
                line = json.dumps(record) + "\n"

                if status == "SAT":
                    sat_f.write(line)
                elif status == "UNSAT":
                    unsat_f.write(line)
        
        if (combo>1 and sat_count < n_samples):
                print('Tried max_attempts =2000 times but could produce:', sat_count, ' satisfiable and ', unsat_count, ' unsatisfiable prompts.')
        
        
        # One round goes through all templates once. Rounds are written one after the other, so the
        # first round is a complete dataset by itself.
        used = defaultdict(list)  # template -> values of its SAT prompts, so rounds do not repeat them
        for round_no, tpl_path in itertools.product(range(1, rounds + 1), template_files):
            if combo>1: 
                break
            if verbose:
                print(f"Processing {tpl_path.name} …")

            _, rule_text = load_template(tpl_path)

            stem = tpl_path.stem
            cls = stem.split("_")[0]
            family = stem.split("_", 1)[1] if "_" in stem else ""

            history_asgn = []
            max_attempts = 2000 
            attempts = 0
            tpl_sat_count = 0
            tpl_unsat_count = 0
            rng_states = None
            while (tpl_sat_count<n_samples and attempts<max_attempts):
                
                attempts  =attempts+1
                flag = True
                n_objects = random.randint(3, 9)
                object_list = sample_object_list(domain, rng)
                while (flag):
                    asgn, text = sample_prompt(domain, stem, rule_text, rng, object_list) #generate an assignment for the rule class - rule_text
                    if (asgn, n_objects, object_list) not in history_asgn:
                        history_asgn.append((asgn, n_objects, object_list))
                        flag  = False


                instantiated_rule = apply_assignment(domain, rule_text, asgn)
                background = background_asp(domain, n_objects, object_list)
                if text is None:
                    continue  # no sensible wording for these values
                if rounds > 1 and asgn in used[stem]:
                    continue
                try:
                    status, raw_models = solve(
                            background + instantiated_rule + "\n",
                            n_models=n_models,
                            time_limit=time_limit,
                            clingo_bin=clingo_bin,
                            )
                except RuntimeError as e:
                    print(f"  Solver error: {e}", file=sys.stderr)
                    status = "ERROR"

                # CLEVR is not checked, so that its existing prompts can still be reproduced.
                if (status == "SAT" and domain == "coco"
                        and is_always_true(background, instantiated_rule, time_limit, clingo_bin)):
                    rng_states = rng_states or (rng.getstate(), random.getstate())
                    continue

                if status == "SAT":
                    if rng_states:
                        # Continue as if the first draw had been kept: replacing one prompt
                        # does not change the prompts after it.
                        rng.setstate(rng_states[0])
                        random.setstate(rng_states[1])
                        rng_states = None
                    #record_id = _record_id(tpl_path.name, asgn, tpl_sat_count)
                    tpl_sat_count += 1
                    sat_count += 1
                    used[stem].append(asgn)
                    record_id = sat_count
                    #for r_m in raw_models:
                    #    scene = format_scene(r_m)
                    #    print(scene)


                elif status == "UNSAT":
                    #_record_id(tpl_path.name, asgn, tpl_unsat_count)
                    tpl_unsat_count += 1
                    unsat_count += 1
                    record_id = unsat_count
                else:
                    if verbose:
                        mark = {"TIMEOUT": "⏱", "UNKNOWN": "?", "ERROR": "!"}.get(status, "?")
                        print(f"  [{mark}] skipped ({status})")
                    continue

                total_count += 1

                # `text` is verbalize()'s full {"short","medium","long","subqa"} dict --
                # split subqa out into its own list so it lands in the record's top-level
                # "subqa" field instead of inside "prompts" (see build_combo_record).
                prompts_only = {k: text[k] for k in ("short", "medium", "long")}
                record = build_combo_record(
                    [cls], [tpl_path], prompts_only, [instantiated_rule], status, record_id,
                    n_objects, domain, subqas=[text.get("subqa", {})], object_list=object_list,
                )
                if rounds > 1:
                    record["round"] = round_no

                line = json.dumps(record) + "\n"

                if status == "SAT":
                    sat_f.write(line)
                elif status == "UNSAT":
                    unsat_f.write(line)

                if verbose:
                    mark = {"SAT": "✓", "UNSAT": "✗"}.get(status, "?")
                    print(f"  [{mark}] {record_id}")
            if (tpl_sat_count < n_samples):
                print('Tried max_attempts =1000 times but could produce:', tpl_sat_count, ' satisfiable and ', tpl_unsat_count, ' unsatisfiable prompts.')
    print(
        f"\nDone. {total_count} records written.\n"
        f"  SAT={sat_count}  → {sat_path}\n"
        f"  UNSAT={unsat_count}  → {unsat_path}"
    )




# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the CCIG constraint dataset from ASP template files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--domain", choices=["clevr", "coco"], default="clevr",
                        help="Which domain's property/value vocabulary to generate against.")
    parser.add_argument("--combo", type=int, default=1,
                        help="the number of constraints per prompt to be satisfied.")
    parser.add_argument("--template_dir", type=Path, default=TEMPLATE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output folder; existing files for the same domain and combo are overwritten.")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=1,
                        help="Repeat the pass over all templates, writing --samples SAT prompts per "
                             "template each time. Only used with --combo 1.")
    parser.add_argument("--n_objects", type=int, default=4)
    parser.add_argument("--mode", choices=["random", "exhaustive"], default="random")
    parser.add_argument("--classes", nargs="+", metavar="C1")
    parser.add_argument("--no_solve", action="store_true")
    parser.add_argument("--n_models", type=int, default=1) 
    parser.add_argument("--time_limit", type=int, default=10)
    parser.add_argument("--clingo", type=str, default="clingo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        template_dir=args.template_dir,
        output_path=args.output,
        n_samples=args.samples, # is nuber of prompts generated?
        classes=args.classes, #complexity
        solve_programs=not args.no_solve,
        n_models=args.n_models, #is this no of plausible scene configurations for a setting? we probably do not need this now
        time_limit=args.time_limit,
        clingo_bin=args.clingo,
        seed=args.seed,
        verbose=args.verbose,
        domain=args.domain,
        combo = args.combo,
        rounds=args.rounds,
    )
