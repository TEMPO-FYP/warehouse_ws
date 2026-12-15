"""
taxonomy_validator.py

Validates the output of the taxonomy classification LLM against formal structural,
semantic, and mathematical consistency rules.
"""

from typing import Any, Dict, List, Optional

from llm_planner.capability_facts import (
    load_environment_requirements,
    requirement_rules,
    rule_applies,
)
from llm_planner.resource_facts import resource_coupling

# The 7 canonical target subclasses supported in TEMPO
TARGET_SUBCLASSES = {
    "ND[ST-SR-IA]",
    "ND[ST-SR-TA]",
    "ID[ST-SR-TA]",
    "XD[ST-SR-IA]",
    "XD[ST-SR-TA]",
    "XD[ST-MR-IA]",
    "XD[ST-MR-TA]",
}

VALID_ROBOT_MODELS = {"ST", "MT"}
VALID_TASK_MODELS = {"SR", "MR"}
VALID_TIME_HORIZONS = {"IA", "TA"}
VALID_DEPENDENCIES = {"ND", "ID", "XD", "CD"}

REQUIRED_COT_STEPS = [
    "step_1_robot_model",
    "step_2_task_model",
    "step_3_time_horizon",
    "step_4_dependency",
]


def validate_taxonomy_classification(output: Dict[str, Any]) -> List[str]:
    """
    Validates the taxonomy classification output. Returns a list of error strings.
    An empty list indicates the classification is strictly valid.
    """
    errors: List[str] = []

    if not isinstance(output, dict):
        return [f"INVALID_ROOT_TYPE: Expected JSON object at root, got {type(output).__name__}."]

    # Check 1: Top-level keys
    if "chain_of_thought" not in output:
        errors.append("MISSING_COT: Output is missing the 'chain_of_thought' object.")
    if "output_classification" not in output:
        errors.append(
            "MISSING_OUTPUT_CLASSIFICATION: Output is missing the 'output_classification' object."
        )

    if errors:
        return errors

    cot = output["chain_of_thought"]
    out_class = output["output_classification"]

    # Check 1b: Verify output_classification is a dictionary
    if not isinstance(out_class, dict):
        errors.append(
            f"INVALID_OUTPUT_CLASSIFICATION_TYPE: 'output_classification' must be an object, got {type(out_class).__name__}."
        )
        return errors

    # Check 2: Separation of concerns (solver prediction prohibited)
    if "matched_solver" in out_class or "matched_solver" in output:
        errors.append(
            "SEPARATION_OF_CONCERNS_VIOLATION: 'matched_solver' must NOT be predicted by the LLM. "
            "Downstream solvers are determined by the taxonomy routing layer."
        )

    # Check 3: Chain of Thought completeness
    if not isinstance(cot, dict):
        errors.append(
            f"INVALID_COT_TYPE: 'chain_of_thought' must be an object, got {type(cot).__name__}."
        )
    else:
        for step in REQUIRED_COT_STEPS:
            if step not in cot:
                errors.append(f"MISSING_COT_STEP: 'chain_of_thought' is missing step '{step}'.")
            elif not isinstance(cot[step], str) or not cot[step].strip():
                errors.append(f"EMPTY_COT_STEP: 'chain_of_thought.{step}' must contain non-empty reasoning text.")

    # Check 4: Output classification structure & keys
    if not isinstance(out_class, dict):
        errors.append(
            f"INVALID_OUTPUT_TYPE: 'output_classification' must be an object, got {type(out_class).__name__}."
        )
        return errors

    if "axes" not in out_class:
        errors.append("MISSING_AXES: 'output_classification' must contain an 'axes' object.")
        return errors

    if "subclass" not in out_class:
        errors.append("MISSING_SUBCLASS: 'output_classification' must contain a 'subclass' string.")
        return errors

    axes = out_class["axes"]
    subclass = out_class["subclass"]

    if not isinstance(axes, dict):
        errors.append(f"INVALID_AXES_TYPE: 'axes' must be an object, got {type(axes).__name__}.")
        return errors

    # Check 5: Axis keys & domain values
    rm = axes.get("robot_model")
    tm = axes.get("task_model")
    th = axes.get("time_horizon")
    dep = axes.get("dependency")

    if rm not in VALID_ROBOT_MODELS:
        errors.append(
            f"INVALID_AXIS_VALUE: 'robot_model' must be one of {sorted(VALID_ROBOT_MODELS)}, got '{rm}'."
        )
    if tm not in VALID_TASK_MODELS:
        errors.append(
            f"INVALID_AXIS_VALUE: 'task_model' must be one of {sorted(VALID_TASK_MODELS)}, got '{tm}'."
        )
    if th not in VALID_TIME_HORIZONS:
        errors.append(
            f"INVALID_AXIS_VALUE: 'time_horizon' must be one of {sorted(VALID_TIME_HORIZONS)}, got '{th}'."
        )
    if dep not in VALID_DEPENDENCIES:
        errors.append(
            f"INVALID_AXIS_VALUE: 'dependency' must be one of {sorted(VALID_DEPENDENCIES)}, got '{dep}'."
        )

    # Check 6: Mathematical consistency between axes and subclass
    if rm in VALID_ROBOT_MODELS and tm in VALID_TASK_MODELS and th in VALID_TIME_HORIZONS and dep in VALID_DEPENDENCIES:
        expected_subclass = f"{dep}[{rm}-{tm}-{th}]"
        if subclass != expected_subclass:
            errors.append(
                f"MATHEMATICAL_MISMATCH: 'subclass' '{subclass}' does not match the canonical combination "
                f"of the 4 axes '{expected_subclass}' (D[R-T-H])."
            )

    # Check 7: Supported subclass whitelist
    if subclass not in TARGET_SUBCLASSES:
        errors.append(
            f"UNSUPPORTED_SUBCLASS: '{subclass}' is not one of the 7 supported TEMPO target subclasses: "
            f"{sorted(TARGET_SUBCLASSES)}."
        )

    return errors


def _skill(task: Dict[str, Any]) -> str:
    skills = task.get("required_skills") or []
    return skills[0] if skills else ""


def assign_legs(subtasks: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Split a subtask DAG into legs and return {subtask id: leg index}.

    A leg is one pick-and-place of one object: a place, the nearest pick of the
    same object it depends on, and the navigate subtasks that lead to each. An
    object moved in two hops forms two legs. Subtasks that fit no leg (e.g. a
    bare navigate with no pick or place after it) are left out.
    """
    by_id = {t.get("id"): t for t in subtasks if isinstance(t, dict) and t.get("id")}

    def deps(tid: str) -> List[str]:
        return [d for d in by_id[tid].get("dependencies") or [] if d in by_id]

    def obj(tid: str) -> Any:
        return (by_id[tid].get("args") or {}).get("object")

    leg_of: Dict[str, int] = {}
    places = [tid for tid in by_id if _skill(by_id[tid]) == "place"]
    for leg, place in enumerate(places):
        leg_of[place] = leg
        # Walk back from the place to the pick of the same object.
        stack, seen = list(deps(place)), set()
        while stack:
            tid = stack.pop()
            if tid in seen or tid in leg_of:
                continue
            seen.add(tid)
            skill = _skill(by_id[tid])
            if skill == "navigate_to":
                leg_of[tid] = leg
                stack.extend(deps(tid))
            elif skill == "pick" and obj(tid) == obj(place):
                leg_of[tid] = leg
                stack.extend(d for d in deps(tid) if _skill(by_id[d]) == "navigate_to")
    return leg_of


def assign_jobs(subtasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Group every subtask into a job (one robot slot) and return {subtask id: job}.

    Legs (``assign_legs``) are jobs ``0..n-1``. The other subtasks form connected
    groups: a group linked to a leg by a dependency rides with that leg (the
    latest leg it waits for, else the first leg that waits for it), as the XD
    solver attaches such steps. A group linked to no leg is a job of its own
    (``"extra<k>"``), e.g. a bare navigate that still needs a robot.

    The count is never below the solver's job count, so an IA verdict never
    hands the XD solver more jobs than robots. It can be above it: legs one
    robot carries together on a tour stay separate legs here (each pickup is a
    task, so a one-robot tour is TA), while the solver makes them one job.
    """
    by_id = {t.get("id"): t for t in subtasks if isinstance(t, dict) and t.get("id")}
    order = list(by_id)
    pos = {tid: i for i, tid in enumerate(order)}
    job_of: Dict[str, Any] = dict(assign_legs(subtasks))
    preds = {tid: [d for d in by_id[tid].get("dependencies") or [] if d in by_id]
             for tid in order}
    succs: Dict[str, List[str]] = {tid: [] for tid in order}
    for tid in order:
        for d in preds[tid]:
            succs[d].append(tid)
    extra = 0
    for start in order:
        if start in job_of:
            continue
        group, stack = [], [start]
        while stack:
            tid = stack.pop()
            if tid in group or tid in job_of:
                continue
            group.append(tid)
            stack.extend(preds[tid] + succs[tid])
        before = [d for t in group for d in preds[t] if d in job_of]
        after = [n for t in group for n in succs[t] if n in job_of]
        if before:
            job = job_of[max(before, key=pos.get)]
        elif after:
            job = job_of[min(after, key=pos.get)]
        else:
            job, extra = f"extra{extra}", extra + 1
        for tid in group:
            job_of[tid] = job
    return job_of


def cross_leg_dependencies(subtasks: List[Dict[str, Any]]) -> List[tuple]:
    """Return (subtask, dependency) pairs whose two ends lie in different legs."""
    leg_of = assign_legs(subtasks)
    pairs = []
    for task in subtasks:
        tid = task.get("id") if isinstance(task, dict) else None
        if tid not in leg_of:
            continue
        for dep in task.get("dependencies") or []:
            if dep in leg_of and leg_of[dep] != leg_of[tid]:
                pairs.append((tid, dep))
    return pairs


def qualified_robot_count(fleet: Dict[str, Any]) -> int:
    """Sum the counts of fleet robot types that can manipulate (pick and place)."""
    total = 0
    for spec in (fleet or {}).values():
        if not isinstance(spec, dict):
            continue
        caps = spec.get("capabilities")
        if caps is None or "manipulation" in caps:
            total += int(spec.get("count", 0) or 0)
    return total


def _job_needs(subtasks: List[Dict[str, Any]], job_of: Dict[str, Any],
               objects: Optional[Dict[str, Any]],
               subtask_places: Optional[Dict[str, Dict[str, Any]]] = None,
               ) -> Dict[Any, Dict[str, Any]]:
    """Per job: pick/place?, travel?, heaviest object picked, floors and zones of its stops."""
    needs: Dict[Any, Dict[str, Any]] = {}
    for task in subtasks:
        tid = task.get("id") if isinstance(task, dict) else None
        if tid not in job_of:
            continue
        need = needs.setdefault(job_of[tid], {"manipulation": False, "navigation": False,
                                              "weight_kg": 0.0, "levels": set(),
                                              "zones": set()})
        place = (subtask_places or {}).get(tid) or {}
        if place.get("floor"):
            need["levels"].add(place["floor"])
        if place.get("zone"):
            need["zones"].add(place["zone"])
        skill = _skill(task)
        if skill in ("pick", "place"):
            need["manipulation"] = True
        elif skill == "navigate_to":
            need["navigation"] = True
        name = (task.get("args") or {}).get("object")
        meta = (objects or {}).get(name) if skill == "pick" else None
        if isinstance(meta, dict) and isinstance(meta.get("weight_kg"), (int, float)):
            need["weight_kg"] = max(need["weight_kg"], float(meta["weight_kg"]))
    return needs


def _required_by_rules(need: Dict[str, Any], rules: List[Dict[str, Any]]) -> List[str]:
    """Capabilities that environment rules ask of the job (from its stops only)."""
    return sorted({str(r["capability"]) for r in rules
                   if rule_applies(r["when"], need.get("levels", set()),
                                   need.get("zones", set()))})


def _can_do(spec: Dict[str, Any], need: Dict[str, Any],
            rules: Optional[List[Dict[str, Any]]] = None) -> bool:
    caps = spec.get("capabilities")
    if caps is not None:
        if need["manipulation"] and "manipulation" not in caps:
            return False
        if need["navigation"] and "navigation" not in caps:
            return False              # a stationary arm cannot do a leg that travels
        if any(c not in caps for c in _required_by_rules(need, rules or [])):
            return False              # e.g. ramp_traversal for a leg between floors
    payload = spec.get("payload_capacity_kg")
    return not (isinstance(payload, (int, float)) and need["weight_kg"] > payload)


def match_jobs_to_robots(
    subtasks: List[Dict[str, Any]],
    fleet: Dict[str, Any],
    objects: Optional[Dict[str, Any]] = None,
    subtask_places: Optional[Dict[str, Dict[str, Any]]] = None,
    requirements: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Give each job (``assign_jobs``) a different robot that can do it, as far as possible.

    A robot can take a job when it has ``manipulation`` for a pick/place,
    ``navigation`` for a job that travels, a payload of at least the heaviest
    object the job picks (``objects[name]["weight_kg"]``; skipped when unknown),
    and every capability an environment rule asks for the job's stops
    (``subtask_places`` from ``capability_facts.subtask_places``; rules from
    ``requirements``, else environment_requirements.json). Without
    ``subtask_places`` no rule applies.
    Robot types are expanded by ``count`` and matched by augmenting paths.

    :return: ``{"jobs": n, "matched": m, "robots": robots able to do some job,
        "unfit": [jobs no robot type can do]}``.
    """
    job_of = assign_jobs(subtasks)
    needs = _job_needs(subtasks, job_of, objects, subtask_places)
    rules: List[Dict[str, Any]] = []
    if subtask_places:
        rules = requirement_rules(requirements if requirements is not None
                                  else load_environment_requirements())
    robots = [spec for spec in (fleet or {}).values() if isinstance(spec, dict)
              for _ in range(int(spec.get("count", 0) or 0))]
    able = {job: [r for r, spec in enumerate(robots) if _can_do(spec, need, rules)]
            for job, need in needs.items()}
    owner: Dict[int, Any] = {}

    def augment(job: Any, seen: set) -> bool:
        for r in able[job]:
            if r in seen:
                continue
            seen.add(r)
            if r not in owner or augment(owner[r], seen):
                owner[r] = job
                return True
        return False

    matched = sum(1 for job in needs if augment(job, set()))
    return {
        "jobs": len(needs),
        "matched": matched,
        "robots": len({r for rs in able.values() for r in rs}),
        "unfit": [job for job, rs in able.items() if not rs],
    }


def robots_able_per_job(
    subtasks: List[Dict[str, Any]],
    fleet: Dict[str, Any],
    objects: Optional[Dict[str, Any]] = None,
    subtask_places: Optional[Dict[str, Dict[str, Any]]] = None,
    requirements: Optional[Dict[str, Any]] = None,
) -> Dict[Any, List[int]]:
    """Return {job: [robots (expanded by count) able to do it]}, as in match_jobs_to_robots."""
    job_of = assign_jobs(subtasks)
    needs = _job_needs(subtasks, job_of, objects, subtask_places)
    rules: List[Dict[str, Any]] = []
    if subtask_places:
        rules = requirement_rules(requirements if requirements is not None
                                  else load_environment_requirements())
    robots = [spec for spec in (fleet or {}).values() if isinstance(spec, dict)
              for _ in range(int(spec.get("count", 0) or 0))]
    return {job: [r for r, spec in enumerate(robots) if _can_do(spec, need, rules)]
            for job, need in needs.items()}


def cross_job_temporal_constraints(subtasks: List[Dict[str, Any]]) -> List[tuple]:
    """Return (subtask, other) pairs a temporal constraint ties across two jobs.

    A constraint is judged by what it refers to, not by its type name: any field value
    (or list item) that is the id of a subtask in another job ties the two jobs
    (``same_time.with`` and ``within.after`` are the cases Stage 1 produces today).
    A constraint that names no other subtask (a deadline, a priority) ties nothing here.
    Shared labels (e.g. one exclusion group) are left to the classifier: the same label
    on two subtasks does not always couple them (two tasks may both avoid one aisle).
    """
    job_of = assign_jobs(subtasks)
    pairs = []
    for task in subtasks:
        tid = task.get("id") if isinstance(task, dict) else None
        tcs = task.get("temporal_constraints") if tid in job_of else None
        for tc in tcs if isinstance(tcs, list) else []:
            if not isinstance(tc, dict):
                continue
            for key, value in tc.items():
                if key == "type":
                    continue
                for item in value if isinstance(value, list) else [value]:
                    if isinstance(item, str) and item in job_of and job_of[item] != job_of[tid]:
                        pairs.append((tid, item))
    return pairs


def validate_against_plan(
    output: Dict[str, Any],
    subtasks: List[Dict[str, Any]],
    fleet: Optional[Dict[str, Any]] = None,
    shared_resources: Optional[Dict[str, Any]] = None,
    objects: Optional[Dict[str, Any]] = None,
    subtask_places: Optional[Dict[str, Dict[str, Any]]] = None,
    requirements: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Check a schema-valid classification against the subtask DAG it classifies.

    - SR missions (given the fleet): IA exactly when every job (``assign_jobs``:
      legs, plus subtasks linked to no leg) can get its own robot able to do it
      (``match_jobs_to_robots``; object weights from ``objects``; capabilities
      the job's stops need from ``subtask_places`` + ``requirements``). A shared
      resource over capacity does not change this: the robots take turns at it,
      which is a cross-schedule dependency (XD), not TA.
    - ND is impossible when a dependency links two different legs, a temporal
      constraint ties two jobs, or the shared-resource facts show coupling
      (``exceeds_capacity`` or ``congested``): the ND solver ignores all three.
    - Under IA every leg has its own robot, so dependencies between legs couple
      different robots: IA with ID is contradictory.
    - The allocation uses every qualified robot, so under TA a dependency between
      two legs that two or more robots can do also couples different robots:
      ID is right only when a single robot can do the dependent legs.
    """
    axes = (output.get("output_classification") or {}).get("axes") or {}
    th, dep = axes.get("time_horizon"), axes.get("dependency")
    errors: List[str] = []
    if fleet is not None and axes.get("task_model") == "SR":
        fit = match_jobs_to_robots(subtasks, fleet, objects, subtask_places, requirements)
        n_jobs, matched = fit["jobs"], fit["matched"]
        if n_jobs and fit["robots"]:
            all_fit = matched == n_jobs
            expected = "IA" if all_fit else "TA"
            if th != expected:
                if all_fit:
                    why = (f"the plan has {n_jobs} single-robot jobs (legs, plus tasks "
                           f"linked to no leg) and each can get its own qualified robot: "
                           f"{n_jobs} <= {fit['robots']} -> IA (step 3 rule)")
                else:
                    why = (f"the plan has {n_jobs} single-robot jobs (legs, plus tasks "
                           f"linked to no leg) but at most {matched} of them can each get "
                           f"their own qualified robot (one that can pick and place, travel "
                           f"if the leg travels, lift its object, and has the capabilities the "
                           f"leg's route needs, e.g. ramp_traversal between floors): "
                           f"{n_jobs} > {matched} -> TA (step 3 rule)")
                errors.append(
                    f"PLAN_CONTRADICTION: time_horizon '{th}' but {why}. Keep step 3's "
                    f"count and make step 4 and the axes consistent with it."
                )
        if dep == "ID":
            job_of = assign_jobs(subtasks)
            able = robots_able_per_job(subtasks, fleet, objects, subtask_places, requirements)
            spread = [
                (t, d) for t, d in cross_leg_dependencies(subtasks)
                if job_of.get(t) in able and job_of.get(d) in able
                and len(set(able[job_of[t]]) | set(able[job_of[d]])) >= 2
            ]
            if spread:
                listed = ", ".join(f"{t} depends on {d}" for t, d in spread)
                errors.append(
                    f"PLAN_CONTRADICTION: dependency 'ID' but two or more robots can do the "
                    f"dependent legs ({listed}). The allocation spreads the legs over all "
                    f"qualified robots, so the dependency links two robots -> XD (step 3e)."
                )
    cross = cross_leg_dependencies(subtasks)
    if dep == "ND" and cross:
        listed = ", ".join(f"{t} depends on {d}" for t, d in cross)
        errors.append(
            f"PLAN_CONTRADICTION: dependency 'ND' but the subtask DAG links different legs "
            f"({listed}). A dependency between two legs is never ND: re-read step 4."
        )
    timed = cross_job_temporal_constraints(subtasks)
    if dep == "ND" and timed:
        listed = ", ".join(f"{t} with {o}" for t, o in timed)
        errors.append(
            f"PLAN_CONTRADICTION: dependency 'ND' but temporal_constraints tie different "
            f"jobs ({listed}). Timing between two robots' tasks is XD: re-read step 4."
        )
    if dep == "ND" and resource_coupling(shared_resources or {}):
        errors.append(
            "PLAN_CONTRADICTION: dependency 'ND' but the shared_resources facts show a "
            "resource with exceeds_capacity = true or a zone with congested = true. Robots "
            "competing for the environment is XD: re-read step 4."
        )
    if th == "IA" and dep == "ID":
        errors.append(
            "PLAN_CONTRADICTION: 'IA' with 'ID'. Under IA every leg has its own robot, so "
            "dependencies between legs are cross-schedule (XD); ID only arises under TA."
        )
    return errors
