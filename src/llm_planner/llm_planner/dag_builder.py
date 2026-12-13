"""
dag_builder.py

Builds a NetworkX DAG from a validated plan and runs validation checks
on the plan structure.

Two responsibilities:
  1. build_dag(): converts a plan's subtask dependency lists into a
     NetworkX DiGraph where nodes are subtask ids and edges represent
     execution ordering constraints.
  2. validate_plan(): runs six checks on the plan and DAG to catch
     errors before the plan is dispatched to the solver.

Validation checks:
  1. No duplicate subtask ids.
  2. No cycles in the DAG.
  3. No dangling dependency references.
  4. All required_skills exist in the retrieved skill bank.
  5. Args keys match the skill's inputs exactly.
  6. Args values for objects and locations exist in the grounded 3D Scene Graph.
"""

import networkx as nx


# DAG builder

def build_dag(plan: dict) -> nx.DiGraph:
    """
    Builds a NetworkX DiGraph from the plan's subtask dependency lists.

    Node  = subtask id
    Edge A -> B = A must complete before B starts
    """
    G = nx.DiGraph()

    for task in plan["subtasks"]:
        G.add_node(task["id"], **task)

    for task in plan["subtasks"]:
        for dep_id in task["dependencies"]:
            G.add_edge(dep_id, task["id"])

    return G


# Validator

def validate_plan(
    plan: dict,
    G: nx.DiGraph,
    skill_bank: list[dict],
    grounded_entities: dict[str, set[str]],
) -> list[str]:
    """
    Validates the plan against six checks. Returns a list of error
    strings. An empty list means the plan is valid.

    skill_bank: the list of skill entries from skill_retriever, used
                for checks 4 and 5.
    grounded_entities: dictionary with 'objects' and 'locations' sets of valid
                       IDs from the grounded 3D Scene Graph, used for check 6.

    Check 1: No duplicate subtask ids.
             Every subtask in the plan must have a unique id.

    Check 2: No cycles in the DAG.

    Check 3: No dangling dependency references.
             Every id in a subtask's dependencies must refer to another
             subtask that actually exists in this plan.

    Check 4: All required_skills exist in the retrieved skill bank.
             The LLM must only use skills it was shown in the prompt.

    Check 5: Args keys match the skill's inputs exactly.
             The keys in a subtask's args must match the input names
             listed for that skill in the skill bank.

    Check 6: Entity grounding validation.
             Any 'object' in args must exist in grounded_entities['objects'].
             Any 'location' in args must exist in grounded_entities['locations'].

    Check 7: Optional temporal_constraints are well formed.
             See validate_temporal_constraints().
    """
    errors = []

    # Build lookups from the skill bank.
    valid_skills   = {s["name"] for s in skill_bank}
    skill_inputs   = {s["name"]: set(s["inputs"]) for s in skill_bank}
    task_ids       = {t["id"] for t in plan["subtasks"]}

    valid_objects   = grounded_entities.get("objects", set())
    valid_locations = grounded_entities.get("locations", set())

    # Check 1, duplicate task ids.
    seen_ids = set()
    duplicate_ids = set()
    for task in plan["subtasks"]:
        tid = task["id"]
        if tid in seen_ids:
            duplicate_ids.add(tid)
        seen_ids.add(tid)

    if duplicate_ids:
        errors.append(
            f"DUPLICATE_TASK_ID: duplicate subtask ids found: {sorted(duplicate_ids)}. "
            f"Every subtask must have a unique id."
        )

    # Check 2, cycle detection.
    if not nx.is_directed_acyclic_graph(G):
        try:
            cycle = nx.find_cycle(G)
            errors.append(
                f"CYCLE_DETECTED: dependency graph has a cycle: {cycle}. "
                f"No task may depend on its own successor."
            )
        except nx.NetworkXNoCycle:
            errors.append(
                "CYCLE_DETECTED: cycle found but could not be identified."
            )

    # Check 3, dangling dependency references.
    for task in plan["subtasks"]:
        for dep in task["dependencies"]:
            if dep not in task_ids:
                errors.append(
                    f"INVALID_DEPENDENCY: task '{task['id']}' depends on "
                    f"'{dep}' which does not exist in this plan. "
                    f"Valid ids: {sorted(task_ids)}"
                )

    # Check 4, skill count & validity (must specify exactly one valid skill per atomic subtask).
    for task in plan["subtasks"]:
        skills = task.get("required_skills")
        if not isinstance(skills, list) or len(skills) != 1:
            errors.append(
                f"INVALID_SKILLS_COUNT: task '{task.get('id')}' must specify exactly one skill "
                f"in 'required_skills' array, got {skills}."
            )
            continue
        skill = skills[0]
        if skill not in valid_skills:
            errors.append(
                f"INVALID_SKILL: task '{task['id']}' uses skill "
                f"'{skill}' which was not in the retrieved skill bank. "
                f"Valid skills: {sorted(valid_skills)}"
            )

    # Check 5, args keys match skill inputs.
    for task in plan["subtasks"]:
        skill = task["required_skills"][0] if task["required_skills"] else None
        if skill not in skill_inputs:
            continue

        expected_inputs = skill_inputs[skill]
        actual_args     = set(task.get("args", {}).keys())

        missing = expected_inputs - actual_args
        extra   = actual_args - expected_inputs

        if missing:
            errors.append(
                f"MISSING_ARGS: task '{task['id']}' uses skill '{skill}' "
                f"but is missing required args: {sorted(missing)}. "
                f"Expected inputs: {sorted(expected_inputs)}"
            )
        if extra:
            errors.append(
                f"EXTRA_ARGS: task '{task['id']}' uses skill '{skill}' "
                f"but has unexpected args: {sorted(extra)}. "
                f"Expected inputs: {sorted(expected_inputs)}"
            )

    # Check 6, grounded entities validation.
    for task in plan["subtasks"]:
        args = task.get("args", {})
        if "object" in args:
            obj_name = args["object"]
            if obj_name not in valid_objects:
                errors.append(
                    f"UNGROUNDED_OBJECT: task '{task['id']}' references object '{obj_name}' "
                    f"which does not exist in the grounded environment. "
                    f"Valid grounded objects: {sorted(valid_objects)}"
                )

        if "location" in args:
            loc_name = args["location"]
            if loc_name not in valid_locations:
                errors.append(
                    f"UNGROUNDED_LOCATION: task '{task['id']}' references location '{loc_name}' "
                    f"which does not exist in the grounded environment. "
                    f"Valid grounded locations: {sorted(valid_locations)}"
                )

    # Check 7, optional temporal constraints.
    errors.extend(validate_temporal_constraints(plan, G))

    return errors


TEMPORAL_TYPES = ("same_time", "within")


def validate_temporal_constraints(plan: dict, G: nx.DiGraph) -> list[str]:
    """
    Validates the optional per-subtask "temporal_constraints" list.

    Allowed entries (on subtask q):
      {"type": "same_time", "with": "<p>"}
          q and p start together. p and q must not be linked by a dependency
          path (one cannot both wait for and start with the other).
      {"type": "within", "after": "<p>", "max_gap_s": <number >= 0>}
          q starts at most max_gap_s seconds after p finishes. p must also be
          listed in q's dependencies (within = "after p, but not too late").
    """
    errors = []
    task_ids = {t["id"] for t in plan["subtasks"]}
    acyclic = nx.is_directed_acyclic_graph(G)

    for task in plan["subtasks"]:
        tcs = task.get("temporal_constraints")
        if tcs is None:
            continue
        tid = task["id"]
        if not isinstance(tcs, list):
            errors.append(
                f"INVALID_TEMPORAL_CONSTRAINT: task '{tid}' temporal_constraints must be a list."
            )
            continue
        for tc in tcs:
            kind = tc.get("type") if isinstance(tc, dict) else None
            if kind not in TEMPORAL_TYPES:
                errors.append(
                    f"INVALID_TEMPORAL_CONSTRAINT: task '{tid}' has constraint {tc!r}; "
                    f"type must be one of {list(TEMPORAL_TYPES)}."
                )
                continue
            other = tc.get("with") if kind == "same_time" else tc.get("after")
            key = "with" if kind == "same_time" else "after"
            if not isinstance(other, str) or other not in task_ids or other == tid:
                errors.append(
                    f"INVALID_TEMPORAL_CONSTRAINT: task '{tid}' {kind} constraint has "
                    f"'{key}': {other!r}, which is not another subtask in this plan."
                )
                continue
            if kind == "same_time":
                if acyclic and (nx.has_path(G, tid, other) or nx.has_path(G, other, tid)):
                    errors.append(
                        f"INVALID_TEMPORAL_CONSTRAINT: task '{tid}' must start at the same "
                        f"time as '{other}', but one depends on the other."
                    )
            else:
                gap = tc.get("max_gap_s")
                if isinstance(gap, bool) or not isinstance(gap, (int, float)) or gap < 0:
                    errors.append(
                        f"INVALID_TEMPORAL_CONSTRAINT: task '{tid}' within constraint needs "
                        f"'max_gap_s' >= 0, got {gap!r}."
                    )
                if other not in (task.get("dependencies") or []):
                    errors.append(
                        f"INVALID_TEMPORAL_CONSTRAINT: task '{tid}' must start within "
                        f"{gap} s after '{other}', so '{other}' must also be in its dependencies."
                    )
    return errors
