"""
taxonomy_prompt_builder.py

Builds the prompt and provides context for Stage 2: Taxonomy Classification.
Injects the complete Korsah taxonomy axes definitions, criteria for all 7 target
subclasses, and all benchmark Chain-of-Thought exemplars (at least one per subclass) into the LLM context.
"""

import json
import os
from typing import Any, Dict, List, Optional

from llm_planner.config import get_knowledge_base_dir

def get_axes_file() -> str:
    return os.path.join(get_knowledge_base_dir(), "korsah_taxonomy_axes.json")

def get_exemplars_file() -> str:
    return os.path.join(get_knowledge_base_dir(), "few_shot_examples_taxonomy.json")


def load_taxonomy_axes(filepath: str = None) -> Dict[str, Any]:
    """Loads formal taxonomy axes definitions and target subclass criteria."""
    if filepath is None:
        filepath = get_axes_file()
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_taxonomy_exemplars(filepath: str = None) -> List[Dict[str, Any]]:
    """Loads all benchmark taxonomy exemplars covering the 7 target subclasses."""
    if filepath is None:
        filepath = get_exemplars_file()
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        return data.get("examples", [])


TAXONOMY_SYSTEM_PROMPT = """You are an expert Multi-Robot Task Allocation (MRTA) Taxonomy Classifier for the TEMPO framework.
Your task is to classify a candidate multi-robot mission into exactly one of the 7 target iTax subclasses based on the provided subtask DAG, robot fleet capabilities, and object specifications.

You must follow these strict rules:

1. Follow a 4-step Chain of Thought before writing the output classification:
   - step_1_robot_model: Determine if robots are Single-Task (ST) or Multi-Task (MT). By TEMPO system formulation, all robots in the fleet are ST (capable of executing at most one subtask at any instant).
   - step_2_task_model: Determine if subtasks are Single-Robot (SR) or Multi-Robot (MR). Compare the weight of each object against the individual payload capacities of the qualified robots in the fleet. If any object weight strictly exceeds the maximum individual payload capacity of any single robot, moving it strictly requires a synchronized coalition of >= 2 robots -> MR. If all objects can be handled by an individual robot -> SR.
   - step_3_time_horizon: Determine if allocation is Instantaneous Assignment (IA) or Time-Extended Assignment (TA) by counting. (a) Count the legs: a leg is one pick-and-place of one object (its navigate, pick, navigate and place subtasks). An object moved in two hops is two legs. A dependency between two legs, even one that makes a leg start only after another ends, does NOT merge them into one leg. (b) Count the robots the legs need: 1 per single-robot (SR) leg; for a multi-robot (MR) leg, the coalition size step 2 found for it. (c) Count the qualified robots, summed over all qualified robot types in the fleet. A robot is qualified for a leg when it can pick and place, can travel (a stationary arm, without navigation, qualifies only for a leg with no navigate_to) and its payload is at least the leg's object weight; a navigate-only task linked to no leg needs its own robot too (any robot that can navigate). If the robots needed by all legs together <= the qualified robots, and each leg can be given a different robot qualified for it -> IA (every leg can be given its own robot or coalition in one assignment, even if dependencies make some legs wait). If they exceed the qualified robots -> TA (some robot must do more than one leg, one after the other). (d) A shared resource does not change this count: if the shared_resources facts show a resource with exceeds_capacity = true (e.g. more legs need the single-lane ramp than its capacity), every leg still gets its own robot and those robots take turns at the resource. Waiting for another robot is a cross-schedule dependency (step 4 -> XD), not TA. (e) The allocation uses every qualified robot: when there are more legs than qualified robots, the legs are spread over all of them, and a robot does several legs only because the legs outnumber the robots. Never assume that one robot does all the work when two or more robots are qualified.
   - step_4_dependency: Determine if task execution has No Dependencies (ND), In-Schedule Dependencies (ID), Cross-Schedule Dependencies (XD), or Complex Dependencies (CD). If independent subtask chains return to origin with zero cross-robot coupling -> ND. If a robot performs multi-stop routing tours where the visit order within that robot's schedule affects travel cost -> ID. If tasks are linked by inter-robot precedence constraints or multi-robot coalition synchronization, or a temporal_constraints entry ties subtasks of two different legs, or the shared_resources facts show a resource with exceeds_capacity = true or an interference zone with congested = true (robots compete for the environment) -> XD. Consistency with step 3: under IA every leg has its own robot, so a dependency between two legs always couples two robots' schedules -> XD, never ID; ID only arises under TA, when one robot does dependent legs or a multi-stop tour itself. ID needs the cost of a robot's later leg to depend on its earlier legs (the later leg starts where an earlier one ended, or a multi-stop tour). Because the legs are spread over all qualified robots (step 3e), a dependency between two legs links two different robots whenever two or more robots are qualified for them -> XD, also under TA; a dependency between legs is ID only when a single robot is qualified for all of those legs. Round trips that each start and end at the same place do not depend on each other: one robot doing several such independent trips is ND (with TA), not ID. Judge every temporal_constraints entry by what it refers to, not by its type name (types other than same_time / within can appear): it ties two legs when it names a subtask of another leg (in any field, e.g. with, after, target, or a list of ids) or gives the same shared label (e.g. one group) to subtasks of different legs. An entry that refers only to its own subtask, to another subtask of the same leg, or to a place or a value (e.g. a deadline, an earliest start, a priority, a route restriction, a handling requirement) does not couple robots: under IA it leaves ND unchanged; under TA it can make the order inside one robot's schedule matter (e.g. a deadline on one of that robot's legs) -> ID.

2. The output subclass string must strictly be composed of the 4 axes values:
   subclass = "<dependency>[<robot_model>-<task_model>-<time_horizon>]"

3. The subclass must strictly be one of the 7 supported TEMPO target subclasses:
   - ND[ST-SR-IA]
   - ND[ST-SR-TA]
   - ID[ST-SR-TA]
   - XD[ST-SR-IA]
   - XD[ST-SR-TA]
   - XD[ST-MR-IA]
   - XD[ST-MR-TA]

4. Separation of Concerns: NEVER assign specific robots to tasks and NEVER predict or mention downstream mathematical solvers (e.g., Hungarian, OR-Tools, PuLP). Your sole job is taxonomy classification.

5. Output ONLY raw JSON. No explanation outside the JSON, no markdown formatting, no code fences."""

TAXONOMY_OUTPUT_SCHEMA = """{
  "chain_of_thought": {
    "step_1_robot_model": "<reasoning for ST or MT>",
    "step_2_task_model": "<numerical reasoning for SR or MR comparing object weights to robot payload capacities>",
    "step_3_time_horizon": "<count the legs, the robots they need and the qualified robots: IA if needed <= qualified, else TA>",
    "step_4_dependency": "<dependency reasoning analyzing disjointness, routing tours, or precedence/synchronization>"
  },
  "output_classification": {
    "axes": {
      "robot_model": "ST",
      "task_model": "SR" or "MR",
      "time_horizon": "IA" or "TA",
      "dependency": "ND" or "ID" or "XD"
    },
    "subclass": "<canonical notation: D[R-T-H]>"
  }
}"""


def build_axes_reference_block(axes_data: Dict[str, Any]) -> str:
    """Formats the formal taxonomy axes definitions and target subclass criteria."""
    lines = ["=== TAXONOMY FORMAL DEFINITIONS & CRITERIA ==="]

    lines.append("\n--- AXES DEFINITIONS ---")
    for axis_name, axis_info in axes_data.get("axes", {}).items():
        lines.append(f"\nAxis: {axis_name.upper()} ({axis_info.get('description', '')})")
        for val_name, val_info in axis_info.get("values", {}).items():
            lines.append(f"  [{val_name}]: {val_info.get('definition', '')}")
            lines.append(f"    Example: {val_info.get('example', '')}")

    lines.append("\n--- TARGET SUBCLASS CRITERIA ---")
    for sc_name, sc_info in axes_data.get("subclasses", {}).items():
        lines.append(f"\nSubclass: {sc_name}")
        lines.append(f"  Name: {sc_info.get('name', '')}")
        lines.append(f"  Complexity: {sc_info.get('complexity', '')}")
        lines.append(f"  Criteria: {sc_info.get('criteria', '')}")
        lines.append(f"  Optimization Target: {sc_info.get('optimization_target', '')}")

    return "\n".join(lines)


def build_exemplars_reference_block(exemplars: List[Dict[str, Any]]) -> str:
    """Formats all benchmark exemplars showing the 4-step Chain of Thought."""
    lines = ["=== REFERENCE BENCHMARK EXEMPLARS ==="]

    for i, ex in enumerate(exemplars, 1):
        lines.append(f"\n========== EXEMPLAR {i}: {ex.get('name', ex.get('id'))} ==========")
        lines.append(
            f"Input Mission:\n{json.dumps(ex.get('input', {}), indent=2)}"
        )
        lines.append(
            f"Chain of Thought:\n{json.dumps(ex.get('chain_of_thought', {}), indent=2)}"
        )
        lines.append(
            f"Output Classification:\n{json.dumps(ex.get('output_classification', {}), indent=2)}"
        )

    return "\n".join(lines)


def build_taxonomy_prompt(
    subtasks: List[Dict[str, Any]],
    fleet: Dict[str, Any],
    objects: Dict[str, Any],
    axes_data: Dict[str, Any] = None,
    exemplars: List[Dict[str, Any]] = None,
    shared_resources: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Assembles the complete taxonomy classification prompt including the full taxonomy
    definitions, all benchmark exemplars, the output schema, and the candidate mission.
    """
    if axes_data is None:
        axes_data = load_taxonomy_axes()
    if exemplars is None:
        exemplars = load_taxonomy_exemplars()

    axes_block = build_axes_reference_block(axes_data)
    exemplars_block = build_exemplars_reference_block(exemplars)

    candidate_input = {
        "subtasks": subtasks,
        "fleet": fleet,
        "objects": objects,
    }
    if shared_resources:
        candidate_input["shared_resources"] = shared_resources

    return f"""{axes_block}

{exemplars_block}

=== OUTPUT SCHEMA ===
Output ONLY raw JSON matching this structure:
{TAXONOMY_OUTPUT_SCHEMA}

=== CANDIDATE MISSION TO CLASSIFY ===
Analyze the following subtasks, robot fleet specifications, object weights, and shared-resource facts (if present):
{json.dumps(candidate_input, indent=2)}

Perform the 4-step Chain of Thought and output ONLY the raw JSON classification:
"""
