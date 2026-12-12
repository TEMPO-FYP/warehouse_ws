"""
test_scene_graph_grounder.py

Unit tests for Stage 0 SayPlan 3D Scene Graph semantic grounding,
SceneGraphNavigator expand/collapse mechanics, Check 6 grounded entity validation,
and real object weight extraction for Stage 2.
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch
import unittest

import networkx as nx

from llm_planner.dag_builder import build_dag, validate_plan
from llm_planner.scene_graph_grounder import (
    GroundedSceneResult,
    SceneGraphGrounder,
    SceneGraphNavigator,
    extract_objects_dict,
    load_scene_graph,
)


def _aisle_scene_graph():
    """Minimal synthetic scene graph with an aisle level (the real world has none)."""
    shelf = {
        "id": "shelf_A1", "model_type": "shelf", "role": "location", "category": "storage_rack",
        "description": "", "pose": {"x": 1.0, "y": 1.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "sdf_static": True, "zone_id": "store", "aisle_id": "aisle_A",
        "children_summary": {"box": 1},
        "children": [{
            "id": "box_A1_1", "model_type": "box", "role": "object", "category": "inventory",
            "description": "", "pose": {"x": 1.0, "y": 1.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "sdf_static": False, "weight_kg": 1.0, "zone_id": "store",
            "parent_location": "shelf_A1", "aisle_id": "aisle_A",
        }],
    }
    return {"warehouse": {
        "name": "Synthetic", "summary": {}, "inter_zone_distances_m": {"store": {"store": 0.0}},
        "zones": {"store": {
            "name": "Store", "description": "", "bounds": None, "centroid": [0.0, 0.0],
            "summary": {"total_fixtures": 1, "total_objects": 1, "aisle_count": 1},
            "aisles": {"aisle_A": {
                "name": "Aisle A", "description": "", "tags": [], "bounds": None,
                "centroid": [1.0, 1.0],
                "summary": {"total_fixtures": 1, "total_objects": 1,
                            "fixture_counts": {"shelf": 1}, "object_counts": {"box": 1}},
                "fixtures": {"shelf_A1": shelf},
            }},
            "fixtures": {}, "free_objects": [],
        }},
        "edges": [],
    }}


class TestSceneGraphNavigator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene_graph = load_scene_graph()

    def setUp(self):
        self.nav = SceneGraphNavigator(self.scene_graph)

    def test_initial_state_collapsed(self):
        """Initial state should have zero expanded nodes and compact view."""
        self.assertEqual(len(self.nav.expanded_zones), 0)
        self.assertEqual(len(self.nav.expanded_aisles), 0)
        self.assertEqual(len(self.nav.expanded_fixtures), 0)
        self.assertEqual(len(self.nav.memory), 0)

        view = self.nav.render_scene_view()
        for zone in ("mezzanine", "conveyor_station", "south_floor", "north_floor"):
            self.assertIn(f"[COLLAPSED] Zone '{zone}'", view)
        # Collapsed zones show summaries and fixture IDs, never object IDs
        self.assertNotIn("test_block_4", view)

    def test_collapsed_zones_list_fixture_ids(self):
        """Each collapsed zone names its fixtures, so the agent need not guess a zone."""
        lines = {
            line.split("'")[1]: line
            for line in self.nav.render_scene_view().splitlines()
            if "[COLLAPSED] Zone" in line
        }
        self.assertIn("Fixture IDs: test_pedestal_2, test_pedestal_7, test_pedestal_8",
                      lines["north_floor"])
        self.assertIn("Fixture IDs: test_pedestal_9, test_pedestal_10", lines["mezzanine"])
        self.assertNotIn("test_pedestal_2", lines["mezzanine"])
        self.assertIn("conveyor_belt", lines["conveyor_station"])

    def test_large_zone_lists_fixture_count_only(self):
        """Zones above MAX_LISTED_FIXTURE_IDS keep the view compact."""
        from llm_planner import scene_graph_grounder as sgg
        old = sgg.MAX_LISTED_FIXTURE_IDS
        sgg.MAX_LISTED_FIXTURE_IDS = 2
        try:
            view = self.nav.render_scene_view()
        finally:
            sgg.MAX_LISTED_FIXTURE_IDS = old
        self.assertIn("Fixture IDs: 5 fixtures (expand the zone to list them)", view)
        self.assertIn("Fixture IDs: test_pedestal_9, test_pedestal_10", view)

    def test_expand_zone_exposes_fixtures(self):
        """Expanding south_floor lists its 5 pedestals (still collapsed)."""
        self.nav.expand(["south_floor"])
        self.assertIn("south_floor", self.nav.expanded_zones)
        self.assertIn("south_floor", self.nav.memory)

        view = self.nav.render_scene_view()
        self.assertIn("[EXPANDED] Zone 'south_floor'", view)
        for n in (1, 3, 4, 5, 6):
            self.assertIn(f"[COLLAPSED] Fixture 'test_pedestal_{n}'", view)
        self.assertIn("[COLLAPSED] Zone 'north_floor'", view)

    def test_expand_fixture_auto_expands_parents(self):
        """Expanding a fixture directly auto-expands its parent zone."""
        self.nav.expand(["test_pedestal_4"])
        self.assertIn("test_pedestal_4", self.nav.expanded_fixtures)
        self.assertIn("south_floor", self.nav.expanded_zones)

        view = self.nav.render_scene_view()
        self.assertIn("[EXPANDED] Fixture 'test_pedestal_4'", view)
        self.assertIn("test_block_4", view)

    def test_collapse_cascades_to_children(self):
        """Collapsing a zone folds its active fixtures."""
        self.nav.expand(["test_pedestal_4"])
        self.assertIn("test_pedestal_4", self.nav.expanded_fixtures)

        collapsed = self.nav.collapse(["south_floor"])
        self.assertIn("south_floor", collapsed)
        self.assertNotIn("south_floor", self.nav.expanded_zones)
        self.assertNotIn("test_pedestal_4", self.nav.expanded_fixtures)

        # Memory retains that they were inspected earlier
        self.assertIn("test_pedestal_4", self.nav.memory)

    def test_memory_trace_rendering(self):
        """Memory trace records turn number, action, nodes, and reasoning."""
        self.nav.record_action(1, "expand", ["south_floor"], "Looking for pedestals")
        self.nav.record_action(2, "expand", ["test_pedestal_4"], "Looking for the box on pedestal 4")
        trace = self.nav.render_memory_trace()
        self.assertIn("Turn 1: action='expand'", trace)
        self.assertIn("Turn 2: action='expand'", trace)
        self.assertIn("Looking for the box on pedestal 4", trace)

    def test_get_grounded_entities_and_environment_prompt(self):
        """Valid entities include exposed physical fixtures and objects (not semantic zones)."""
        self.nav.expand(["test_pedestal_4", "conveyor_station"])
        valid_objs, valid_locs, objs_meta = self.nav.get_grounded_entities()

        self.assertIn("test_block_4", valid_objs)
        self.assertIn("test_block_4", valid_locs)
        self.assertIn("test_pedestal_4", valid_locs)
        self.assertIn("conveyor_belt", valid_locs)
        self.assertIn("robot_base", valid_locs)
        # Fixtures in collapsed zones must NOT be exposed
        self.assertNotIn("test_pedestal_2", valid_locs)
        self.assertNotIn("test_pedestal_9", valid_locs)
        # Semantic zones must NOT be valid navigate_to / place targets
        for zone in ("south_floor", "conveyor_station", "north_floor", "mezzanine"):
            self.assertNotIn(zone, valid_locs)

        # Object metadata includes exact simulated weight and parent location
        meta = objs_meta["test_block_4"]
        self.assertEqual(meta["weight_kg"], 0.08)
        self.assertEqual(meta["parent_location"], "test_pedestal_4")

        env_text = self.nav.format_grounded_environment()
        self.assertIn("GROUNDED 3D SCENE GRAPH ENVIRONMENT", env_text)
        self.assertIn("test_block_4", env_text)
        self.assertIn("conveyor_belt", env_text)
        self.assertIn("Inter-Zone Distance Matrix", env_text)


class TestSceneGraphMatchesWorld(unittest.TestCase):
    """The knowledge-base scene graph must contain exactly the entities in warehouse.sdf."""

    def test_entities_match_world(self):
        sg = load_scene_graph()["warehouse"]
        ids = set()
        for zone in sg["zones"].values():
            fixtures = dict(zone.get("fixtures", {}))
            for aisle in (zone.get("aisles") or {}).values():
                fixtures.update(aisle.get("fixtures", {}))
            for fid, f in fixtures.items():
                ids.add(fid)
                ids.update(c["id"] for c in f.get("children", []))
            ids.update(o["id"] for o in zone.get("free_objects", []))

        expected = {"conveyor_belt", "robot_base", "tray"}
        expected |= {f"test_pedestal_{n}" for n in range(1, 11)}
        expected |= {f"test_block_{n}" for n in range(1, 11)}
        self.assertEqual(ids, expected)

    def test_boxes_rest_on_their_pedestals(self):
        nav = SceneGraphNavigator(load_scene_graph())
        nav.expand([f"test_pedestal_{n}" for n in range(1, 11)])
        _, _, meta = nav.get_grounded_entities()
        for n in range(1, 11):
            self.assertEqual(meta[f"test_block_{n}"]["parent_location"], f"test_pedestal_{n}")


class TestSceneGraphGrounder(unittest.TestCase):
    @patch("llm_planner.scene_graph_grounder.call_llm_chat")
    def test_ground_mission_multi_turn_to_done(self, mock_call_llm):
        """Simulates interactive SayPlan search loop to locate a box and destination."""
        mock_call_llm.side_effect = [
            json.dumps({"action": "expand", "nodes": ["south_floor", "conveyor_station"],
                        "reasoning": "Need pedestals and the conveyor"}),
            json.dumps({"action": "expand", "nodes": ["test_pedestal_4"],
                        "reasoning": "Inspecting pedestal 4 for its box"}),
            json.dumps({"action": "expand", "nodes": ["conveyor_belt"],
                        "reasoning": "Destination conveyor"}),
            json.dumps({"action": "done", "nodes": [],
                        "reasoning": "Located test_block_4 and conveyor_belt"}),
        ]

        grounder = SceneGraphGrounder(client=MagicMock(), max_turns=6)
        result = grounder.ground_mission(
            "Move the box on pedestal 4 to the conveyor belt."
        )

        self.assertEqual(result.turns_used, 4)
        self.assertIn("test_block_4", result.valid_entities["objects"])
        self.assertIn("test_pedestal_4", result.valid_entities["locations"])
        self.assertIn("conveyor_belt", result.valid_entities["locations"])
        self.assertEqual(len(result.action_history), 4)

    def test_extract_objects_dict(self):
        """Tests extracting object weights from grounded scene for subtasks."""
        grounded_meta = {
            "test_block_4": {"weight_kg": 0.08},
            "tray": {"weight_kg": 1.0},
        }
        mock_result = GroundedSceneResult(
            environment_prompt="",
            valid_entities={"objects": set(), "locations": set()},
            objects_metadata=grounded_meta,
            expanded_nodes=[],
            turns_used=1,
        )

        subtasks = [
            {"id": "T1", "args": {"object": "test_block_4"}},
            {"id": "T2", "args": {"object": "tray"}},
        ]

        objs = extract_objects_dict(mock_result, subtasks)
        self.assertEqual(objs["test_block_4"]["weight_kg"], 0.08)
        self.assertEqual(objs["tray"]["weight_kg"], 1.0)

        # Missing object should raise KeyError cleanly (no fallback)
        missing_subtask = [{"id": "T3", "args": {"object": "non_existent_box"}}]
        with self.assertRaises(KeyError):
            extract_objects_dict(mock_result, missing_subtask)

    @patch("llm_planner.scene_graph_grounder.call_llm_chat")
    def test_ground_mission_retry_on_malformed_shape(self, mock_call_llm):
        """Tests that malformed JSON shape (e.g. nodes: null) triggers corrective feedback and recovers."""
        mock_call_llm.side_effect = [
            json.dumps({"action": "expand", "nodes": None, "reasoning": "Need south floor"}),
            json.dumps({"action": "expand", "nodes": ["south_floor", "conveyor_belt"],
                        "reasoning": "Need south floor and the conveyor"}),
            json.dumps({"action": "done", "nodes": [], "reasoning": "Located entities"}),
        ]

        grounder = SceneGraphGrounder(client=MagicMock(), max_turns=6)
        result = grounder.ground_mission("Move a box.")
        self.assertIn("south_floor", result.expanded_nodes)
        self.assertEqual(result.turns_used, 3)

    @patch("llm_planner.scene_graph_grounder.call_llm_chat")
    def test_ground_mission_retry_on_unrecognized_action(self, mock_call_llm):
        """Tests that unrecognized action triggers corrective retry feedback and recovers."""
        mock_call_llm.side_effect = [
            json.dumps({"action": "fly_to", "nodes": ["south_floor"], "reasoning": "invalid action"}),
            json.dumps({"action": "done", "nodes": [], "reasoning": "done now"}),
        ]

        grounder = SceneGraphGrounder(client=MagicMock(), max_turns=6)
        result = grounder.ground_mission("Move a box.")
        self.assertEqual(result.turns_used, 2)

    @patch("llm_planner.scene_graph_grounder.call_llm_chat")
    def test_ground_mission_retry_on_premature_done_in_aisle(self, mock_call_llm):
        """Premature 'done' after expanding only an aisle is rejected (synthetic aisle graph)."""
        mock_call_llm.side_effect = [
            json.dumps({"action": "expand", "nodes": ["store", "aisle_A"], "reasoning": "Check aisle A"}),
            json.dumps({"action": "done", "nodes": [], "reasoning": "Found aisle A containing boxes"}),
            json.dumps({"action": "expand", "nodes": ["shelf_A1"], "reasoning": "Reveal box IDs"}),
            json.dumps({"action": "done", "nodes": [], "reasoning": "Located box_A1_1"}),
        ]

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(_aisle_scene_graph(), f)
            path = f.name
        try:
            grounder = SceneGraphGrounder(client=MagicMock(), max_turns=6, scene_graph_path=path)
            result = grounder.ground_mission("Pick up a box from aisle A.")
        finally:
            os.unlink(path)

        self.assertEqual(result.turns_used, 4)
        self.assertIn("shelf_A1", result.expanded_nodes)
        self.assertIn("box_A1_1", result.valid_entities["objects"])


class TestDAGValidatorCheck6(unittest.TestCase):
    def setUp(self):
        self.skill_bank = [
            {"name": "navigate_to", "inputs": ["location"]},
            {"name": "pick", "inputs": ["object"]},
            {"name": "place", "inputs": ["object", "location"]},
        ]
        self.grounded_entities = {
            "objects": {"small_box_001_1", "cordless_drill"},
            "locations": {
                "picking_zone",
                "packing_zone",
                "Picking_Shelves.001",
                "Packing_Station",
                "small_box_001_1",
            },
        }

    def test_valid_grounded_plan_passes(self):
        """Plan referencing grounded entity IDs passes Check 6 with zero errors."""
        plan = {
            "status": "ok",
            "subtasks": [
                {
                    "id": "T1",
                    "required_skills": ["navigate_to"],
                    "args": {"location": "Picking_Shelves.001"},
                    "dependencies": [],
                },
                {
                    "id": "T2",
                    "required_skills": ["pick"],
                    "args": {"object": "small_box_001_1"},
                    "dependencies": ["T1"],
                },
                {
                    "id": "T3",
                    "required_skills": ["navigate_to"],
                    "args": {"location": "Packing_Station"},
                    "dependencies": ["T2"],
                },
                {
                    "id": "T4",
                    "required_skills": ["place"],
                    "args": {"object": "small_box_001_1", "location": "Packing_Station"},
                    "dependencies": ["T3"],
                },
            ],
        }
        dag = build_dag(plan)
        errors = validate_plan(
            plan, dag, self.skill_bank, grounded_entities=self.grounded_entities
        )
        self.assertEqual(errors, [])

    def test_hallucinated_object_fails_check_6(self):
        """Plan referencing non-existent object fails Check 6 with UNGROUNDED_OBJECT."""
        plan = {
            "status": "ok",
            "subtasks": [
                {
                    "id": "T1",
                    "required_skills": ["pick"],
                    "args": {"object": "hallucinated_box_999"},
                    "dependencies": [],
                }
            ],
        }
        dag = build_dag(plan)
        errors = validate_plan(
            plan, dag, self.skill_bank, grounded_entities=self.grounded_entities
        )
        self.assertTrue(any("UNGROUNDED_OBJECT" in err for err in errors))
        self.assertTrue(any("hallucinated_box_999" in err for err in errors))

    def test_hallucinated_location_fails_check_6(self):
        """Plan referencing non-existent location fails Check 6 with UNGROUNDED_LOCATION."""
        plan = {
            "status": "ok",
            "subtasks": [
                {
                    "id": "T1",
                    "required_skills": ["navigate_to"],
                    "args": {"location": "non_existent_shelf_Z"},
                    "dependencies": [],
                }
            ],
        }
        dag = build_dag(plan)
        errors = validate_plan(
            plan, dag, self.skill_bank, grounded_entities=self.grounded_entities
        )
        self.assertTrue(any("UNGROUNDED_LOCATION" in err for err in errors))
        self.assertTrue(any("non_existent_shelf_Z" in err for err in errors))


if __name__ == "__main__":
    unittest.main()
