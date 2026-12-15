"""Unit tests for TEMPO Solver ROS 2 Node."""

import json
import unittest
from unittest.mock import MagicMock

import rclpy
from solver_node.solver_node import SolverNode
from std_msgs.msg import String


class TestSolverNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rclpy.ok():
            rclpy.init()

    @classmethod
    def tearDownClass(cls):
        if rclpy.ok():
            rclpy.shutdown()

    def setUp(self):
        self.node = SolverNode()
        self.node.pub_assigned_plan = MagicMock()

    def tearDown(self):
        self.node.destroy_node()

    def test_on_plan_received_valid(self):
        plan_input = {
            'status': 'ok',
            'itax_subclass': 'ND[ST-SR-IA]',
            'fleet': {
                'mobile_robot_1': {
                    'robot_type': 'mobile_robot',
                    'capabilities': ['navigation', 'manipulation'],
                    'skills': ['navigate_to', 'pick', 'place'],
                    'specs': {'payload_capacity_kg': 10.0, 'speed_m_s': 1.0},
                },
                'mobile_robot_2': {
                    'robot_type': 'mobile_robot',
                    'capabilities': ['navigation', 'manipulation'],
                    'skills': ['navigate_to', 'pick', 'place'],
                    'specs': {'payload_capacity_kg': 10.0, 'speed_m_s': 1.0},
                },
            },
            'plan': {
                'plan_id': 'plan_001',
                'status': 'ok',
                'subtasks': [
                    {
                        'id': 'T1',
                        'description': 'Navigate to shelf A.',
                        'required_skills': ['navigate_to'],
                        'args': {'location': 'shelf_A'},
                        'dependencies': [],
                    },
                    {
                        'id': 'T2',
                        'description': 'Pick up box at shelf A.',
                        'required_skills': ['pick'],
                        'args': {'object': 'box_A'},
                        'dependencies': ['T1'],
                    },
                    {
                        'id': 'T3',
                        'description': 'Navigate to shelf B.',
                        'required_skills': ['navigate_to'],
                        'args': {'location': 'shelf_B'},
                        'dependencies': [],
                    },
                ],
            },
        }

        msg = String()
        msg.data = json.dumps(plan_input)
        self.node.on_plan_received(msg)

        self.node.pub_assigned_plan.publish.assert_called_once()
        published_msg = self.node.pub_assigned_plan.publish.call_args[0][0]
        payload = json.loads(published_msg.data)

        # Verify envelope structure expected by dispatcher_node
        assert payload['id'] == 'plan_001'
        assert payload['itax_subclass'] == 'ND[ST-SR-IA]'
        assert payload['output']['status'] == 'ok'
        assert payload['output']['solver_method'] == 'hungarian_lsap'

        subtasks = payload['output']['subtasks']
        assert len(subtasks) == 3
        # T1 and T2 form one chain -> same robot; T3 is a separate chain -> other robot
        assert subtasks[0]['robot'] == subtasks[1]['robot']
        assert subtasks[2]['robot'] != subtasks[0]['robot']
        assert {t['robot'] for t in subtasks} == {'mobile_robot_1', 'mobile_robot_2'}
        assert len(payload['output']['assignment']) == 2
        assert payload['output']['cost_matrix']['cols'] == ['mobile_robot_1', 'mobile_robot_2']

    def _publish(self, plan_input):
        msg = String()
        msg.data = json.dumps(plan_input)
        self.node.on_plan_received(msg)
        self.node.pub_assigned_plan.publish.assert_called_once()
        return json.loads(self.node.pub_assigned_plan.publish.call_args[0][0].data)

    def test_unrouted_subclass_falls_back_to_naive(self):
        payload = self._publish({
            'status': 'ok',
            'itax_subclass': 'ID[ST-SR-TA]',
            'fleet': {'r1': {}, 'r2': {}},
            'plan': {'plan_id': 'p2', 'subtasks': [
                {'id': 'T1', 'required_skills': ['navigate_to'],
                 'args': {'location': 'a'}, 'dependencies': []},
            ]},
        })
        assert payload['output']['status'] == 'ok'
        assert payload['output']['solver_method'] == 'naive_chain_allocation'
        assert payload['output']['subtasks'][0]['robot'] == 'r1'

    def test_xd_subclass_routes_to_milp_solver(self):
        manip = {'skills': ['navigate_to', 'pick', 'place'],
                 'specs': {'payload_capacity_kg': 10.0, 'speed_m_s': 1.0}}
        payload = self._publish({
            'status': 'ok',
            'itax_subclass': 'XD[ST-SR-IA]',
            'fleet': {'r1': manip, 'r2': manip},
            'plan': {'plan_id': 'p_xd', 'subtasks': [
                {'id': 'T1', 'required_skills': ['pick'],
                 'args': {'object': 'red'}, 'dependencies': []},
                {'id': 'T2', 'required_skills': ['place'],
                 'args': {'object': 'red', 'location': 'x'}, 'dependencies': ['T1']},
                {'id': 'T3', 'required_skills': ['pick'],
                 'args': {'object': 'blue'}, 'dependencies': []},
                {'id': 'T4', 'required_skills': ['place'],
                 'args': {'object': 'blue', 'location': 'x'}, 'dependencies': ['T3', 'T2']},
            ]},
        })
        out = payload['output']
        assert out['status'] == 'ok', out.get('reason')
        assert out['solver_method'] == 'milp_highs_makespan_turns'   # default xd_ia_method
        assert out['cross_edges'] == [['T2', 'T4']]
        robots = {st['id']: st['robot'] for st in out['subtasks']}
        assert robots['T1'] == robots['T2'] != robots['T3'] == robots['T4']
        assert out['cost_matrix']['rows'] == ['job_0(red)', 'job_1(blue)']
        assert 'makespan_s' in out and 'schedule' in out

    def test_hungarian_infeasible_is_reported(self):
        payload = self._publish({
            'status': 'ok',
            'itax_subclass': 'ND[ST-SR-IA]',
            'fleet': {
                'b2_cargo_1': {'skills': ['navigate_to'],
                               'specs': {'payload_capacity_kg': 15.0, 'speed_m_s': 0.35}},
            },
            'plan': {'plan_id': 'p3', 'subtasks': [
                {'id': 'T1', 'required_skills': ['pick'],
                 'args': {'object': 'small_box_000_1'}, 'dependencies': []},
            ]},
        })
        assert payload['output']['status'] == 'infeasible'
        assert payload['output']['subtasks'] == []
        assert 'lacks skill' in payload['output']['reason']

    def test_objects_metadata_enforces_payload(self):
        light = {'skills': ['navigate_to', 'pick', 'place'],
                 'specs': {'payload_capacity_kg': 5.0, 'speed_m_s': 1.0}}
        strong = {'skills': ['navigate_to', 'pick', 'place'],
                  'specs': {'payload_capacity_kg': 10.0, 'speed_m_s': 1.0}}
        payload = self._publish({
            'status': 'ok',
            'itax_subclass': 'ND[ST-SR-IA]',
            'fleet': {'light_1': light, 'strong_1': strong},
            'objects': {'crate': {'weight_kg': 8.0, 'pose': {'x': 0.0, 'y': 0.0}}},
            'plan': {'plan_id': 'p4', 'subtasks': [
                {'id': 'T1', 'required_skills': ['pick'],
                 'args': {'object': 'crate'}, 'dependencies': []},
            ]},
        })
        assert payload['output']['status'] == 'ok'
        assert payload['output']['subtasks'][0]['robot'] == 'strong_1'

    def test_on_plan_received_non_ok_status(self):
        plan_input = {
            'status': 'clarification_needed',
            'reason': 'Unresolved location.',
        }

        msg = String()
        msg.data = json.dumps(plan_input)
        self.node.on_plan_received(msg)

        # Should not publish anything for non-ok status
        self.node.pub_assigned_plan.publish.assert_not_called()

    def test_on_plan_received_empty_string(self):
        msg = String()
        msg.data = ''
        self.node.on_plan_received(msg)
        self.node.pub_assigned_plan.publish.assert_not_called()

    def test_on_plan_received_invalid_json(self):
        msg = String()
        msg.data = '{invalid_json'
        self.node.on_plan_received(msg)
        self.node.pub_assigned_plan.publish.assert_not_called()
