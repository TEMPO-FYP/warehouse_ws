"""ROS 2 Node for the TEMPO Task Allocation Solver."""

import json
import threading
from typing import Any, Callable, Dict, List, Optional

import rclpy
from rclpy.node import Node
from solver_node.allocation_report import fleet_capability_lines, forbidden_pair_lines
from solver_node.capabilities import load_environment_requirements, rules_of
from solver_node.lsap_solver import (
    CostModelConfig,
    format_cost_matrix,
    solve_nd_st_sr_ia,
    SolverOutcome,
)
from solver_node.naive_solver import allocate_subtasks
from solver_node.world_model import (
    DEFAULT_ROBOT_START_POSES,
    load_gazebo_model_names,
    load_nav_layers,
    resolve_controller_config_path,
    resolve_scene_graph_path,
    WorldModel,
)
from solver_node.xd_auction import solve_xd_st_sr_ia_auction
from solver_node.xd_builders import load_shared_resources
from solver_node.xd_st_sr_ia import solve_xd_st_sr_ia
from solver_node.xd_turns import solve_xd_st_sr_ia_turns
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

NAIVE_METHOD = 'naive_chain_allocation'

SolverFn = Callable[[List[Dict[str, Any]], Any, WorldModel, CostModelConfig], SolverOutcome]

# Deterministic iTax subclass -> solver routing (the LLM never picks the solver).
SOLVER_REGISTRY: Dict[str, SolverFn] = {
    'ND[ST-SR-IA]': solve_nd_st_sr_ia,
    'XD[ST-SR-IA]': solve_xd_st_sr_ia,
}

# Alternative XD[ST-SR-IA] solvers, chosen by the 'xd_ia_method' parameter.
# milp_turns (default): shared resources are used one robot at a time (robots take turns);
# milp: the count model (at most `capacity` jobs use a resource in the whole mission).
DEFAULT_XD_IA_METHOD = 'milp_turns'
XD_IA_METHODS: Dict[str, SolverFn] = {
    'milp_turns': solve_xd_st_sr_ia_turns,
    'milp': solve_xd_st_sr_ia,
    'auction': solve_xd_st_sr_ia_auction,
}


def build_registry(xd_ia_method: str = DEFAULT_XD_IA_METHOD) -> Dict[str, SolverFn]:
    """Return the subclass -> solver table with the selected XD[ST-SR-IA] method."""
    if xd_ia_method not in XD_IA_METHODS:
        raise ValueError(
            f"xd_ia_method must be one of {sorted(XD_IA_METHODS)}, got '{xd_ia_method}'")
    registry = dict(SOLVER_REGISTRY)
    registry['XD[ST-SR-IA]'] = XD_IA_METHODS[xd_ia_method]
    return registry


def _naive_solver(subtasks, fleet, _world, _cfg) -> SolverOutcome:
    robots = list(fleet.keys()) if isinstance(fleet, dict) else list(fleet or [])
    return SolverOutcome(
        status='ok',
        solver_method=NAIVE_METHOD,
        subtasks=allocate_subtasks(subtasks, robots),
        robots=robots,
    )


class SolverNode(Node):
    """
    ROS 2 Node for TEMPO Task Allocation Solver.

    Bridges decomposed subtask DAG plans to execution dispatching by assigning
    capable robot resources to each subtask, routed by iTax subclass.
    """

    def __init__(self, default_fleet: Optional[List[str]] = None):
        """Initialize SolverNode subscriptions and publishers."""
        super().__init__('solver_node')

        self.default_fleet = default_fleet or []

        self.declare_parameter('world_name', 'default')
        self.declare_parameter('scene_graph_path', '')
        self.declare_parameter('controller_config_path', '')
        self.declare_parameter('robot_start_poses_json', json.dumps(DEFAULT_ROBOT_START_POSES))
        self.declare_parameter('pick_time_s', 30.0)
        self.declare_parameter('place_time_s', 25.0)
        self.declare_parameter('navigate_overhead_s', 5.0)
        self.declare_parameter('stationary_reach_m', 1.07)
        self.declare_parameter('shared_resources_path', '')
        self.declare_parameter('milp_time_limit_s', 10.0)
        self.declare_parameter('xd_ia_method', DEFAULT_XD_IA_METHOD)
        self.declare_parameter('environment_requirements_path', '')

        p = self.get_parameter
        self.cost_cfg = CostModelConfig(
            pick_time_s=float(p('pick_time_s').value),
            place_time_s=float(p('place_time_s').value),
            navigate_overhead_s=float(p('navigate_overhead_s').value),
            stationary_reach_m=float(p('stationary_reach_m').value),
            shared_resources=load_shared_resources(str(p('shared_resources_path').value)),
            milp_time_limit_s=float(p('milp_time_limit_s').value),
            environment_requirements=load_environment_requirements(
                str(p('environment_requirements_path').value)),
        )

        self.xd_ia_method = str(p('xd_ia_method').value)
        try:
            self.registry = build_registry(self.xd_ia_method)
        except ValueError as exc:
            self.get_logger().warn(f'{exc}; using {DEFAULT_XD_IA_METHOD}.')
            self.xd_ia_method = DEFAULT_XD_IA_METHOD
            self.registry = build_registry(DEFAULT_XD_IA_METHOD)

        scene_graph_path = resolve_scene_graph_path(str(p('scene_graph_path').value))
        self.base_world = WorldModel.from_scene_graph_file(scene_graph_path, load_nav_layers())
        self._world_lock = threading.Lock()
        self._start_poses = self._parse_start_poses(str(p('robot_start_poses_json').value))
        for robot_id, xy in self._start_poses.items():
            self.base_world.set_robot_position(robot_id, xy)

        controller_cfg = resolve_controller_config_path(str(p('controller_config_path').value))
        self._gz_model_to_robot: Dict[str, str] = {
            gz: rid for rid, gz in load_gazebo_model_names(controller_cfg).items()
        }

        # Input topic: receives validated plan DAG, fleet, and iTax subclass
        self.sub_plan = self.create_subscription(
            String,
            '/mission/plan',
            self.on_plan_received,
            10,
        )

        # Live robot poses for travel costs (Gazebo pose bridge).
        world_name = str(p('world_name').value)
        self.sub_poses = self.create_subscription(
            TFMessage,
            f'/world/{world_name}/pose/info',
            self.on_poses_received,
            10,
        )

        # Output topic: publishes assigned plan for Dispatcher node
        self.pub_assigned_plan = self.create_publisher(
            String,
            '/mission/assigned_plan',
            10,
        )

        self.get_logger().info(
            'TEMPO Solver Node initialized successfully.\n'
            "  -> Subscribing to: '/mission/plan', "
            f"'/world/{world_name}/pose/info'\n"
            "  -> Publishing to:  '/mission/assigned_plan'\n"
            f"  -> Scene graph:   {scene_graph_path or 'NOT FOUND (travel costs disabled)'} "
            f'({len(self.base_world.positions)} entities)\n'
            f"  -> Shared resources: {len(self.cost_cfg.shared_resources.get('resources', []))} "
            f"resource(s), {len(self.cost_cfg.shared_resources.get('conflicts', []))} "
            f"conflict(s), {len(self.cost_cfg.shared_resources.get('interference_zones', []))} "
            f'interference zone(s)\n'
            f'  -> Capability rules: '
            f'{len(rules_of(self.cost_cfg.environment_requirements))}\n'
            f"  -> Routed solvers: {', '.join(sorted(self.registry))} "
            f'(others -> {NAIVE_METHOD}); XD[ST-SR-IA] method: {self.xd_ia_method}'
        )

    # ---------------------------------------------------------------- helpers
    def _parse_start_poses(self, raw: str) -> Dict[str, tuple]:
        try:
            data = json.loads(raw) if raw else {}
            return {str(k): (float(v[0]), float(v[1])) for k, v in data.items()}
        except Exception as exc:
            self.get_logger().warn(f'Invalid robot_start_poses_json ({exc}); using defaults.')
            return dict(DEFAULT_ROBOT_START_POSES)

    def on_poses_received(self, msg: TFMessage) -> None:
        """Track the latest planar pose of every known robot."""
        if not self._gz_model_to_robot:
            return
        with self._world_lock:
            for tf in msg.transforms:
                name = tf.child_frame_id
                robot_id = self._gz_model_to_robot.get(name)
                if robot_id is None and name.endswith('::base_link'):
                    robot_id = self._gz_model_to_robot.get(name[: -len('::base_link')])
                if robot_id is not None:
                    tr = tf.transform.translation
                    self.base_world.set_robot_position(robot_id, (tr.x, tr.y), tr.z)

    def _capability_report(self, fleet: Any) -> str:
        """Log lines: the capabilities of each robot in this plan's fleet."""
        try:
            lines = fleet_capability_lines(fleet, self.cost_cfg.environment_requirements)
        except Exception as exc:  # logging must never break allocation
            return f'\n  - Robot capabilities: not available ({exc})'
        return ('\n  - Robot capabilities:' + ''.join(f'\n      {line}' for line in lines)
                if lines else '')

    def _forbidden_report(self, outcome, subtasks, fleet, world) -> str:
        """Log lines: why each 'inf' cell of the cost matrix is forbidden."""
        try:
            lines = forbidden_pair_lines(outcome, subtasks, fleet, world, self.cost_cfg)
        except Exception as exc:  # logging must never break allocation
            return f'\n  - Forbidden pairs: not available ({exc})'
        return ('\n  - Forbidden pairs:' + ''.join(f'\n      {line}' for line in lines)
                if lines else '')

    def _mission_world(self, payload: Dict[str, Any]) -> WorldModel:
        with self._world_lock:
            world = self.base_world.copy()
        world.add_objects_metadata(payload.get('objects', {}) or {})
        return world

    # --------------------------------------------------------------- callback
    def on_plan_received(self, msg: String) -> None:
        """Process an unassigned plan published to '/mission/plan'."""
        raw = msg.data.strip()
        if not raw:
            return

        try:
            payload: Dict[str, Any] = json.loads(raw)
        except json.JSONDecodeError as exc:
            self.get_logger().error(f'Failed to parse incoming plan JSON: {exc}')
            return

        status = payload.get('status')
        if status != 'ok':
            self.get_logger().info(
                f"Ignoring plan with status '{status}' (only 'ok' plans are allocated)."
            )
            return

        plan_dict = payload.get('plan')
        if not isinstance(plan_dict, dict):
            plan_dict = payload

        subtasks = plan_dict.get('subtasks', [])
        if not subtasks:
            self.get_logger().warn('Incoming plan has no subtasks; ignoring.')
            return

        plan_id = (
            plan_dict.get('plan_id')
            or payload.get('plan_id')
            or payload.get('id')
            or 'unknown_plan'
        )
        itax_subclass = payload.get('itax_subclass') or 'ND[ST-SR-IA]'
        fleet = payload.get('fleet') or self.default_fleet

        solver_fn = self.registry.get(itax_subclass)
        if solver_fn is None:
            self.get_logger().warn(
                f"No dedicated solver for '{itax_subclass}' yet; "
                f'falling back to {NAIVE_METHOD}.'
            )
            solver_fn = _naive_solver

        world: Optional[WorldModel] = None
        try:
            world = self._mission_world(payload)
            outcome = solver_fn(subtasks, fleet, world, self.cost_cfg)
        except Exception as exc:  # never let one bad plan kill the node
            self.get_logger().error(f"Solver for '{itax_subclass}' raised: {exc}")
            outcome = SolverOutcome(status='error', solver_method='none', reason=str(exc))

        output: Dict[str, Any] = {
            'status': outcome.status,
            'solver_method': outcome.solver_method,
            'subtasks': outcome.subtasks,
        }
        if outcome.reason:
            output['reason'] = outcome.reason
        if outcome.assignment:
            output['assignment'] = outcome.assignment
            output['total_cost'] = outcome.total_cost
        if outcome.cost_matrix:
            output['cost_matrix'] = {
                'rows': outcome.cost_matrix_rows
                or [f'chain_{i}' for i in range(len(outcome.cost_matrix))],
                'cols': outcome.robots,
                'values': outcome.cost_matrix,
                'unit': 'estimated_seconds',
            }
        for key, value in outcome.extras.items():
            output.setdefault(key, value)

        # Format assigned plan envelope for dispatcher_node
        assigned_plan_payload = {
            'id': plan_id,
            'plan_id': plan_id,
            'itax_subclass': itax_subclass,
            'output': output,
        }

        out_msg = String()
        out_msg.data = json.dumps(assigned_plan_payload, indent=2)
        self.pub_assigned_plan.publish(out_msg)

        if outcome.status != 'ok':
            self.get_logger().error(
                f"Allocation of plan '{plan_id}' ({itax_subclass}) via "
                f'{outcome.solver_method} returned {outcome.status}: {outcome.reason}'
            )
            return

        log = (
            f"Allocated and published assigned plan '{plan_id}' to '/mission/assigned_plan':\n"
            f'  - Subtasks:    {len(outcome.subtasks)}\n'
            f'  - Subclass:    {itax_subclass}\n'
            f'  - Solver:      {outcome.solver_method}\n'
            f"  - Fleet used:  {', '.join(sorted({t['robot'] for t in outcome.subtasks}))}"
        )
        if outcome.assignment:
            if 'makespan_s' in outcome.extras:
                log += f"\n  - Makespan:    {outcome.extras['makespan_s']:.1f} s (estimated)"
                log += f"\n  - Cross edges: {outcome.extras.get('cross_edges', [])}"
            else:
                log += f'\n  - Total cost:  {outcome.total_cost:.1f} s (estimated)'
            labels = outcome.cost_matrix_rows or None
            log += self._capability_report(fleet)
            log += '\n  - Cost matrix (s):\n' + format_cost_matrix(outcome, labels)
            for a in outcome.assignment:
                label = labels[a['task_index']] if labels else f"chain_{a['task_index']}"
                log += (
                    f"\n    {label} {a['subtask_ids']} -> {a['robot']} "
                    f"({a['estimated_cost_s']:.1f} s"
                    + (f", done by {a['estimated_finish_s']:.1f} s)"
                       if 'estimated_finish_s' in a else ')')
                )
            log += self._forbidden_report(outcome, subtasks, fleet, world)
        self.get_logger().info(log)


def main(args=None):
    """Run SolverNode entrypoint."""
    rclpy.init(args=args)
    node = SolverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down Solver Node...')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
