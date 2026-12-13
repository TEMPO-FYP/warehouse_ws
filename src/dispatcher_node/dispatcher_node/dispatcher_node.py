#!/usr/bin/env python3
"""
dispatcher_node.py

ROS 2 Dispatcher Node for TEMPO.

Subscribes to /mission/assigned_plan (std_msgs/String, JSON), reconstructs
the dependency DAG from the subtask list, and publishes subtasks to
/mission/subtask (std_msgs/String, JSON) event by event:

A subtask is released as soon as all of its dependencies have reported
"complete" on /mission/feedback and its robot is free (see release_logic).
Subtasks linked by a "same_time" temporal constraint are released together;
"within" constraints are monitored and a warning is logged when one is
missed. A single failure aborts the entire plan.

Topics
------
Subscribed:
  /mission/assigned_plan  (std_msgs/String)  Full assigned plan JSON.
  /mission/feedback       (std_msgs/String)  Per-subtask feedback JSON.

Published:
  /mission/subtask        (std_msgs/String)  One subtask at a time.
"""

import json
from typing import Any, Dict, List, Optional, Set

from dispatcher_node.release_logic import (
    build_dag,
    late_within,
    ready_subtasks,
    same_time_groups,
    stalled,
)
import networkx as nx
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String


# Feedback parsing

def _parse_feedback(
    raw: str,
    task_map: Dict[str, Any],
) -> tuple[Optional[str], Optional[str], Optional[str], str]:
    """
    Parses a raw feedback message into (plan_id, task_id, status, stage).

    Accepts two formats:
      - JSON object with keys plan_id, task_id, status, stage.
      - Plain task-id string (manual testing convenience).

    stage defaults to "complete" so that plain-string feedback from manual
    ros2 topic pub commands is treated as a terminal signal.

    Returns (plan_id, task_id, status, stage). Any field that cannot be
    resolved is returned as None except stage, which always has a value.
    """
    plan_id: Optional[str] = None
    task_id: Optional[str] = None
    status: Optional[str] = None
    stage: str = "complete"

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw.strip()

    if isinstance(parsed, dict):
        raw_plan_id = parsed.get("plan_id")
        raw_task_id = (
            parsed.get("task_id")
            or parsed.get("subtask_id")
            or parsed.get("id")
        )
        raw_status = parsed.get("status")
        raw_stage = parsed.get("stage")

        if raw_plan_id is not None:
            plan_id = str(raw_plan_id)
        if raw_task_id is not None:
            task_id = str(raw_task_id)
        if raw_status is not None:
            status = str(raw_status).strip().lower()
        if raw_stage is not None:
            stage = str(raw_stage).strip().lower()

    elif isinstance(parsed, str) and parsed in task_map:
        task_id = parsed

    return plan_id, task_id, status, stage


# Dispatcher node

class DispatcherNode(Node):
    """
    Releases an assigned mission plan subtask by subtask as dependencies complete.

    Lifecycle
    ---------
    1. /mission/assigned_plan arrives  -> _plan_callback
    2. DAG reconstructed               -> _start_plan
    3. Ready subtasks published        -> _release_ready
    4. Feedback arrives per subtask    -> _feedback_callback -> _handle_feedback
    5. Completion releases successors; plan complete / aborted -> _clear_plan
    """

    def __init__(self) -> None:
        super().__init__("dispatcher_node")

        # Subscriptions
        self.create_subscription(
            String,
            "/mission/assigned_plan",
            self._plan_callback,
            10,
        )
        self.create_subscription(
            String,
            "/mission/feedback",
            self._feedback_callback,
            10,
        )

        # Publisher
        self._subtask_pub = self.create_publisher(
            String,
            "/mission/subtask",
            10,
        )

        # Internal state
        self._plan_id: Optional[str] = None
        self._task_map: Dict[str, Dict[str, Any]] = {}
        self._dag: nx.DiGraph = nx.DiGraph()
        self._groups: Dict[str, frozenset] = {}
        self._released: Set[str] = set()
        self._in_flight: Dict[str, str] = {}      # task id -> robot
        self._completed_tasks: Set[str] = set()
        self._finish_time: Dict[str, float] = {}

        self.get_logger().info(
            "DispatcherNode ready. "
            "Subscribing to /mission/assigned_plan and /mission/feedback. "
            "Publishing to /mission/subtask."
        )

    # Plan ingestion

    def _plan_callback(self, msg: String) -> None:
        """Receives and parses an assigned plan from /mission/assigned_plan."""
        raw = msg.data.strip()
        if not raw:
            return

        try:
            envelope = json.loads(raw)
        except json.JSONDecodeError as exc:
            self.get_logger().error(
                f"[plan_callback] Failed to parse assigned plan JSON: {exc}"
            )
            return

        plan_id = envelope.get("id", "unknown")
        output = envelope.get("output", {})
        status = output.get("status")
        subtasks = output.get("subtasks", [])

        if status != "ok":
            self.get_logger().warn(
                f"[plan_callback] Plan {plan_id} has status '{status}'; "
                "only 'ok' plans are dispatched."
            )
            return

        if not subtasks:
            self.get_logger().warn(
                f"[plan_callback] Plan {plan_id} has no subtasks; nothing to dispatch."
            )
            return

        self.get_logger().info(
            f"[plan_callback] Received plan {plan_id} "
            f"with {len(subtasks)} subtask(s)."
        )
        self._start_plan(plan_id, subtasks)

    def _start_plan(
        self,
        plan_id: str,
        subtasks: List[Dict[str, Any]],
    ) -> None:
        """Initialise dispatcher state for a new plan and release the first subtasks."""
        self._plan_id = plan_id
        self._task_map = {t["id"]: t for t in subtasks}
        self._dag = build_dag(subtasks)
        self._groups = same_time_groups(subtasks)
        self._released = set()
        self._in_flight = {}
        self._completed_tasks = set()
        self._finish_time = {}

        self.get_logger().info(
            f"[start_plan] Plan {plan_id}: {len(subtasks)} subtask(s), "
            f"{len(set(self._groups.values()))} same_time group(s); event-driven release."
        )
        self._release_ready()

    # Release

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _release_ready(self) -> None:
        """Publish every subtask whose dependencies are complete and whose robot is free."""
        busy = {r for r in self._in_flight.values() if r}
        ready = ready_subtasks(
            self._dag, self._completed_tasks, self._released, busy, self._groups
        )
        if stalled(self._dag, self._completed_tasks, self._released, busy, ready):
            self.get_logger().error(
                f"[release] Plan {self._plan_id} cannot progress: remaining subtasks "
                f"{sorted(set(self._task_map) - self._completed_tasks)} can never be "
                "released (conflicting same_time / robot constraints). Aborting."
            )
            self._clear_plan()
            return
        now = self._now()
        for task_id in ready:
            task = self._task_map[task_id]
            for warning in late_within(task, self._finish_time, now):
                self.get_logger().warn(f"[release] within constraint missed: {warning}")
            self._released.add(task_id)
            robot = str(task.get('robot', '') or '')
            self._in_flight[task_id] = robot
            payload = json.dumps({
                "plan_id": self._plan_id,
                "task_id": task["id"],
                "robot": task.get("robot", ""),
                "required_skills": task.get("required_skills", []),
                "args": task.get("args", {}),
                # No later subtask of this plan is assigned to this robot: the
                # controller may move it out of the way once this one is done.
                'last_for_robot': bool(robot) and not any(
                    str(t.get('robot', '') or '') == robot and tid not in self._released
                    for tid, t in self._task_map.items()
                ),
            })
            out = String()
            out.data = payload
            self._subtask_pub.publish(out)
            self.get_logger().info(
                f"[release]   -> subtask {task_id} "
                f"(robot={task.get('robot')}, "
                f"skills={task.get('required_skills')})"
            )

    # Feedback handling

    def _feedback_callback(self, msg: String) -> None:
        """
        Receives feedback from /mission/feedback and delegates to _handle_feedback.

        Exceptions are caught here so a malformed feedback message never
        crashes the node or wedges the dispatcher indefinitely.
        """
        try:
            self._handle_feedback(msg.data.strip())
        except Exception as exc:
            self.get_logger().error(
                f"[feedback_callback] Unhandled exception: {exc}"
            )

    def _handle_feedback(self, raw: str) -> None:
        """
        Processes one feedback message.

        Rules
        -----
        - Feedback for a different plan_id is ignored.
        - Intermediate stages (stage != "complete") are logged only.
        - A "failed" status aborts the entire plan immediately.
        - "complete" for a released subtask frees its robot and releases every
          subtask that became ready; duplicate or unreleased feedback is ignored.
        """
        if not raw:
            return

        if not self._task_map:
            self.get_logger().warn(
                "[handle_feedback] Feedback received but no plan is active."
            )
            return

        fb_plan_id, task_id, status, stage = _parse_feedback(
            raw, self._task_map
        )

        # Reject feedback for a different plan
        if fb_plan_id is not None and fb_plan_id != self._plan_id:
            self.get_logger().warn(
                f"[handle_feedback] Ignoring feedback for plan {fb_plan_id}; "
                f"active plan is {self._plan_id}."
            )
            return

        # Resolve task_id from pending set if the message omitted it
        if task_id is None:
            if len(self._in_flight) == 1:
                task_id = next(iter(self._in_flight))
                self.get_logger().warn(
                    f"[handle_feedback] Feedback had no task_id; "
                    f"inferred {task_id} from pending set."
                )
            else:
                self.get_logger().warn(
                    "[handle_feedback] Could not resolve task_id from feedback. "
                    f"In flight: {sorted(self._in_flight)}"
                )
                return

        # Failure aborts the plan
        if status in {"failed", "failure", "error", "rejected"}:
            self.get_logger().error(
                f"[handle_feedback] Task {task_id} reported '{status}'. "
                f"Aborting plan {self._plan_id}."
            )
            self._clear_plan()
            return

        # Intermediate stage
        if stage != "complete":
            self.get_logger().info(
                f"[handle_feedback] Task {task_id}: stage={stage}, status={status} "
                "(intermediate — waiting for 'complete')."
            )
            return

        # Duplicate feedback guard
        if task_id in self._completed_tasks:
            self.get_logger().info(
                f"[handle_feedback] Duplicate feedback for {task_id}; ignoring."
            )
            return

        if task_id not in self._in_flight:
            self.get_logger().warn(
                f"[handle_feedback] Feedback for {task_id}, which was not released. "
                f"In flight: {sorted(self._in_flight)}"
            )
            return

        self._in_flight.pop(task_id)
        self._completed_tasks.add(task_id)
        self._finish_time[task_id] = self._now()

        self.get_logger().info(
            f"[handle_feedback] Task {task_id} complete "
            f"({len(self._completed_tasks)}/{len(self._task_map)}). "
            f"In flight: {sorted(self._in_flight)}"
        )

        if len(self._completed_tasks) == len(self._task_map):
            self.get_logger().info(
                f"[handle_feedback] Plan {self._plan_id} complete. "
                "All subtasks dispatched and acknowledged."
            )
            self._clear_plan()
            return
        self._release_ready()

    # State reset

    def _clear_plan(self) -> None:
        """Resets all dispatcher state after a plan completes or is aborted."""
        self._plan_id = None
        self._task_map = {}
        self._dag = nx.DiGraph()
        self._groups = {}
        self._released = set()
        self._in_flight = {}
        self._completed_tasks = set()
        self._finish_time = {}
        self.get_logger().info("[clear_plan] Dispatcher state reset.")


# main

def main(args=None) -> None:
    rclpy.init(args=args)
    node = DispatcherNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()