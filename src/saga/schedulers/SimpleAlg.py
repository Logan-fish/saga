from typing import Dict, Optional

from saga import Network, Schedule, Scheduler, ScheduledTask, TaskGraph


class SimpleAlgScheduler(Scheduler):
    """Simple scheduler that assigns each task to the node with the earliest finish time."""

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        #Schedule tasks using a simple earliest-finish heuristic.
        comp_schedule = Schedule(task_graph, network)
        scheduled_tasks: Dict[str, ScheduledTask] = {}

        if schedule is not None:
            comp_schedule = schedule.model_copy()
            scheduled_tasks = {
                t.name: t for _, tasks in schedule.items() for t in tasks
            }

        for task in task_graph.topological_sort():
            if task.name in scheduled_tasks:
                continue

            best_node = None
            best_start = 0.0
            best_end = float("inf")

            for node in network.nodes:
                start_time = comp_schedule.get_earliest_start_time(
                    task=task, node=node, append_only=False
                )
                start_time = max(start_time, min_start_time)
                end_time = start_time + (task.cost / node.speed)

                if end_time < best_end:
                    best_end = end_time
                    best_start = start_time
                    best_node = node

            if best_node is None:
                raise RuntimeError("No available node found for scheduling task")

            new_task = ScheduledTask(
                node=best_node.name,
                name=task.name,
                start=best_start,
                end=best_end,
            )
            comp_schedule.add_task(new_task)
            scheduled_tasks[task.name] = new_task

        return comp_schedule