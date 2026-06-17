from functools import lru_cache
import heapq
from queue import PriorityQueue
from typing import Any, Dict, List, Optional
import numpy as np

from saga import Scheduler, ScheduledTask, Schedule, Network, TaskGraph
from saga.utils.duplication import should_duplicate


def cpop_ranks(network: Network, task_graph: TaskGraph) -> Dict[str, float]:
    """Computes the ranks of the tasks in the task graph using for the CPoP algorithm.

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        Dict[Hashable, float]: The ranks of the tasks.
    """

    topological_sort = { 
        node.name: i for i, node in enumerate(reversed(task_graph.topological_sort()))
    } #Builds a dict mapping task name to a integer tie-breaking index.
    return topological_sort


class AltCpopScheduler(Scheduler):
    """Implements the CPoP algorithm for task scheduling.

    Source: https://dx.doi.org/10.1109/71.993206
    """

    duplication_factor: int = 1

    def _schedule_for_order(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule_order: List[str],
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        comp_schedule = Schedule(task_graph, network)
        task_map: Dict[str, list[ScheduledTask]] = {}
        if schedule is not None:
            comp_schedule = schedule.model_copy()
            task_map = {}
            for node_name, tasks in schedule.items():
                for scheduled_task in tasks:
                    task_map.setdefault(scheduled_task.name, []).append(scheduled_task)

        ranks = {name: i for i, name in enumerate(reversed(schedule_order))}
        entry_tasks = [
            task.name
            for task in task_graph.tasks
            if task_graph.in_degree(task.name) == 0
        ]
        cp_rank = ranks[max(entry_tasks, key=lambda task_name: ranks[task_name])]

        cp_node = min(
            network.nodes,
            key=lambda node: sum(
                task.cost / node.speed
                for task in task_graph.tasks
                if np.isclose(ranks[task.name], cp_rank)
            ),
        )

        pq = [
            (-ranks[task.name], task)
            for task in task_graph.tasks
            if task.name not in task_map
            and all(
                task_graph_dep.source in task_map
                for task_graph_dep in task_graph.in_edges(task.name)
            )
        ]
        heapq.heapify(pq)

        while pq:
            task_rank, task = heapq.heappop(pq)

            is_critical = np.isclose(-task_rank, cp_rank)
            nodes = frozenset([cp_node]) if is_critical else network.nodes

            best_nodes: PriorityQueue[Any] = PriorityQueue()
            for node in nodes:
                start_time = comp_schedule.get_earliest_start_time(
                    task=task, node=node, append_only=False
                )
                start_time = max(start_time, min_start_time)
                end_time = start_time + (task.cost / node.speed)
                best_nodes.put((end_time, node))

            duplicate_factor = 1
            if not is_critical and should_duplicate(task.name, task_graph, network):
                duplicate_factor = max(
                    self.duplication_factor, len(task_graph.out_edges(task.name))
                )

            for _ in range(duplicate_factor):
                if best_nodes.empty():
                    break
                min_finish_time, best_node = best_nodes.get()
                new_exec_time = task.cost / best_node.speed
                new_task = ScheduledTask(
                    node=best_node.name,
                    name=task.name,
                    start=min_finish_time - new_exec_time,
                    end=min_finish_time,
                )
                comp_schedule.add_task(new_task)
                if task.name not in task_map:
                    task_map[task.name] = []
                task_map[task.name].append(new_task)

            ready_tasks = [
                task_graph.get_task(dep.target)
                for dep in task_graph.out_edges(task.name)
                if all(
                    child_dep.source in task_map
                    for child_dep in task_graph.in_edges(dep.target)
                )
            ]
            for ready_task in ready_tasks:
                heapq.heappush(pq, (-ranks[ready_task.name], ready_task))

        return comp_schedule

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        default_order = [task.name for task in task_graph.topological_sort()]
        return self._schedule_for_order(
            network,
            task_graph,
            default_order,
            schedule=schedule,
            min_start_time=min_start_time,
        )

    def schedule_all_topological_orders(
        self,
        network: Network,
        task_graph: TaskGraph,
        min_start_time: float = 0.0,
    ) -> List[tuple[List[str], Schedule]]:
        results: List[tuple[List[str], Schedule]] = []
        for topo_order in task_graph.all_topological_sorts():
            order_names = [task.name for task in topo_order]
            schedule = self._schedule_for_order(
                network,
                task_graph,
                order_names,
                min_start_time=min_start_time,
            )
            results.append((order_names, schedule))
        return results

    def schedule_sampled_topological_orders(
        self,
        network: Network,
        task_graph: TaskGraph,
        min_start_time: float = 0.0,
        num_samples: int = 100
    ) -> List[tuple[List[str], Schedule]]:
        results: List[tuple[List[str], Schedule]] = []
        for i in range(num_samples):
            topo_order = task_graph.sample_topological_sort()
            order_names = [task.name for task in topo_order]
            schedule = self._schedule_for_order(
                network,
                task_graph,
                order_names,
                min_start_time=min_start_time,
            )
            results.append((order_names, schedule))
        return results
