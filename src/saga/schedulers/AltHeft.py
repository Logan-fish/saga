from queue import PriorityQueue
import pathlib
from typing import Any, List, Optional, Tuple
import numpy as np


from saga import Schedule, Scheduler, ScheduledTask, TaskGraph, Network
from saga.schedulers.cpop import upward_rank
from saga.utils.duplication import should_duplicate


thisdir = pathlib.Path(__file__).resolve().parent


def heft_rank_sort(network: Network, task_graph: TaskGraph) -> List[str]:
    """Sort tasks based on the graphs topilogical order

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        List[str]: The sorted list of tasks.
    """
    topological_sort = { 
        node.name: i for i, node in enumerate(reversed(task_graph.topological_sort()))
    } #Builds a dict mapping task name to a integer tie-breaking index.
    return [task.name for task in task_graph.topological_sort()] #Returns the sorted list of tasks in topological order.


class AltHeftScheduler(Scheduler):
    """Schedules tasks using the HEFT algorithm.

    Source: https://dx.doi.org/10.1109/71.993206
    """

    duplication_factor: int = 1

    def _schedule_for_order(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule_order: List[str],
        min_start_time: float = 0.0,
    ) -> Schedule:
        schedule = Schedule(task_graph, network)

        for task_name in schedule_order:
            task = task_graph.get_task(task_name)
            if schedule.is_scheduled(task_name):
                continue

            duplicate_factor = 1
            if should_duplicate(task_name, task_graph, network):
                duplicate_factor = min(
                    self.duplication_factor, len(task_graph.out_edges(task_name))
                )

            best_nodes: PriorityQueue[Any] = PriorityQueue()
            for node in network.nodes:
                start_time = schedule.get_earliest_start_time(
                    task=task, node=node, append_only=False
                )
                start_time = max(start_time, min_start_time)
                runtime = task.cost / network.get_node(node).speed
                finish_time = start_time + runtime
                best_nodes.put((finish_time, node))

            for _ in range(duplicate_factor):
                if best_nodes.empty():
                    break
                min_finish_time, best_node = best_nodes.get()
                new_task = ScheduledTask(
                    node=best_node.name,
                    name=task_name,
                    start=min_finish_time - (task.cost / best_node.speed),
                    end=min_finish_time,
                )
                schedule.add_task(new_task)

        return schedule

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        """Schedule the tasks on the network.

        Args:
            network (nx.Graph): The network graph.
            task_graph (nx.DiGraph): The task graph.
            schedule (Optional[Schedule], optional): The schedule. Defaults to None.
            min_start_time (float, optional): The minimum start time. Defaults to 0.0.

        Returns:
            Schedule: The schedule.
        Raises:
            ValueError: If the instance is invalid.
        """
        schedule_order = heft_rank_sort(network, task_graph)
        return self._schedule_for_order(network, task_graph, schedule_order, min_start_time)

    def schedule_all_topological_orders(
        self,
        network: Network,
        task_graph: TaskGraph,
        min_start_time: float = 0.0,
    ) -> List[tuple[List[str], Schedule]]:
        """Schedule the task graph for every valid topological order.

        Args:
            network (Network): The network graph.
            task_graph (TaskGraph): The task graph.
            min_start_time (float, optional): The minimum start time. Defaults to 0.0.

        Returns:
            List[tuple[List[str], Schedule]]: A list of (order, schedule) pairs.
        """
        results: List[tuple[List[str], Schedule]] = []

        top_orders = list(task_graph.all_topological_sorts())
        print(f"Num tasks: {task_graph}")
        print(f"Num top sorts: {len(top_orders)}")
        
        for task in top_orders[0]:
            print(task.name, [edge.target for edge in task_graph.out_edges(task.name)])
        for topo_order in top_orders:
            order_names = [task.name for task in topo_order]
            schedule = self._schedule_for_order(
                network, task_graph, order_names, min_start_time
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
        """Schedule the task graph for every valid topological order.

        Args:
            network (Network): The network graph.
            task_graph (TaskGraph): The task graph.
            min_start_time (float, optional): The minimum start time. Defaults to 0.0.

        Returns:
            List[tuple[List[str], Schedule]]: A list of (order, schedule) pairs.
        """
        results: List[tuple[List[str], Schedule]] = []
        
        for i in range(num_samples):
            topo_order = task_graph.sample_topological_sort()
            order_names = [task.name for task in topo_order]
            schedule = self._schedule_for_order(
                network, task_graph, order_names, min_start_time
            )
            results.append((order_names, schedule))

        return results
