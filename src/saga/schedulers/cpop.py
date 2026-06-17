from functools import lru_cache
import heapq
from queue import PriorityQueue
from typing import Any, Dict, Optional
import numpy as np

from saga import Scheduler, ScheduledTask, Schedule, Network, TaskGraph
from saga.utils.duplication import should_duplicate


@lru_cache(maxsize=None)
def upward_rank(network: Network, task_graph: TaskGraph) -> Dict[str, float]:
    """Computes the upward ranks of the tasks in the task graph.

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        Dict[Hashable, float]: The upward ranks of the tasks.
    """
    ranks: Dict[str, float] = {} #Creates an empty dict to store each task's computed upward rank.

    topological_order = task_graph.topological_sort() #Gets the tasks in topological order.
    for task in topological_order[::-1]: #Iterates over tasks in reverse topological order.
        avg_comp_time = np.mean([task.cost / node.speed for node in network.nodes]) #Calculates the avg of task.cost / node.speed for each node.
        max_comm_time = (
            0
            if task_graph.out_degree(task.name) <= 0 #If the task has no outgoing edges, max_comm_time is 0. Otherwise, it finds the max across all outgoing dependencies.
            else max(
                [
                    ranks[task_graph_dependency.target] #Looks up the already computed rank of the child task.
                    + np.mean(
                        [
                            task_graph_dependency.size / network_edge.speed #This is the data transfer time over each link.
                            for network_edge in network.edges
                        ]
                    ) #Computes the avg communication delay for sending this dependency's data over all network edges.
                    for task_graph_dependency in task_graph.out_edges(task.name) #Iterates over each child dependency leaving this task.
                ]
            )
        ) 
        ranks[task.name] = float(avg_comp_time + max_comm_time) #Sets the upward rank for this task to the avg compute time on nodes plus the worst avg downstream cost to a child.

    return ranks #Returns the dict mapping task names to upward rank values.


def downward_rank(network: Network, task_graph: TaskGraph) -> Dict[str, float]:
    """Computes the downward ranks of the tasks in the task graph.

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        Dict[Hashable, float]: The downward ranks of the tasks.
    """
    ranks: Dict[str, float] = {} #Creates an empty dict to store each task's downward rank.
    for task in task_graph.topological_sort(): #Iterates over tasks in foward topological order.
        rank = (
            0
            if task_graph.in_degree(task.name) <= 0 #If the task has no incoming edges, its downward rank is 0. Otherwise, compute the max across all incoming dependencies.
            else max(
                [
                    ranks[task_graph_dependency.source] #Looks up the already computed rank of the parent task.
                    + np.mean(
                        [
                            task_graph_dependency.size / network_edge.speed #Is the data transfer time over each link.
                            for network_edge in network.edges
                        ]
                    ) #Adds the avg communication delay from parent to this task.
                    + (
                        task.cost
                        / np.mean([neighbor.speed for neighbor in network.nodes])
                    ) #Adds the avg execution time of the current task on any node.
                    for task_graph_dependency in task_graph.in_edges(task.name) #Iterates over each parent dependency leading into this task.
                ]
            )
        )
        ranks[task.name] = float(rank) #Stores the downward rank cost to reach and execute this task from the graph start.
    return ranks #Returns the dict mapping task names to downward rank values.


@lru_cache(maxsize=None)
def cpop_ranks(network: Network, task_graph: TaskGraph) -> Dict[str, float]:
    """Computes the ranks of the tasks in the task graph using for the CPoP algorithm.

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        Dict[Hashable, float]: The ranks of the tasks.
    """
    upward_ranks = upward_rank(network, task_graph) #Calls the upward rank function and stores its dict.
    downward_ranks = downward_rank(network, task_graph) #Calls the downward rank function and stores its dict.
    ranks = {
        task.name: (upward_ranks[task.name] + downward_ranks[task.name])
        for task in task_graph.tasks
    } #Builds a new dict where key = task name and value = upward rank + downward rank.
    return ranks #Returns the final dict of combined ranks.


class CpopScheduler(Scheduler):
    """Implements the CPoP algorithm for task scheduling.

    Source: https://dx.doi.org/10.1109/71.993206
    """

    duplication_factor: int = 1

    def schedule(
        self,
        network: Network,
        task_graph: TaskGraph,
        schedule: Optional[Schedule] = None,
        min_start_time: float = 0.0,
    ) -> Schedule:
        """Computes the schedule for the task graph using the CPoP algorithm.

        Args:
            network (Network): The network to schedule on.
            task_graph (TaskGraph): The task graph to schedule.
            schedule (Optional[Schedule], optional): An initial schedule to build upon. Defaults to None.
            min_start_time (float, optional): The minimum start time for tasks. Defaults to 0.0.

        Returns:
            Schedule: The resulting schedule.

        Raises:
            ValueError: If instance is invalid.
        """
        # initialise comp_schedule and task_map but if schedule is not None, use it
        comp_schedule = Schedule(task_graph, network)
        task_map: Dict[str, list[ScheduledTask]] = {}
        if schedule is not None:
            comp_schedule = schedule.model_copy()
            task_map = {}
            for node_name, tasks in schedule.items():
                for scheduled_task in tasks:
                    task_map.setdefault(scheduled_task.name, []).append(scheduled_task)

        ranks = cpop_ranks(network, task_graph)
        entry_tasks = [
            task.name
            for task in task_graph.tasks
            if task_graph.in_degree(task.name) == 0
        ]
        cp_rank = ranks[max(entry_tasks, key=lambda task_name: ranks[task_name])]

        # node that minimizes sum of execution times of tasks on critical path
        # this should just be the node with the highest weight
        cp_node = min(
            network.nodes,
            key=lambda node: sum(
                task.cost / node.speed
                for task in task_graph.tasks
                if np.isclose(ranks[task.name], cp_rank)
            ),
        )

        # Include tasks not scheduled yet, skip tasks that are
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

        while pq: #Loop until the priority queue is empty.
            task_rank, task = heapq.heappop(pq) #Remove the task with the highest priority from the heap.

            is_critical = np.isclose(-task_rank, cp_rank) #Checks whether this task is on the critical path.
            nodes = frozenset([cp_node]) if is_critical else network.nodes #If the task is critical, only consider scheduling it on the critical path node.

            best_nodes: PriorityQueue[Any] = PriorityQueue() #Creates a priority queue to rank possible node placements by finish time.
            for node in nodes: #Try each viable node for the current task.
                start_time = comp_schedule.get_earliest_start_time(
                    task=task, node=node, append_only=False
                ) #Compute the earliest possible start on that node considering dependencies and current schedule.
                end_time = start_time + (task.cost / node.speed) #Compute the finish time on this node.
                best_nodes.put((end_time, node)) #Add candidate node to the queue, ordered by finish time.

            duplicate_factor = 1 #Default is one copy of the task.
            if not is_critical and should_duplicate(task.name, task_graph, network): #Only consider duplication for non-critical tasks. (should_duplicate() decides if duplication makes sense for this task)
                duplicate_factor = max(
                    self.duplication_factor, len(task_graph.out_edges(task.name))
                ) #Set how many copies to make.

            for _ in range(duplicate_factor): #Repeat once for each duplicate copy allowed.
                if best_nodes.empty(): #Stop if no candidate nodes remain.
                    break
                min_finish_time, best_node = best_nodes.get() #Select the candidate node with the earliest finish time.
                new_exec_time = task.cost / best_node.speed #Compute execution time on the selected node.
                new_task = ScheduledTask(
                    node=best_node.name,
                    name=task.name,
                    start=min_finish_time - new_exec_time,
                    end=min_finish_time,
                ) #Create a scheduled task instance.
                comp_schedule.add_task(new_task) #Add that scheduled task to the current composite schedule.
                if task.name not in task_map: #Ensure the task has a list in task_map.
                    task_map[task.name] = []
                task_map[task.name].append(new_task) #Record this scheduled copy in task_map.

            ready_tasks = [
                task_graph.get_task(dep.target)
                for dep in task_graph.out_edges(task.name)
                if all(
                    child_dep.source in task_map
                    for child_dep in task_graph.in_edges(dep.target)
                )
            ] #Build a list of successors that are now ready.
            for ready_task in ready_tasks:
                heapq.heappush(pq, (-ranks[ready_task.name], ready_task)) #Push each ready child into the heap with priority ranks[task.name].
        return comp_schedule #Returns the compleed schedule after all tasks are scheduled.
