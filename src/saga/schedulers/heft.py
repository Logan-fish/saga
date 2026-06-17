from queue import PriorityQueue
import pathlib
from typing import Any, List, Optional
import numpy as np


from saga import Schedule, Scheduler, ScheduledTask, TaskGraph, Network
from saga.schedulers.cpop import upward_rank
from saga.utils.duplication import should_duplicate


thisdir = pathlib.Path(__file__).resolve().parent


def heft_rank_sort(network: Network, task_graph: TaskGraph) -> List[str]:
    """Sort tasks based on their rank (as defined in the HEFT paper).

    Args:
        network (Network): The network graph.
        task_graph (TaskGraph): The task graph.

    Returns:
        List[str]: The sorted list of tasks.
    """
    urank = upward_rank(network, task_graph) #Computes each tasks upward rank.
    topological_sort = { 
        node.name: i for i, node in enumerate(reversed(task_graph.topological_sort()))
    } #Builds a dict mapping task name to a integer tie-breaking index.
    rank = {node: (urank[node], topological_sort[node]) for node in urank} #Creates a dict mapping each task name to a tuple.
    order = sorted(list(rank.keys()), key=lambda x: rank.get(x, 0.0), reverse=True) #Sorts the task names by the tuple in descending order.
    return order #Returns the sorted list of tasks with the larger upward rank first.


class HeftScheduler(Scheduler):
    """Schedules tasks using the HEFT algorithm.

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
        schedule_order = heft_rank_sort(network, task_graph) #Gets the task execution order based on HEFT priority.
        schedule = Schedule(task_graph, network) #Creates an empty Schedule object for this network and task graph.
        for task_name in schedule_order: #Itereates through tasks in HEFT order.
            task = task_graph.get_task(task_name) #Looks up the full task object by name and sets the cost and other task properties.

            if schedule.is_scheduled(task_name): #Checks if the current task is already scheduled, if so we skip.
                continue

            duplicate_factor = 1 #Default is one copy of the task.
            if should_duplicate(task_name, task_graph, network): #Checks if duplication is allowed for this task.
                duplicate_factor = min(self.duplication_factor, len(task_graph.out_edges(task_name))) #If duplication is allowed allow up to duplication_factor of copies.

            min_finish_time = np.inf #Sets a default value to min_finish which tracks the best finish time found so far.
            best_nodes: PriorityQueue[Any] = PriorityQueue() #Creates a piority queue to rank nodes by finish time.
            for node in network.nodes: #Iterates through every node in the network as a candidate node for this task.
                start_time = schedule.get_earliest_start_time(
                    task=task, node=node, append_only=False
                ) #Computes the earliest time the task can start on this node.
                start_time = max(start_time, min_start_time) #Ensures the task doesen't start before the global min allowed start time.
                runtime = (
                    task_graph.get_task(task_name).cost / network.get_node(node).speed
                ) #Calculates how long the task will take on this node.
                finish_time = start_time + runtime #Computes when the task would finish on that node.
                best_nodes.put((finish_time, node)) #Adds the candidate node into the priority queue keyed by finish time.


            for _ in range(duplicate_factor): #Repeats the selection step once for each duplicate copy allowed.
                if best_nodes.empty(): #Stops if there are no nodes left to choose.
                    break
                min_finish_time, best_node = best_nodes.get() #Pops the node with the earliest finish time which is the current best placement for the task.
                
                new_task = ScheduledTask(
                    node=best_node.name,
                    name=task_name,
                    start=min_finish_time
                    - (
                        task_graph.get_task(task_name).cost
                        / best_node.speed
                    ),
                    end=min_finish_time,
                ) #Creates a scheduled task instance for this task copy.
                schedule.add_task(new_task) #Adds the shceduled task into the schedule.

        return schedule #Returns the final schedule object with all tasks placed on nodes.
