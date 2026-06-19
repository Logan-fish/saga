import logging
import pathlib
import pandas as pd
from functools import lru_cache
import plotly.express as px
from typing import Tuple

import networkx as nx

from saga import Network, Schedule, TaskGraph
from saga.utils.random_graphs import get_branching_dag, get_network
from saga.schedulers import HeftScheduler, CpopScheduler, AltHeftScheduler, AltCpopScheduler
from saga.schedulers.parametric import ParametricScheduler
from saga.schedulers.parametric.components import (
    GreedyInsert,
    GreedyInsertCompareFuncs,
    UpwardRanking,
)
from saga.utils.draw import draw_gantt, draw_network, draw_task_graph

logging.basicConfig(level=logging.INFO)

thisdir = pathlib.Path(__file__).parent.absolute()
savedir = thisdir / "outputs"
savedir.mkdir(exist_ok=True)


def get_instance(branching: int) -> Tuple[Network, TaskGraph]:
    network = get_network()
    task_graph = get_branching_dag(branching_factor=branching)
    return network, task_graph


def heft_schedule():
    network, task_graph = get_instance()
    scheduler = HeftScheduler()
    schedule = scheduler.schedule(network, task_graph)
    return schedule


def cpop_schedule():
    network, task_graph = get_instance()
    scheduler = CpopScheduler()
    schedule = scheduler.schedule(network, task_graph)
    return schedule


def parametric_schedule():
    network, task_graph = get_instance()
    scheduler = ParametricScheduler(
        initial_priority=UpwardRanking(),
        insert_task=GreedyInsert(
            append_only=False, compare=GreedyInsertCompareFuncs.EFT, critical_path=False
        ),
    )
    schedule = scheduler.schedule(network, task_graph)
    return schedule


def altheft_schedule():
    network, task_graph = get_instance()
    scheduler = AltHeftScheduler()
    schedule = scheduler.schedule(network, task_graph)
    return schedule


def altheft_all_orders():
    network, task_graph = get_instance()
    scheduler = AltHeftScheduler()
    return scheduler.schedule_sampled_topological_orders(network, task_graph)


def altcpop_schedule():
    network, task_graph = get_instance()
    scheduler = AltCpopScheduler()
    schedule = scheduler.schedule(network, task_graph)
    return schedule


def altcpop_all_orders():
    network, task_graph = get_instance()
    scheduler = AltCpopScheduler()
    return scheduler.schedule_sampled_topological_orders(network, task_graph)


def main():
    numsamples = 100
    branchingfactors = [2, 3]
    altcpopscheduler = AltCpopScheduler()
    cpopscheduler = CpopScheduler()
    altheftscheduler = AltHeftScheduler()
    heftscheduler = HeftScheduler()
    

    results = []
    for branchingfactor in branchingfactors:
        for sample in range(numsamples):
            network, taskGraph = get_instance(branchingfactor)
            heft_topo_log = altheftscheduler.schedule_sampled_topological_orders(network, taskGraph)
            cpop_topo_log = altcpopscheduler.schedule_sampled_topological_orders(network, taskGraph)
            
            for _, sched in heft_topo_log:
                results.append([branchingfactor, sample, "topologicalHEFT", sched.makespan])
            
            for _, sched in cpop_topo_log:
                results.append([branchingfactor, sample, "topologicalCPOP", sched.makespan])
            
            results.append([branchingfactor, sample, "normalHEFT", heftscheduler.schedule(network, taskGraph).makespan])
            results.append([branchingfactor, sample, "normalCPOP", cpopscheduler.schedule(network, taskGraph).makespan])

    df = pd.DataFrame(results, columns=["branchingfactor", "sample", "strategy", "makespan"])
    output_path = savedir / "output.csv"
    df.to_csv(output_path, index=False)

    fig = px.box(df, x="strategy", y="makespan", color="strategy", title="Makespan Distribution by Strategy")
    fig.show()

if __name__ == "__main__":
    main()
