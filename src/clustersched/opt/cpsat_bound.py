"""Offline lower bound on total job completion time with OR-Tools CP-SAT, for small instances."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from ortools.sat.python import cp_model

from clustersched.sim.job import Job

# The trace gives CPU in hundredths of a core and memory in ten-thousandths of a machine, so these
# scales turn every demand into the exact integer CP-SAT needs.
CPU_SCALE = 100
MEM_SCALE = 10_000
UNIT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class BoundResult:
    """CP-SAT's answer for one instance. Totals are summed JCT (end minus arrival) in seconds.

    bound is at most the total JCT of every valid schedule, whether or not the search finished;
    best is the total JCT of the best schedule found, NaN if none was found in time.
    """

    status: str
    bound: float
    best: float
    start: npt.NDArray[np.float64]
    machine: npt.NDArray[np.int64]
    solve_seconds: float


def solve_bound(
    jobs: list[Job],
    n_machines: int,
    machine_cpu: float,
    machine_mem: float,
    time_limit: float,
    workers: int = 8,
    seed: int = 0,
    break_symmetry: bool = True,
) -> BoundResult:
    """Minimise total JCT on identical machines with CP-SAT, stopping after time_limit seconds.

    Each job has one optional interval per machine, starts no earlier than its arrival and runs on
    exactly one machine; CPU and memory are cumulative constraints per machine. The result's
    arrays follow the order of jobs.
    """
    if not jobs:
        raise ValueError("an instance needs at least one job")
    if n_machines < 1:
        raise ValueError("an instance needs at least one machine")
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    arrival = _whole_units([job.arrival for job in jobs], 1, "arrival")
    duration = _whole_units([job.duration for job in jobs], 1, "duration")
    cpu = _whole_units([job.cpu for job in jobs], CPU_SCALE, "cpu")
    mem = _whole_units([job.mem for job in jobs], MEM_SCALE, "mem")
    # Demands are whole units, so a set of jobs fits on a machine exactly when its total is at
    # most the capacity rounded down.
    cpu_capacity = math.floor(machine_cpu * CPU_SCALE + UNIT_TOLERANCE)
    mem_capacity = math.floor(machine_mem * MEM_SCALE + UNIT_TOLERANCE)
    too_big = np.flatnonzero((cpu > cpu_capacity) | (mem > mem_capacity))
    if len(too_big):
        raise ValueError(f"job {jobs[int(too_big[0])].job_id} does not fit on an empty machine")

    # Some optimal schedule has no job that could start earlier on its machine without moving
    # another, and in such a schedule every job ends by the last arrival plus all the durations.
    # Capping start times there removes no optimum, so the bound stays valid.
    horizon = int(arrival.max() + duration.sum())
    model = cp_model.CpModel()
    starts: list[cp_model.IntVar] = []
    chosen: list[list[cp_model.IntVar]] = []
    every_job: list[cp_model.IntervalVar] = []
    on_machine: list[list[tuple[cp_model.IntervalVar, int]]] = [[] for _ in range(n_machines)]
    for j in range(len(jobs)):
        size = int(duration[j])
        start = model.new_int_var(int(arrival[j]), horizon - size, f"start_{j}")
        starts.append(start)
        every_job.append(model.new_fixed_size_interval_var(start, size, f"job_{j}"))
        # Machines are identical, so any schedule can be relabelled so that machines are numbered
        # by the first job they run; then job j uses one of the first j + 1 machines. Searching
        # only those schedules keeps an optimum and removes many copies of each schedule.
        allowed = min(j + 1, n_machines) if break_symmetry else n_machines
        literals = []
        for m in range(allowed):
            present = model.new_bool_var(f"job_{j}_on_{m}")
            interval = model.new_optional_fixed_size_interval_var(
                start, size, present, f"job_{j}_on_{m}"
            )
            on_machine[m].append((interval, j))
            literals.append(present)
        model.add_exactly_one(literals)
        chosen.append(literals)

    for placed in on_machine:
        intervals = [interval for interval, _ in placed]
        model.add_cumulative(intervals, [int(cpu[j]) for _, j in placed], cpu_capacity)
        model.add_cumulative(intervals, [int(mem[j]) for _, j in placed], mem_capacity)
    # Implied by the per-machine constraints, but stated over the whole cluster it gives the
    # solver's relaxation a direct view of total capacity, which tightens the bound.
    model.add_cumulative(every_job, [int(c) for c in cpu], cpu_capacity * n_machines)
    model.add_cumulative(every_job, [int(m) for m in mem], mem_capacity * n_machines)
    model.minimize(cp_model.LinearExpr.sum(starts) + int(duration.sum() - arrival.sum()))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    status = solver.solve(model)
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise RuntimeError(f"CP-SAT returned {solver.status_name(status)} for a valid instance")

    found = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    start_at = np.full(len(jobs), np.nan)
    machine = np.full(len(jobs), -1, dtype=np.int64)
    if found:
        for j, literals in enumerate(chosen):
            start_at[j] = solver.value(starts[j])
            machine[j] = next(m for m, lit in enumerate(literals) if solver.boolean_value(lit))
    return BoundResult(
        status=solver.status_name(status),
        bound=float(solver.best_objective_bound),
        best=float(solver.objective_value) if found else math.nan,
        start=start_at,
        machine=machine,
        solve_seconds=float(solver.wall_time),
    )


def _whole_units(values: list[float], scale: int, what: str) -> npt.NDArray[np.int64]:
    scaled = np.asarray(values, dtype=np.float64) * scale
    units = np.rint(scaled)
    # Rounding a demand up could forbid schedules the simulator allows, so the bound would stop
    # being a bound; rounding down could let the solver's schedule overfill a machine.
    if not np.allclose(scaled, units, rtol=0, atol=UNIT_TOLERANCE):
        raise ValueError(f"every {what} must be a whole multiple of 1/{scale}")
    return units.astype(np.int64)
