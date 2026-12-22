import pytest
from sim_helpers import job

from clustersched.schedulers.best_fit import BestFit
from clustersched.schedulers.tetris import Tetris
from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job


def cluster_with(n_machines: int, running: list[tuple[Job, int]]) -> Cluster:
    cluster = Cluster(n_machines, 4.0, 1.0)
    for filler, machine in running:
        cluster.place(filler, machine, now=0.0)
    return cluster


def test_job_goes_where_the_room_matches_what_it_needs_unlike_best_fit() -> None:
    # Machine 0 has 3.5 cores and 0.2 memory free, machine 1 has 1 core and 0.9 memory.
    cluster = cluster_with(
        2, [(job(90, 0.0, 100.0, cpu=0.5, mem=0.8), 0), (job(91, 0.0, 100.0, cpu=3.0), 1)]
    )
    memory_heavy = [job(0, 1.0, 10.0, cpu=0.5, mem=0.15)]
    # Dot products: 0.125 * 0.875 + 0.15 * 0.2 = 0.139 on machine 0, 0.166 on machine 1.
    assert Tetris().schedule(1.0, memory_heavy, cluster) == [(0, 1)]
    # Best-fit packs it where the least room is left: 0.8 on machine 0 against 0.875.
    assert BestFit().schedule(1.0, memory_heavy, cluster) == [(0, 0)]
    cpu_heavy = [job(1, 1.0, 10.0, cpu=1.0, mem=0.05)]
    # Dot products: 0.229 on machine 0, 0.108 on machine 1.
    assert Tetris().schedule(1.0, cpu_heavy, cluster) == [(1, 0)]


def test_packing_alone_prefers_the_bigger_job() -> None:
    cluster = cluster_with(1, [(job(90, 0.0, 100.0, cpu=1.0), 0)])
    small_then_big = [job(0, 1.0, 10.0, cpu=1.0), job(1, 1.0, 1000.0, cpu=3.0)]
    # Only one of the two fits in the 3 free cores.
    assert Tetris(srt_weight=0.0).schedule(1.0, small_then_big, cluster) == [(1, 0)]


def test_shortness_term_lets_a_much_shorter_job_win() -> None:
    cluster = cluster_with(1, [(job(90, 0.0, 100.0, cpu=1.0), 0)])
    small_then_big = [job(0, 1.0, 10.0, cpu=1.0), job(1, 1.0, 1000.0, cpu=3.0)]
    # Scores 0.28 + 0.92 for the short job against 0.65 + 0.01 for the long one.
    assert Tetris(srt_weight=1.0).schedule(1.0, small_then_big, cluster) == [(0, 0)]


def test_weight_is_relative_to_the_size_of_the_dot_products() -> None:
    # On a 96-core machine with 6 cores free the dot products are a few thousandths, so an
    # unscaled weight of 1 would let shortness decide alone and start the 1-core job. Scaled, the
    # 6-core job wins: it is six times bigger and only twice as long.
    cluster = Cluster(1, 96.0, 1.0)
    cluster.place(job(90, 0.0, 100.0, cpu=90.0, mem=0.001), 0, now=0.0)
    short_then_big = [job(0, 1.0, 10.0, cpu=1.0, mem=0.001), job(1, 1.0, 20.0, cpu=6.0, mem=0.001)]
    assert Tetris(srt_weight=1.0).schedule(1.0, short_then_big, cluster) == [(1, 0)]


def test_scores_are_recomputed_after_each_placement() -> None:
    cluster = cluster_with(2, [])
    # Both pick machine 0 on a tie; after the first, machine 0 has 1 core left.
    jobs = [job(0, 1.0, 10.0, cpu=3.0), job(1, 1.0, 10.0, cpu=3.0)]
    assert Tetris().schedule(1.0, jobs, cluster) == [(0, 0), (1, 1)]


def test_name_says_which_estimator_it_uses() -> None:
    assert Tetris().name == "Tetris (oracle)"


def test_negative_weight_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Tetris(srt_weight=-0.5)
