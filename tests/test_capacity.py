from sim_helpers import job

from clustersched.schedulers.capacity import FreeCapacity
from clustersched.sim.cluster import Cluster


def test_take_reduces_the_copy_and_leaves_the_cluster_alone() -> None:
    cluster = Cluster(2, 4.0, 1.0)
    free = FreeCapacity(cluster)
    free.take(job(0, 0.0, 1.0, cpu=3.0, mem=0.5), machine=1)
    assert free.cpu.tolist() == [4.0, 1.0]
    assert free.mem.tolist() == [1.0, 0.5]
    assert cluster.free_cpu.tolist() == [4.0, 4.0]


def test_may_fit_is_false_only_when_no_machine_could_fit() -> None:
    free = FreeCapacity(Cluster(2, 4.0, 1.0))
    free.take(job(0, 0.0, 1.0, cpu=3.0, mem=0.2), machine=0)
    free.take(job(1, 0.0, 1.0, cpu=1.0, mem=0.9), machine=1)
    # Free: machine 0 has 1 core and 0.8 memory, machine 1 has 3 cores and 0.1 memory.
    assert not free.may_fit(job(2, 0.0, 1.0, cpu=3.5))
    assert not free.may_fit(job(3, 0.0, 1.0, cpu=0.5, mem=0.9))
    # Passes the scalar check (3 cores somewhere, 0.8 memory somewhere) but fits nowhere.
    wide = job(4, 0.0, 1.0, cpu=3.0, mem=0.8)
    assert free.may_fit(wide)
    assert not free.fit_mask(wide).any()
