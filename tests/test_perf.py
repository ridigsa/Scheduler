from pathlib import Path

from clustersched.sim import perf
from clustersched.trace import synthetic

CONFIGS = Path(__file__).parents[1] / "configs"


def test_benchmark_row_and_report(tmp_path: Path) -> None:
    params = synthetic.load_params(CONFIGS / "synthetic.yaml")
    tasks = synthetic.generate(params, 300, seed=2)
    bench = perf.Benchmark("tiny", start=0, length=int(tasks["arrival"].max()) + 1, max_instances=3)

    row = perf.run_benchmark(tasks, machine_cpu=96.0, machine_mem=1.0, bench=bench)
    assert row["Slice"] == "tiny"
    assert int(row["Jobs"].replace(",", "")) > 300

    report = tmp_path / "sim_perf.md"
    perf.write_report([row, row], report)
    lines = report.read_text().splitlines()
    assert lines[0] == "# Simulator performance"
    assert sum(line.startswith("| tiny |") for line in lines) == 2
