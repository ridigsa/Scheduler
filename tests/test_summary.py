import tarfile
from pathlib import Path

from clustersched.trace import alibaba, summary

FIXTURES = Path(__file__).parent / "fixtures"
CONFIGS = Path(__file__).parents[1] / "configs"


def build_fixture_data(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    for table in ("batch_task", "machine_meta"):
        with tarfile.open(raw / f"{table}.tar.gz", "w:gz") as tar:
            tar.add(FIXTURES / f"{table}.csv", arcname=f"{table}.csv")
    processed = tmp_path / "processed"
    alibaba.build(raw, processed)
    return processed


def test_write_summary_creates_report_and_plot(tmp_path: Path) -> None:
    processed = build_fixture_data(tmp_path)
    results = tmp_path / "results"

    summary.write_summary(processed, CONFIGS / "split.yaml", results)

    text = (results / "data_summary.md").read_text()
    assert "10 batch_task rows read, 3 kept" in text
    assert "| plan_mem in (0, 100] | 2 |" in text
    assert "2 machines with 96 cores each" in text
    assert "![Tasks arriving per hour](arrivals_per_hour.png)" in text
    assert (results / "arrivals_per_hour.png").stat().st_size > 0


def test_summary_counts_jobs_for_each_cap(tmp_path: Path) -> None:
    processed = build_fixture_data(tmp_path)
    summary.write_summary(processed, CONFIGS / "split.yaml", tmp_path / "results")
    text = (tmp_path / "results" / "data_summary.md").read_text()
    # Kept tasks have 4, 3 and 1 instances.
    assert "| 1 | 3 |" in text
    assert "| 10 | 8 |" in text
    assert "| none | 8 |" in text
