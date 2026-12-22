import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from clustersched.trace import alibaba

FIXTURES = Path(__file__).parent / "fixtures"
BATCH_TASK = FIXTURES / "batch_task.csv"
MACHINE_META = FIXTURES / "machine_meta.csv"


def test_read_tasks_keeps_only_valid_finished_tasks() -> None:
    tasks = alibaba.read_tasks(BATCH_TASK)
    kept = list(zip(tasks["job_name"], tasks["task_name"], strict=True))
    assert kept == [("j_1", "R2_1"), ("j_7", "task_abc=="), ("j_1", "M1")]


def test_read_tasks_orders_by_arrival_and_numbers_tasks() -> None:
    tasks = alibaba.read_tasks(BATCH_TASK)
    assert tasks["arrival"].tolist() == [100, 100, 200]
    assert tasks["task_id"].tolist() == [0, 1, 2]


def test_read_tasks_converts_units() -> None:
    tasks = alibaba.read_tasks(BATCH_TASK).set_index("task_id")
    assert tasks.loc[2, "duration"] == 60
    assert tasks.loc[2, "cpu"] == pytest.approx(1.0)
    assert tasks.loc[2, "mem"] == pytest.approx(0.005)
    assert tasks.loc[1, "instance_num"] == 3


def test_sub_second_task_gets_one_second() -> None:
    tasks = alibaba.read_tasks(BATCH_TASK)
    assert tasks.loc[0, "duration"] == 1


def test_chunked_read_matches_single_read() -> None:
    pd.testing.assert_frame_equal(
        alibaba.read_tasks(BATCH_TASK, chunksize=2), alibaba.read_tasks(BATCH_TASK)
    )


def test_machine_capacity() -> None:
    assert alibaba.read_machine_capacity(MACHINE_META) == {"count": 2, "cpu": 96.0, "mem": 1.0}


def test_machine_capacity_rejects_mixed_sizes(tmp_path: Path) -> None:
    mixed = tmp_path / "machine_meta.csv"
    mixed.write_text("m_1,0,1,a,96,100,USING\nm_2,0,2,b,64,100,USING\n")
    with pytest.raises(ValueError):
        alibaba.read_machine_capacity(mixed)


def test_build_reads_csv_inside_archives(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for csv in (BATCH_TASK, MACHINE_META):
        with tarfile.open(raw / f"{csv.stem}.tar.gz", "w:gz") as tar:
            tar.add(csv, arcname=csv.name)

    out = tmp_path / "processed"
    alibaba.build(raw, out)

    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "tasks.parquet"), alibaba.read_tasks(BATCH_TASK)
    )
    machines = json.loads((out / "machines.json").read_text())
    assert machines == {"count": 2, "cpu": 96.0, "mem": 1.0}
