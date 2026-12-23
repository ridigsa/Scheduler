import json
from pathlib import Path

import numpy as np
import pytest

from clustersched.trace import synthetic
from clustersched.trace.slicing import DAY

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    """A processed-data folder with synthetic tasks spread over test days 6 and 7, ~60 an hour,
    and a predicted duration for each."""
    tasks = synthetic.generate(synthetic.load_params(CONFIGS / "synthetic.yaml"), 3000, seed=4)
    rng = np.random.default_rng(4)
    tasks["arrival"] = np.sort(rng.integers(6 * DAY, 8 * DAY, len(tasks)))
    processed = tmp_path / "processed"
    processed.mkdir()
    tasks.to_parquet(processed / "tasks.parquet", index=False)
    # Predictions off by up to about 3x either way, standing in for the duration model's.
    predicted = tasks["duration"].clip(lower=1) * rng.lognormal(0.0, 0.5, len(tasks))
    predictions = tasks[["task_id"]].assign(predicted_duration=predicted)
    predictions.to_parquet(processed / "predicted_duration.parquet", index=False)
    (processed / "machines.json").write_text(json.dumps({"count": 4034, "cpu": 96.0, "mem": 1.0}))
    return processed
