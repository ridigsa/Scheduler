# cluster-sched

I built a discrete-event simulator that replays the batch tasks of the Alibaba 2018 cluster trace,
and used it to compare classic scheduling heuristics with versions that order jobs by durations
predicted by a LightGBM model instead of the true durations. On small instances I also solved for
the best possible schedule with CP-SAT, to see how far each heuristic is from it.

![Mean job completion time against load](results/jct_vs_load.png)

**Headline:** at a target load of 0.9 on 32 machines, shortest-job-first ordered by predicted
durations cut mean job completion time (JCT) from 250 s under FIFO to 110 s, keeping 91% of the
gain that exact durations give (97.0 s).

**Replay:** the page in [viewer/](viewer/) plays half an hour of FIFO first-fit and SJF (predicted)
side by side on the same jobs. By the end of it, 40,914 jobs are waiting under FIFO first-fit and
7,425 under SJF (predicted).

![The replay viewer playing the half hour](viewer/replay.gif)

## What I built

```
 Alibaba 2018 batch_task.csv
        |  cs data: filter bad rows, one row per task
        v
 data/processed/tasks.parquet          configs/split.yaml: train days 1-4, validation 5, test 6-7
        |                                         |
        |                       predict/features.py: submit-time features, history from
        |                       tasks that finished before each arrival
        |                                         |
        |                       predict/duration_model.py: LightGBM on log(duration)
        |                                         |
        v                                         v
 trace/slicing.py: a 6 h slice of     data/processed/predicted_duration.parquet
 the test days, arrivals compressed               |
 to a target load                                 |
        |                                         |
        v                                         v
 sim/engine.py: event loop  <---->  schedulers/: FIFO first-fit, best-fit, SJF, EASY
        |                           backfilling, Tetris; each with exact or predicted durations
        v
 sim/metrics.py -> experiments/sweep.py -> results/sweep.parquet -> experiments/plots.py
                                                                    -> figures and tables

 opt/cpsat_bound.py + experiments/optimality_gap.py -> results/optimality_gap.md

 results/runs -> experiments/replay.py -> viewer/replay.json -> viewer/index.html
```

- **Simulator** (`sim/`): identical machines with CPU and memory, non-preemptive jobs, all
  events at one timestamp applied before the scheduler is called. Every placement is checked.
  With FIFO first-fit on 64 machines it replays one test day of 2.04 million tasks in 45 s,
  about 90,800 events per second ([results/sim_perf.md](results/sim_perf.md)).
- **Schedulers** (`schedulers/`): FIFO first-fit, best-fit, shortest-job-first (SJF), EASY
  backfilling and a Tetris-style packer. SJF, EASY and Tetris take a duration estimator, so each
  can run with the true duration ("oracle") or with a prediction.
- **Duration predictor** (`predict/`): LightGBM on the log of each task's duration, using only
  what is known when the task is submitted. A property test checks that no feature changes when
  the future changes.
- **Experiments** (`experiments/`): a resumable sweep over schedulers, target loads and seeds,
  where each seed is a different 6-hour slice of the test days with a 2-hour warm-up.
- **Offline bound** (`opt/`): CP-SAT minimises total JCT on instances of 30 to 60 jobs. Its
  objective bound is a lower bound for every schedule, even when the search stops at the time
  limit.
- **Replay viewer** (`viewer/`): static HTML, CSS and plain JavaScript. `cs export-replay` writes
  half an hour of two sweep runs to `viewer/replay.json` (204 KB): each machine's CPU and memory
  in use averaged over 5 s, the queue, and the jobs finished. The page animates the machines as
  bars and draws the queue and the mean JCT of finished jobs as they grow.

## Results

Every number here comes from a file in `results/` written by a `cs` command.

### Mean job completion time (s)

From [results/sweep_results.md](results/sweep_results.md): 32 machines, 84 runs, mean over 3
slices with the half-width of a 95% t-interval over slices.

| Scheduler | load 0.5 | load 0.7 | load 0.9 | load 0.95 |
|---|---|---|---|---|
| Tetris (oracle) | 72.5 ± 43.5 | 81.1 ± 59.1 | 97.7 ± 112 | 101 ± 122 |
| SJF (oracle) | 72.5 ± 43.5 | 80.6 ± 57.9 | 97.0 ± 110 | 100 ± 119 |
| SJF (predicted) | 74.0 ± 42.4 | 96.4 ± 110 | 110 ± 150 | 114 ± 160 |
| best-fit | 76.8 ± 44.2 | 140 ± 289 | 191 ± 467 | 194 ± 470 |
| EASY backfilling (predicted) | 77.6 ± 45.8 | 146 ± 309 | 193 ± 477 | 195 ± 476 |
| EASY backfilling (oracle) | 82.4 ± 50.9 | 161 ± 325 | 219 ± 493 | 234 ± 530 |
| FIFO first-fit | 87.4 ± 57.1 | 176 ± 353 | 250 ± 545 | 269 ± 584 |

The intervals are wide because the three slices differ a lot in how busy they are. At load 0.9,
FIFO's mean JCT is 82.1 s on one slice, 169 s on another and 498 s on the third. Read slice by
slice (the per-slice table in the same file), both SJF versions beat FIFO by a wide margin on
the two busy slices, and on the quiet one every scheduler is within 0.3 s of the others.

### What I found

- **Predicted durations keep most of SJF's gain.** SJF with predicted durations keeps 84% to 92%
  of the gain over FIFO that exact durations give, depending on load. The predictor's rank
  correlation with true durations on the test days is 0.749, against 0.448 for the median of
  past runs of the same task name; its typical error is a factor of 2.48 either way
  ([results/predictor.md](results/predictor.md)).
- **Ordering matters more than packing here.** Tetris with exact durations is within about 1 s of
  SJF (oracle) at every load, while best-fit, which only packs, is at 191 s at load 0.9.
- **The heuristics are close to optimal on small instances.** Against the CP-SAT bound, mean JCT
  gaps averaged 0.4% (30 jobs) and 0.8% (60 jobs) for SJF (oracle), and 0.8% and 1.6% for FIFO;
  the worst instance was 8.9% for FIFO, best-fit and EASY
  ([results/optimality_gap.md](results/optimality_gap.md)). These instances are short bursts
  where most of each JCT is the task's own run time, so every gap is small. CP-SAT proved
  optimality on 8 of 10 instances of 30 jobs and 4 of 10 of 60 jobs within 60 s.
- **Target load is not achieved load.** At a target of 0.9 the measured CPU utilisation is 0.73,
  because work from long jobs runs past the end of the measured window and is not counted.

## Where it loses

- **SJF starves long jobs.** At load 0.9 the longest wait of any job was 5,778 s under SJF
  (oracle) and 6,208 s under SJF (predicted), against 2,879 s under FIFO. The mean hides this.
- **Predictions cost SJF at the tail.** At load 0.9 the 95th percentile bounded slowdown is 1.48
  with predicted durations and 1.15 with exact ones.
- **EASY backfilling loses to plain best-fit on mean JCT** at every load (219 s against 191 s at
  load 0.9). Its reservation protects the job at the head of the queue at the cost of the average.
- **EASY with predicted durations beats EASY with exact ones (193 s against 219 s), but not for a
  good reason.** It behaves almost exactly like best-fit (191 s), and its longest wait (3,124 s)
  is above EASY (oracle)'s 2,854 s. It gains the mean by giving up part of the protection that
  makes EASY worth using.
- **SJF is not always best.** On one 30-job instance FIFO matched the optimum while SJF (oracle)
  was 1.6% above it.
- **On a quiet slice nothing helps.** On the least busy slice at load 0.9, every scheduler is
  between 81.8 s and 82.1 s, because almost no job waits.

## Simplifications and limitations

- Only batch tasks are replayed. The trace's machines also run online services, which I ignore;
  on the full 4,034-machine cluster the batch load alone is tiny. So I simulate 32 identical
  96-core machines and compress arrival times to reach a target load. Compression changes how
  closely tasks arrive, not their durations or demands.
- Each task becomes one job: a task's many instances count as one. The task's requested CPU and
  memory are its demand; real usage is ignored.
- Dependencies between tasks of the same job are ignored, and there are no failures, preemption,
  data locality or network.
- Duration is the trace's end time minus start time. Tasks that ran for under a second count as
  1 s; 17.5% of tasks have a duration of 1 s.
- The cleaned trace keeps 14,056,600 of 14,295,731 batch_task rows
  ([results/data_summary.md](results/data_summary.md)). Days 0 and 8 are almost empty and unused.
- History features use trace time (tasks that finished before a task arrived in the trace), not
  simulated time. Day of week is left out because the training set has only four days.
- Three slices per load is few; the intervals above are wide for that reason.
- Decision times are wall-clock times on my laptop, measured on battery and on mains power, so I
  only compare them by order of magnitude.
- The CP-SAT comparison uses small machines (4 cores) so that a few dozen jobs compete for room,
  and still has little contention. It says nothing about long queues under sustained load.
- I have not built the reinforcement learning scheduler from my original plan.

## How to reproduce

You need [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.11 and the locked
dependencies. On Windows I used `mingw32-make`; each target is one or two `uv run cs ...`
commands, so you can also run them directly. The data, job records and model take about 1 GB of
disk.

`make reproduce` runs every step below in order, except the tests.

```
make setup        # install the locked environment
make data         # download batch_task and machine_meta (SHA-256 checked), build data/processed
make predictor    # train the duration model, write predicted durations for the test days
make perf         # simulator throughput, results/sim_perf.md
make experiments  # the load sweep; resumes if stopped
make bound        # every scheduler against the CP-SAT bound on small instances
make plots        # figures and results/sweep_results.md
make viewer       # half an hour of two runs for the replay page, viewer/replay.json
make test         # the test suite; make lint runs ruff and mypy
```

The sweep is the slow part. Its 84 runs add up to about 25 hours on my laptop, so about 12 hours
with the 2 workers set in `configs/sweep.yaml`. The predictor took about 15 minutes and the bound
about 8.

Run settings live in `configs/`: `run.yaml` for one run, `sweep.yaml` for the grid,
`optimality_gap.yaml` for the bound, `replay.yaml` for the viewer's half hour, `split.yaml` for
the day split.

To watch the replay on your own machine, serve the folder and open http://localhost:8000.
Browsers block the page's data file when the page is opened straight from disk.

```
uv run python -m http.server -d viewer
```

### With Docker

The `Dockerfile` installs the same locked environment on Linux and runs `make reproduce`. Mount
`results/` to keep what it writes and `data/` to skip the download on a second run:

```
docker build -t cluster-sched .
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/results:/app/results" cluster-sched
```

The replay data goes to `viewer/replay.json`; mount `viewer/` too to keep it. I have not run
the image myself because Docker is not installed on my laptop. CI builds it and runs the test
suite inside it.

## References

- A. Verma, L. Pedrosa, M. Korupolu, D. Oppenheimer, E. Tune and J. Wilkes. Large-scale cluster
  management at Google with Borg. EuroSys 2015.
- H. Mao, M. Alizadeh, I. Menache and S. Kandula. Resource Management with Deep Reinforcement
  Learning. HotNets 2016.
- H. Mao, M. Schwarzkopf, S. B. Venkatakrishnan, Z. Meng and M. Alizadeh. Learning Scheduling
  Algorithms for Data Processing Clusters. SIGCOMM 2019.
- R. Grandl, G. Ananthanarayanan, S. Kandula, S. Rao and A. Akella. Multi-Resource Packing for
  Cluster Schedulers. SIGCOMM 2014.
- A. W. Mu'alem and D. G. Feitelson. Utilization, Predictability, Workloads, and User Runtime
  Estimates in Scheduling the IBM SP2 with Backfilling. IEEE Transactions on Parallel and
  Distributed Systems 12(6), 2001.
- Alibaba cluster-trace-v2018, [alibaba/clusterdata](https://github.com/alibaba/clusterdata) on
  GitHub.

## License

MIT; see [LICENSE](LICENSE).
