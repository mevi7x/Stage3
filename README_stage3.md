# Stage 3 - parallel traffic simulation (strip decomposition)

Files (put them in the SAME folder as `traffic_sequential.py` from Stage 1):

| File | Purpose |
|---|---|
| `traffic_parallel_strips.py` | the parallel simulator (all 3 phases parallelised) + `--verify` self-test |
| `bench_stage3.py` | benchmark: sequential vs parallel, strong or weak scaling, one CSV per laptop |
| `analyze_stage3.py` | merges the CSVs -> tables (Markdown/CSV) and figures for the paper |

## 1. Check that everything works (about 5 seconds)
```
python traffic_parallel_strips.py --verify
```
Expected last line: `ALL TESTS PASSED` (P=1 identical to the sequential program, all invariants OK,
two runs identical for every P).

## 2. Run on EACH laptop (plugged in, best-performance power mode, nothing else running)
```
python bench_stage3.py --quick                       # 1-2 min, just to see it works
python bench_stage3.py --name <YourName>             # strong scaling: 1k / 10k / 100k cars
python bench_stage3.py --name <YourName> --weak --base-cars 12500     # weak scaling (optional)
```
Defaults: 500 steps, 7 repetitions (5 for 100k cars) after a warm-up, p = 1, 2, 4, 8 ... up to the
number of logical cores. Output: `stage3_<YourName>.csv` (strong and weak rows are appended to the
same file; send it to the group leader). Roughly 15-30 minutes on a slow laptop, mostly the sequential
100k-car runs. If time is short use `--repeats 5 --repeats-large 3`.

## 3. Analysis (group leader)
```
python analyze_stage3.py stage3_*.csv --out stage3_report
```
`stage3_report/tables.md` has speed-up, efficiency, Karp-Flatt and correctness per laptop and size;
the PNG figures go into the Results section.

## How the parallel code works (for the Methodology section)
* The N x N torus is split into P horizontal strips; each worker process OWNS the cells (occupancy,
  signals) and the cars of its strip. Only the owner writes a cell -> no locks, no data races.
* Cars whose target is inside the strip move immediately (as in the sequential code).
* A car in a border row that wants to enter the neighbour strip writes a request into an exchange
  buffer (shared-memory mailbox) and waits.
* Two barriers per time step: (1) all requests written, (2) all replies written. In between the OWNER of
  the target cell checks the real capacity and accepts or rejects each request in a fixed order.
* Statistics are computed per strip and combined by a reduction at the end.
* Result: deterministic for a given P (unlike the global-lock version of Assignment 2), P=1 is identical
  to the sequential program, P>1 may differ slightly near strip borders -> correctness is checked with
  invariants: no missing or duplicated car, no cell above capacity, occupancy = real car positions,
  statistics consistent.

**Difference from the Stage 2 plan:** because the workers share memory, the owner of a cell checks the
real occupancy itself, so no ghost-row copy is needed (ghost rows are for distributed memory). The
Stage 3 paper should describe this version.

## Timing definitions
* `compute_s`: loop time only (from a common start barrier to the end), comparable with the Stage 1
  timing. Used for speed-up and efficiency.
* `total_s`: end-to-end including process start-up and data transfer (reported as "speed-up incl. start-up").
