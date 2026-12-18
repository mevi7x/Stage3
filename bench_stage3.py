#!/usr/bin/env python3
"""
ARTI 503 - Project Stage 3 - benchmark driver (run it on EACH laptop)

Needs in the same folder:  traffic_sequential.py  and  traffic_parallel_strips.py

What it does
------------
STRONG scaling (default): for every number of cars V the sequential Stage 1 program and the
parallel program (p = 1, 2, 4, 8 ... processes) run on the SAME input. Runs are interleaved
(seq, p=1, p=2, ... then the next repetition) so slow thermal drift hits every version equally.
Every parallel run is checked with the invariants (no lost / duplicated car, no cell over
capacity, ...). One CSV row per run is appended to the output file.

WEAK scaling (--weak): the work per process stays constant (base_cars * p cars on p processes).

Examples
--------
    python bench_stage3.py --quick                          # 1-2 minutes: check that it works
    python bench_stage3.py --name Sara                      # full strong-scaling benchmark
    python bench_stage3.py --name Sara --weak --base-cars 12500

Tips for fair timing: plug the laptop in, use the "best performance" power mode, close other
programs and do not touch the laptop while it runs. Send back the CSV file it creates.
"""
import argparse
import csv
import multiprocessing as mp
import os
import platform
import statistics

import traffic_sequential as S
import traffic_parallel_strips as TP

FIELDS = ["name", "cpu", "arch", "logical_cores", "python", "os", "mode", "version", "partition",
          "cars", "grid", "steps", "procs", "run", "compute_s", "total_s", "moved", "mean_density",
          "congested", "peak", "correct", "t_signals", "t_move", "t_wait1", "t_exchange",
          "t_wait2", "t_apply", "t_density", "imbalance"]


def default_procs():
    n = os.cpu_count() or 4
    p, out = 1, []
    while p <= n:
        out.append(p)
        p *= 2
    if out[-1] != n:
        out.append(n)
    return out


def base_row(args, cpu, cores, mode, partition):
    return {"name": args.name, "cpu": cpu, "arch": platform.machine(), "logical_cores": cores,
            "python": platform.python_version(), "os": platform.system(), "mode": mode,
            "partition": partition}


def write_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def seq_row(base, V, grid, steps, r):
    total, (ts, tm, td), (moved, stats) = S.run_simulation(grid, V, steps)
    row = dict(base, version="sequential", cars=V, grid=grid, steps=steps, procs=1, run=r,
               compute_s=round(total, 4), total_s=round(total, 4), moved=moved,
               mean_density=round(stats[0], 6), congested=stats[1], peak=stats[2], correct=True,
               t_signals=round(ts, 4), t_move=round(tm, 4), t_density=round(td, 4))
    return row


def par_row(base, V, grid, steps, P, r, partition):
    x = TP.run_parallel(grid, V, steps, P, partition=partition)
    row = dict(base, version="parallel", cars=V, grid=grid, steps=steps, procs=P, run=r,
               compute_s=round(x["compute_s"], 4), total_s=round(x["total_s"], 4), moved=x["moved"],
               mean_density=round(x["stats"][0], 6), congested=x["stats"][1], peak=x["stats"][2],
               correct=x["correct"], t_signals=round(x["phase_sig"], 4),
               t_move=round(x["phase_move"], 4), t_wait1=round(x["phase_wait1"], 4),
               t_exchange=round(x["phase_exch"], 4), t_wait2=round(x["phase_wait2"], 4),
               t_apply=round(x["phase_apply"], 4), t_density=round(x["phase_dens"], 4),
               imbalance=round(x["imbalance"], 3))
    if not x["correct"]:
        print("   !!! INVARIANT VIOLATION:", x["checks"])
    return row


def med(rows, key="compute_s"):
    return statistics.median(r[key] for r in rows)


def main():
    ap = argparse.ArgumentParser(description="Stage 3 benchmark")
    ap.add_argument("--name", default="student", help="your name (tag for the results)")
    ap.add_argument("--cars", type=int, nargs="*", default=[1000, 10000, 100000])
    ap.add_argument("--procs", type=int, nargs="*", default=None, help="default: 1,2,4,8.. up to cores")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=7, help="repetitions (after one warm-up)")
    ap.add_argument("--repeats-large", type=int, default=5, help="repetitions when cars >= 100000")
    ap.add_argument("--partition", choices=["rows", "cars"], default="rows")
    ap.add_argument("--weak", action="store_true", help="weak scaling instead of strong scaling")
    ap.add_argument("--base-cars", type=int, default=12500, help="cars per process in --weak mode")
    ap.add_argument("--no-seq", action="store_true", help="skip the sequential runs")
    ap.add_argument("--quick", action="store_true", help="tiny test run")
    ap.add_argument("--out", default=None, help="CSV file (default: stage3_<name>.csv)")
    args = ap.parse_args()

    if args.quick:
        args.cars, args.steps, args.repeats, args.repeats_large = [1000, 5000], 100, 2, 2
    procs = args.procs or default_procs()
    out = args.out or f"stage3_{args.name.replace(' ', '_')}.csv"
    cpu, cores = S.cpu_info()
    mode = "weak" if args.weak else "strong"
    base = base_row(args, cpu, cores, mode, args.partition)
    print(f"{args.name} | {cpu} | {cores} logical cores | {platform.machine()} | {mode} scaling")
    print(f"procs={procs} steps={args.steps} partition={args.partition} -> {out}\n")

    if args.weak:
        sizes = [(args.base_cars * p, p) for p in procs]
    else:
        sizes = [(V, None) for V in args.cars]

    for V, only_p in sizes:
        grid = max(20, int((V ** 0.5) * 1.5))
        reps = args.repeats_large if V >= 100000 else args.repeats
        plist = [only_p] if only_p else procs
        print(f"=== cars={V} grid={grid}x{grid} steps={args.steps} repeats={reps} procs={plist}")
        # warm-up (not recorded)
        S.run_simulation(grid, min(V, 2000), 20)
        for P in plist:
            TP.run_parallel(grid, min(V, 2000), 20, min(P, grid), partition=args.partition)

        rows = []
        for r in range(1, reps + 1):
            if not args.no_seq and (not args.weak or only_p == procs[0]):
                rows.append(seq_row(base, V, grid, args.steps, r))
                print(f"  run {r}: sequential        {rows[-1]['compute_s']:8.3f} s")
            for P in plist:
                rows.append(par_row(base, V, grid, args.steps, P, r, args.partition))
                x = rows[-1]
                print(f"  run {r}: parallel p={P:<2}     {x['compute_s']:8.3f} s  "
                      f"(end-to-end {x['total_s']:.3f} s)  correct={x['correct']}")
            write_rows(out, rows)       # save after every repetition
            rows = []

    print(f"\nDone. Results saved to {out}  -> send this file to the group leader.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
