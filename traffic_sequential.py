#!/usr/bin/env python3
"""
ARTI 503 - Project Stage 1
Parallel Traffic Flow and Congestion Simulation for Smart Cities
SEQUENTIAL baseline (single thread, no parallel libraries).

Model
-----
* The city is a GRID x GRID torus of intersections/road cells.
* Every cell has a traffic signal (alternates between East-West / North-South green)
  and a capacity (max cars it can hold).
* Every car has a position (x, y), a direction (E/S/W/N) and its own pseudo-random
  state (LCG) -> cars are independent, which is good for later parallelisation.
* Each time step has 3 phases (timed separately to find the hotspot):
    1. update_signals   : loop over all cells (grid loop)
    2. move_vehicles    : loop over all cars  (vehicle loop, heaviest part)
    3. compute_density  : loop over all cells (congestion statistics)

Usage
-----
    python traffic_sequential.py                      # default benchmark (1000/5000/10000 cars)
    python traffic_sequential.py --cars 5000 --grid 100 --steps 500 --repeats 5
    python traffic_sequential.py --name Fatimah       # tag results with your name

Results are appended to results.csv so the team can merge them into one table.
"""

import argparse
import csv
import os
import platform
import statistics
import time

# ---------------------------------------------------------------- constants
DX = (1, 0, -1, 0)          # E, S, W, N
DY = (0, 1, 0, -1)
CAPACITY = 4                # max cars per cell
SIGNAL_PERIOD = 10          # steps per signal phase
LCG_A, LCG_C, LCG_M = 1103515245, 12345, 2 ** 31


# ---------------------------------------------------------------- setup
def init_city(grid, n_cars, seed=42):
    """Create cars and the occupancy grid (deterministic for a given seed)."""
    state = seed
    xs, ys, dirs, rng = [], [], [], []
    occupancy = [[0] * grid for _ in range(grid)]
    for i in range(n_cars):
        state = (LCG_A * state + LCG_C) % LCG_M
        x = state % grid
        state = (LCG_A * state + LCG_C) % LCG_M
        y = state % grid
        state = (LCG_A * state + LCG_C) % LCG_M
        d = state % 4
        # keep initial occupancy within capacity
        tries = 0
        while occupancy[y][x] >= CAPACITY and tries < grid * grid:
            x = (x + 1) % grid
            if x == 0:
                y = (y + 1) % grid
            tries += 1
        occupancy[y][x] += 1
        xs.append(x)
        ys.append(y)
        dirs.append(d)
        rng.append((seed + 7919 * (i + 1)) % LCG_M)   # per-car RNG state
    return xs, ys, dirs, rng, occupancy


# ---------------------------------------------------------------- phases
def update_signals(signals, grid, t):
    """Phase 1: nested loop over the grid. signal=0 -> E/W green, 1 -> N/S green."""
    phase = (t // SIGNAL_PERIOD) % 2
    for y in range(grid):
        row = signals[y]
        for x in range(grid):
            row[x] = (phase + x + y) % 2


def move_vehicles(xs, ys, dirs, rng, occupancy, signals, grid):
    """Phase 2: loop over all cars. Returns number of cars that moved."""
    moved = 0
    for i in range(len(xs)):
        x, y, d = xs[i], ys[i], dirs[i]

        # 'driver decision': 10% chance to turn at the intersection (branching)
        s = (LCG_A * rng[i] + LCG_C) % LCG_M
        rng[i] = s
        if (s >> 8) % 10 == 0:
            d = (d + 1 + (s >> 12) % 2 * 2) % 4      # turn left or right
            dirs[i] = d

        # traffic light: even directions (E/W) need signal 0, odd (N/S) need signal 1
        if signals[y][x] != (d % 2):
            continue

        nx = (x + DX[d]) % grid
        ny = (y + DY[d]) % grid

        # congestion check: target cell must have free capacity
        if occupancy[ny][nx] < CAPACITY:
            occupancy[y][x] -= 1
            occupancy[ny][nx] += 1
            xs[i], ys[i] = nx, ny
            moved += 1
    return moved


def compute_density(occupancy, grid):
    """Phase 3: nested loop over the grid -> congestion statistics."""
    total = 0
    congested = 0
    peak = 0
    for y in range(grid):
        row = occupancy[y]
        for x in range(grid):
            c = row[x]
            total += c
            if c >= CAPACITY:
                congested += 1
            if c > peak:
                peak = c
    return total / (grid * grid), congested, peak


# ---------------------------------------------------------------- driver
def run_simulation(grid, n_cars, steps, seed=42):
    """Run one full simulation; return (total_time, per-phase times, final stats)."""
    xs, ys, dirs, rng, occupancy = init_city(grid, n_cars, seed)
    signals = [[0] * grid for _ in range(grid)]
    t_sig = t_move = t_dens = 0.0
    total_moved = 0
    stats = (0.0, 0, 0)

    t_start = time.perf_counter()
    for t in range(steps):
        a = time.perf_counter()
        update_signals(signals, grid, t)
        b = time.perf_counter()
        total_moved += move_vehicles(xs, ys, dirs, rng, occupancy, signals, grid)
        c = time.perf_counter()
        stats = compute_density(occupancy, grid)
        d = time.perf_counter()
        t_sig += b - a
        t_move += c - b
        t_dens += d - c
    total = time.perf_counter() - t_start

    return total, (t_sig, t_move, t_dens), (total_moved, stats)


def cpu_info():
    """Best-effort CPU description (works on Windows / Linux / macOS)."""
    name = platform.processor() or platform.machine()
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        elif platform.system() == "Darwin":
            import subprocess
            name = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
    except Exception:
        pass
    return name, os.cpu_count()


def benchmark(grid, n_cars, steps, repeats, name):
    """Repeat the simulation and report mean / std / min of the total time."""
    # warm-up run (not counted) to stabilise caches / interpreter
    run_simulation(grid, n_cars, max(1, steps // 10))

    totals, sig, mov, den = [], [], [], []
    for r in range(repeats):
        total, (ts, tm, td), (moved, stats) = run_simulation(grid, n_cars, steps)
        totals.append(total)
        sig.append(ts)
        mov.append(tm)
        den.append(td)
        print(f"  run {r + 1}/{repeats}: {total:.3f} s")

    mean = statistics.mean(totals)
    std = statistics.stdev(totals) if repeats > 1 else 0.0
    cpu, cores = cpu_info()
    row = {
        "name": name, "cpu": cpu, "logical_cores": cores,
        "python": platform.python_version(), "os": platform.system(),
        "grid": grid, "cars": n_cars, "steps": steps, "repeats": repeats,
        "mean_s": round(mean, 4), "std_s": round(std, 4), "min_s": round(min(totals), 4),
        "signals_s": round(statistics.mean(sig), 4),
        "move_s": round(statistics.mean(mov), 4),
        "density_s": round(statistics.mean(den), 4),
        "move_pct": round(100 * statistics.mean(mov) / mean, 1),
    }
    return row


def main():
    p = argparse.ArgumentParser(description="Sequential traffic simulation benchmark")
    p.add_argument("--cars", type=int, nargs="*", default=[1000, 10000, 100000],
                   help="number of cars (one or more values)")
    p.add_argument("--grid", type=int, default=None,
                   help="grid side length (default: grows with cars, ~ sqrt(cars)*1.5)")
    p.add_argument("--steps", type=int, default=500, help="simulation time steps")
    p.add_argument("--repeats", type=int, default=5, help="repetitions per size")
    p.add_argument("--name", default="student", help="your name (for the results table)")
    p.add_argument("--out", default="results.csv", help="CSV file to append to")
    args = p.parse_args()

    rows = []
    for n in args.cars:
        grid = args.grid or max(20, int((n ** 0.5) * 1.5))
        print(f"\n[cars={n}, grid={grid}x{grid}, steps={args.steps}]")
        rows.append(benchmark(grid, n, args.steps, args.repeats, args.name))

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new_file:
            w.writeheader()
        w.writerows(rows)

    print("\n=== Summary ===")
    print(f"CPU: {rows[0]['cpu']} | logical cores: {rows[0]['logical_cores']}")
    print(f"{'cars':>7} {'grid':>5} {'mean(s)':>9} {'std':>7} {'signals':>8} "
          f"{'move':>8} {'density':>8} {'move%':>6}")
    for r in rows:
        print(f"{r['cars']:>7} {r['grid']:>5} {r['mean_s']:>9.3f} {r['std_s']:>7.3f} "
              f"{r['signals_s']:>8.3f} {r['move_s']:>8.3f} {r['density_s']:>8.3f} "
              f"{r['move_pct']:>5.1f}%")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
