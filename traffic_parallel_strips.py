#!/usr/bin/env python3
"""
ARTI 503 - Project Stage 3
Parallel Traffic Flow and Congestion Simulation for Smart Cities
PARALLEL version: domain decomposition into horizontal strips (Python multiprocessing).

Same model as traffic_sequential.py (it is imported, so the constants, init_city and
the driving rules are identical). All three phases are parallelised:

    update_signals  -> every worker updates only the rows of its own strip
    move_vehicles   -> every worker moves only the cars standing in its strip
    compute_density -> every worker computes partial statistics of its strip,
                       combined by a reduction at the end

Design (see README_stage3.md)
-----------------------------
* The N x N torus is cut into P horizontal strips. Worker p OWNS the rows of its strip,
  the occupancy / signal cells of those rows and the cars standing in them.
  Only the owner ever writes a cell  ->  no locks, no atomics, no data races.
* A car whose target cell is inside its own strip moves immediately (as in the sequential code).
* A car in a border row that wants to enter the neighbouring strip writes a request into an
  EXCHANGE BUFFER (shared memory mailbox) and stays where it is for now.
* Two barriers per time step:
      phase A  signals + interior moves + write requests          | barrier 1
      phase B  owner of the target cell checks capacity and        | barrier 2
               accepts / rejects every incoming request, writes the reply
      phase C  sender reads the replies (accepted -> car leaves), density statistics
  A rejected car simply stays (same rule as "target cell full" in the sequential code).
* The owner of a cell always makes the capacity decision on the real occupancy, so a
  cell can never exceed CAPACITY and no ghost-row copy is needed in shared memory.
* The order in which requests are handled is fixed -> a run is DETERMINISTIC for a given
  number of processes (unlike the lock version of Assignment 2). It can differ from the
  sequential run near strip borders, so correctness is checked with invariants.

Usage
-----
    python traffic_parallel_strips.py --verify                  # correctness tests (quick)
    python traffic_parallel_strips.py --cars 10000 --steps 100 --procs 1 2 4
"""
import argparse
import multiprocessing as mp
import time

from traffic_sequential import (DX, DY, CAPACITY, SIGNAL_PERIOD, LCG_A, LCG_C, LCG_M,
                                init_city)

perf = time.perf_counter

# fields of the per-worker result record (RawArray of doubles)
F_MOVED, F_TOTAL, F_CONG, F_PEAK, F_NLOC, F_TSTART, F_TEND, F_SIG, F_MOVE, F_WAIT1, \
    F_EXCH, F_WAIT2, F_APPLY, F_DENS, F_MISPLACED = range(15)
NF = 15


# ----------------------------------------------------------------------------- partitioning
def make_strips(grid, P, ys0=None, mode="rows"):
    """Return P+1 row boundaries. mode='rows': equal rows; mode='cars': equal initial cars."""
    if mode == "cars" and ys0 is not None and P > 1:
        per_row = [0] * grid
        for y in ys0:
            per_row[y] += 1
        total, acc, bounds, k = len(ys0), 0, [0], 1
        for y in range(grid):
            acc += per_row[y]
            if k < P and acc >= k * total / P:
                bounds.append(y + 1)
                k += 1
        while len(bounds) < P:
            bounds.append(grid)
        bounds.append(grid)
    else:
        bounds = [round(i * grid / P) for i in range(P + 1)]
    # every strip needs at least one row
    for i in range(1, P + 1):
        bounds[i] = max(bounds[i], bounds[i - 1] + 1)
    for i in range(P - 1, 0, -1):
        bounds[i] = min(bounds[i], bounds[i + 1] - 1)
    bounds[0], bounds[P] = 0, grid
    return bounds


# ----------------------------------------------------------------------------- worker
def worker(pid, P, grid, steps, r0, r1, init, boxes, reps, nreq, res, fin_x, fin_y,
           occ_final, barrier):
    try:
        _worker(pid, P, grid, steps, r0, r1, init, boxes, reps, nreq, res, fin_x, fin_y,
                occ_final, barrier)
    except BaseException:
        barrier.abort()            # do not leave the other workers waiting forever
        raise


def _worker(pid, P, grid, steps, r0, r1, init, boxes, reps, nreq, res, fin_x, fin_y,
            occ_final, barrier):
    ids, xs, ys, dirs, rng = init              # private lists of the cars of this strip

    # private occupancy / signal rows: only the rows of this strip are allocated
    occ = [None] * grid
    signals = [None] * grid
    for y in range(r0, r1):
        occ[y] = [0] * grid
        signals[y] = [0] * grid
    for i in range(len(xs)):
        occ[ys[i]][xs[i]] += 1

    north = (pid - 1) % P                      # neighbour strips (torus)
    south = (pid + 1) % P
    my_box = (boxes[pid * 2], boxes[pid * 2 + 1])     # [0] -> north, [1] -> south
    my_rep = (reps[pid * 2], reps[pid * 2 + 1])
    # what I read: north neighbour's south-going box, south neighbour's north-going box
    in_boxes = ((boxes[north * 2 + 1], reps[north * 2 + 1], north * 2 + 1),
                (boxes[south * 2], reps[south * 2], south * 2))

    moved = 0
    total = congested = peak = 0
    t_sig = t_move = t_w1 = t_exch = t_w2 = t_apply = t_dens = 0.0

    barrier.wait()                              # common start
    t_start = perf()
    for t in range(steps):
        # ---------------- phase 1: signals (own rows) ----------------
        a = perf()
        phase = (t // SIGNAL_PERIOD) % 2
        for y in range(r0, r1):
            row = signals[y]
            for x in range(grid):
                row[x] = (phase + x + y) % 2
        b = perf()

        # ---------------- phase 2a: move cars (own strip) ----------------
        req_n = [0, 0]
        out_idx = ([], [])
        for i in range(len(xs)):
            x, y, d = xs[i], ys[i], dirs[i]

            s = (LCG_A * rng[i] + LCG_C) % LCG_M
            rng[i] = s
            if (s >> 8) % 10 == 0:
                d = (d + 1 + (s >> 12) % 2 * 2) % 4
                dirs[i] = d

            if signals[y][x] != (d % 2):
                continue

            nx = (x + DX[d]) % grid
            ny = (y + DY[d]) % grid

            if r0 <= ny < r1:                              # target inside my strip
                if occ[ny][nx] < CAPACITY:
                    occ[y][x] -= 1
                    occ[ny][nx] += 1
                    xs[i], ys[i] = nx, ny
                    moved += 1
            else:                                          # target in a neighbour strip
                k = 0 if d == 3 else 1                     # 3 = North, 1 = South
                box = my_box[k]
                j = req_n[k]
                base = 5 * j
                box[base] = ids[i]
                box[base + 1] = x
                box[base + 2] = y
                box[base + 3] = d
                box[base + 4] = s
                out_idx[k].append(i)
                req_n[k] = j + 1
        nreq[pid * 2] = req_n[0]
        nreq[pid * 2 + 1] = req_n[1]
        c = perf()
        barrier.wait()                                     # barrier 1: all requests written
        d_ = perf()

        # ---------------- phase 2b: handle incoming requests (owner decides) --------------
        for box, rep, idx in in_boxes:
            for j in range(nreq[idx]):
                base = 5 * j
                cid, x, y, d, s = box[base], box[base + 1], box[base + 2], box[base + 3], box[base + 4]
                nx = (x + DX[d]) % grid
                ny = (y + DY[d]) % grid
                if occ[ny][nx] < CAPACITY:
                    occ[ny][nx] += 1
                    ids.append(cid)
                    xs.append(nx)
                    ys.append(ny)
                    dirs.append(d)
                    rng.append(s)
                    rep[j] = 1
                else:
                    rep[j] = 0
        e = perf()
        barrier.wait()                                     # barrier 2: all replies written
        f = perf()

        # ---------------- phase 2c: apply replies (accepted cars leave my strip) ----------
        dep = []
        for k in (0, 1):
            rep = my_rep[k]
            for j, i in enumerate(out_idx[k]):
                if rep[j]:
                    occ[ys[i]][xs[i]] -= 1                 # still the OLD position
                    moved += 1
                    dep.append(i)
        if dep:
            dep.sort(reverse=True)                         # swap-remove, largest index first
            for i in dep:
                last = len(xs) - 1
                if i != last:
                    ids[i], xs[i], ys[i], dirs[i], rng[i] = (
                        ids[last], xs[last], ys[last], dirs[last], rng[last])
                ids.pop(); xs.pop(); ys.pop(); dirs.pop(); rng.pop()
        g = perf()

        # ---------------- phase 3: density statistics (own rows) ----------------
        total = 0
        congested = 0
        peak = 0
        for y in range(r0, r1):
            row = occ[y]
            for x in range(grid):
                cc = row[x]
                total += cc
                if cc >= CAPACITY:
                    congested += 1
                if cc > peak:
                    peak = cc
        h = perf()

        t_sig += b - a
        t_move += c - b
        t_w1 += d_ - c
        t_exch += e - d_
        t_w2 += f - e
        t_apply += g - f
        t_dens += h - g
    t_end = perf()

    # ---------------- publish results (reduction is done by the parent) ----------------
    base = pid * NF
    res[base + F_MOVED] = moved
    res[base + F_TOTAL] = total
    res[base + F_CONG] = congested
    res[base + F_PEAK] = peak
    res[base + F_NLOC] = len(xs)
    res[base + F_TSTART] = t_start
    res[base + F_TEND] = t_end
    res[base + F_SIG] = t_sig
    res[base + F_MOVE] = t_move
    res[base + F_WAIT1] = t_w1
    res[base + F_EXCH] = t_exch
    res[base + F_WAIT2] = t_w2
    res[base + F_APPLY] = t_apply
    res[base + F_DENS] = t_dens
    res[base + F_MISPLACED] = sum(1 for y in ys if not (r0 <= y < r1))
    for k in range(len(ids)):
        fin_x[ids[k]] = xs[k]
        fin_y[ids[k]] = ys[k]
    for y in range(r0, r1):
        row = occ[y]
        for x in range(grid):
            occ_final[y * grid + x] = row[x]


# ----------------------------------------------------------------------------- driver
def run_parallel(grid, n_cars, steps, P, seed=42, partition="rows", keep_positions=False):
    """Run one parallel simulation with P processes. Returns a dict of results and checks."""
    if P > grid:
        raise ValueError("more processes than grid rows")
    xs0, ys0, dirs0, rng0, _ = init_city(grid, n_cars, seed)     # same start as sequential
    bounds = make_strips(grid, P, ys0, partition)

    # split the cars by strip (car ids keep the sequential order inside each strip)
    owner = [0] * grid
    for p in range(P):
        for y in range(bounds[p], bounds[p + 1]):
            owner[y] = p
    init = [([], [], [], [], []) for _ in range(P)]
    for i in range(n_cars):
        ids, xs, ys, dirs, rng = init[owner[ys0[i]]]
        ids.append(i); xs.append(xs0[i]); ys.append(ys0[i]); dirs.append(dirs0[i]); rng.append(rng0[i])

    cap = CAPACITY * grid + 4                                   # max requests per mailbox
    boxes = [mp.RawArray("q", cap * 5) for _ in range(P * 2)]
    reps = [mp.RawArray("b", cap) for _ in range(P * 2)]
    nreq = mp.RawArray("i", P * 2)
    res = mp.RawArray("d", P * NF)
    fin_x = mp.RawArray("i", [-1] * n_cars)
    fin_y = mp.RawArray("i", [-1] * n_cars)
    occ_final = mp.RawArray("i", grid * grid)
    barrier = mp.Barrier(P)

    procs = [mp.Process(target=worker, args=(
        p, P, grid, steps, bounds[p], bounds[p + 1], init[p], boxes, reps, nreq, res,
        fin_x, fin_y, occ_final, barrier)) for p in range(P)]

    t0 = perf()
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    total_s = perf() - t0
    if any(pr.exitcode != 0 for pr in procs):
        raise RuntimeError("a worker process failed: " + str([pr.exitcode for pr in procs]))

    R = [list(res[p * NF:(p + 1) * NF]) for p in range(P)]
    compute_s = max(r[F_TEND] for r in R) - min(r[F_TSTART] for r in R)
    moved = int(sum(r[F_MOVED] for r in R))
    total = int(sum(r[F_TOTAL] for r in R))
    congested = int(sum(r[F_CONG] for r in R))
    peak = int(max(r[F_PEAK] for r in R))
    stats = (total / (grid * grid), congested, peak)            # same form as compute_density

    # ------------------------------ correctness checks (all must be 0) ------------------
    fx, fy = list(fin_x), list(fin_y)
    missing = sum(1 for v in fx if v < 0)
    duplicated = max(0, int(sum(r[F_NLOC] for r in R)) - n_cars)
    true_occ = [0] * (grid * grid)
    for i in range(n_cars):
        if fx[i] >= 0:
            true_occ[fy[i] * grid + fx[i]] += 1
    of = list(occ_final)
    wrong_cells = sum(1 for a, b in zip(of, true_occ) if a != b)
    over_cap = sum(1 for c in of if c > CAPACITY)
    count_err = sum(of) - n_cars
    misplaced = int(sum(r[F_MISPLACED] for r in R))
    stats_ok = (stats == (sum(of) / (grid * grid), sum(1 for c in of if c >= CAPACITY), max(of)))
    checks = {"missing": missing, "duplicated": duplicated, "wrong_cells": wrong_cells,
              "over_capacity": over_cap, "count_error": count_err, "misplaced": misplaced,
              "stats_mismatch": 0 if stats_ok else 1}

    def avg(f):
        return sum(r[f] for r in R) / P

    out = {
        "procs": P, "grid": grid, "cars": n_cars, "steps": steps,
        "compute_s": compute_s, "total_s": total_s,
        "moved": moved, "stats": stats, "checks": checks,
        "correct": all(v == 0 for v in checks.values()),
        "phase_sig": avg(F_SIG), "phase_move": avg(F_MOVE), "phase_wait1": avg(F_WAIT1),
        "phase_exch": avg(F_EXCH), "phase_wait2": avg(F_WAIT2), "phase_apply": avg(F_APPLY),
        "phase_dens": avg(F_DENS),
        "imbalance": (max(r[F_MOVE] for r in R) / avg(F_MOVE)) if avg(F_MOVE) > 0 else 1.0,
        "strip_rows": [bounds[p + 1] - bounds[p] for p in range(P)],
    }
    if keep_positions:
        out["xs"], out["ys"] = fx, fy
    return out


# ----------------------------------------------------------------------------- self test
def verify(cars=3000, steps=80, procs=(1, 2, 3, 4, 8), partition="rows"):
    """Correctness tests:
       1) P=1 must reproduce the sequential program EXACTLY (moves, statistics, positions)
       2) every P: all invariants hold (no lost / duplicated car, no cell over capacity ...)
       3) every P: two runs give identical results (the strip version is deterministic)"""
    import traffic_sequential as S
    grid = max(20, int((cars ** 0.5) * 1.5))
    xs, ys, dirs, rng, occ = S.init_city(grid, cars, 42)
    signals = [[0] * grid for _ in range(grid)]
    moved_seq, stats_seq = 0, None
    for t in range(steps):
        S.update_signals(signals, grid, t)
        moved_seq += S.move_vehicles(xs, ys, dirs, rng, occ, signals, grid)
        stats_seq = S.compute_density(occ, grid)
    print(f"sequential reference: cars={cars} grid={grid} steps={steps} "
          f"moves={moved_seq} stats={stats_seq}")

    ok_all = True
    for P in procs:
        if P > grid:
            continue
        r1 = run_parallel(grid, cars, steps, P, partition=partition, keep_positions=True)
        r2 = run_parallel(grid, cars, steps, P, partition=partition)
        det = (r1["moved"], r1["stats"]) == (r2["moved"], r2["stats"])
        msg = f"P={P:<2} invariants={'OK ' if r1['correct'] else 'FAIL'} deterministic={'OK ' if det else 'FAIL'}"
        ok = r1["correct"] and det
        if P == 1:
            same = (r1["moved"] == moved_seq and r1["stats"] == stats_seq
                    and r1["xs"] == xs and r1["ys"] == ys)
            msg += f" identical-to-sequential={'OK ' if same else 'FAIL'}"
            ok = ok and same
        else:
            diff = 100.0 * (r1["moved"] - moved_seq) / moved_seq
            msg += f" moves={r1['moved']} ({diff:+.2f}% vs sequential) stats={r1['stats']}"
        if not r1["correct"]:
            msg += f"  checks={r1['checks']}"
        print(msg)
        ok_all = ok_all and ok
    print("ALL TESTS PASSED" if ok_all else "SOME TESTS FAILED")
    return ok_all


def main():
    ap = argparse.ArgumentParser(description="Parallel (strip decomposition) traffic simulation")
    ap.add_argument("--verify", action="store_true", help="run the correctness tests and exit")
    ap.add_argument("--cars", type=int, default=10000)
    ap.add_argument("--grid", type=int, default=None)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--procs", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--partition", choices=["rows", "cars"], default="rows")
    a = ap.parse_args()
    if a.verify:
        raise SystemExit(0 if verify(partition=a.partition) else 1)
    grid = a.grid or max(20, int((a.cars ** 0.5) * 1.5))
    for P in a.procs:
        r = run_parallel(grid, a.cars, a.steps, P, partition=a.partition)
        print(f"P={P:<2} compute={r['compute_s']:.3f}s total={r['total_s']:.3f}s moves={r['moved']} "
              f"stats={r['stats']} correct={r['correct']} imbalance={r['imbalance']:.2f}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
