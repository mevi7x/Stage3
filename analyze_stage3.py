#!/usr/bin/env python3
"""
ARTI 503 - Project Stage 3 - analysis of the benchmark CSV files

    python analyze_stage3.py stage3_*.csv            # all laptops together
    python analyze_stage3.py stage3_Sara.csv --out report_sara

Creates (in --out folder, default 'stage3_report'):
    summary_strong.csv / summary_weak.csv   numbers for the tables of the paper
    tables.md                               the same tables in Markdown (copy into Word)
    fig_speedup.png, fig_efficiency.png     strong scaling per input size
    fig_time_vs_cars.png                    scalability across input sizes
    fig_phases.png                          where the time goes (compute vs. waiting)
    fig_weak.png                            weak scaling (only if weak data exist)

Definitions (all use the SEQUENTIAL Stage 1 program as T_seq, never the 1-process parallel run)
    speed-up   S(p) = T_seq / T_par(p)            efficiency  E(p) = S(p) / p
    Karp-Flatt e(p) = (1/S - 1/p) / (1 - 1/p)     (p > 1)
    weak-scaling efficiency  E_w(p) = T_par(p=1, base cars) / T_par(p, p*base cars)
The median and the minimum of the repetitions are both reported (Stage 2 plan, Hoefler & Belli).
"""
import argparse
import csv
import glob
import os
import statistics
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:          # tables still work without matplotlib (figures are skipped)
    plt = None

NUM = ["cars", "grid", "steps", "procs", "run", "compute_s", "total_s", "logical_cores",
       "t_signals", "t_move", "t_wait1", "t_exchange", "t_wait2", "t_apply", "t_density",
       "imbalance"]


def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    r[k] = float(r[k]) if r.get(k) not in (None, "") else None
                r["cars"], r["procs"] = int(r["cars"]), int(r["procs"])
                r["correct"] = str(r["correct"]).lower() == "true"
                rows.append(r)
    return rows


def label(r):
    return f"{r['name']} ({r['arch']}, {int(r['logical_cores'])} thr)"


def ms(vals):
    return statistics.median(vals), min(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def strong_summary(rows):
    g = defaultdict(list)
    for r in rows:
        if r["mode"] == "strong":
            g[(label(r), r["cars"])].append(r)
    out = []
    for (lab, V), rs in sorted(g.items()):
        seq = [r["compute_s"] for r in rs if r["version"] == "sequential"]
        if not seq:
            continue
        ts_med, ts_min, ts_sd = ms(seq)
        byp = defaultdict(list)
        for r in rs:
            if r["version"] == "parallel":
                byp[r["procs"]].append(r)
        for p, pr in sorted(byp.items()):
            t = [r["compute_s"] for r in pr]
            e2e = [r["total_s"] for r in pr]
            tmed, tmin, tsd = ms(t)
            S_med, S_min = ts_med / tmed, ts_min / tmin
            row = {"machine": lab, "cars": V, "procs": p, "runs": len(t),
                   "T_seq_med": ts_med, "T_seq_min": ts_min, "T_par_med": tmed, "T_par_min": tmin,
                   "T_par_sd": tsd, "speedup_med": S_med, "speedup_min": S_min,
                   "efficiency_med": S_med / p, "efficiency_min": S_min / p,
                   "karp_flatt": ((1 / S_med - 1 / p) / (1 - 1 / p)) if p > 1 else None,
                   "speedup_end2end": ts_med / statistics.median(e2e),
                   "all_correct": all(r["correct"] for r in pr)}
            for k in ("t_signals", "t_move", "t_wait1", "t_exchange", "t_wait2", "t_apply", "t_density",
                      "imbalance"):
                vals = [r[k] for r in pr if r[k] is not None]
                row[k] = statistics.median(vals) if vals else None
            out.append(row)
    return out


def weak_summary(rows):
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["mode"] == "weak" and r["version"] == "parallel":
            g[label(r)][r["procs"]].append(r)
    out = []
    for lab, byp in sorted(g.items()):
        if 1 not in byp:
            continue
        t1 = statistics.median(r["compute_s"] for r in byp[1])
        base = byp[1][0]["cars"]
        for p, pr in sorted(byp.items()):
            tp = statistics.median(r["compute_s"] for r in pr)
            out.append({"machine": lab, "procs": p, "cars": pr[0]["cars"], "cars_per_proc": base,
                        "T_par_med": tp, "weak_efficiency": t1 / tp, "scaled_speedup": p * t1 / tp,
                        "all_correct": all(r["correct"] for r in pr)})
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def markdown(strong, weak):
    L = []
    for lab in sorted({r["machine"] for r in strong}):
        for V in sorted({r["cars"] for r in strong if r["machine"] == lab}):
            rs = [r for r in strong if r["machine"] == lab and r["cars"] == V]
            L += [f"### {lab} - {V:,} cars (T_seq median {rs[0]['T_seq_med']:.3f} s, "
                  f"min {rs[0]['T_seq_min']:.3f} s)", "",
                  "| p | T_par median (s) | T_par min (s) | Speed-up (median) | Speed-up (min) | "
                  "Efficiency | Karp-Flatt e | Speed-up incl. start-up | Correct |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in rs:
                L.append(f"| {r['procs']} | {r['T_par_med']:.3f} | {r['T_par_min']:.3f} | "
                         f"{r['speedup_med']:.2f} | {r['speedup_min']:.2f} | {r['efficiency_med']:.2f} | "
                         f"{f3(r['karp_flatt'])} | {r['speedup_end2end']:.2f} | "
                         f"{'yes' if r['all_correct'] else 'NO'} |")
            L.append("")
    if weak:
        L += ["### Weak scaling", "", "| machine | p | cars | T_par median (s) | Weak efficiency | "
              "Scaled speed-up | Correct |", "|---|---|---|---|---|---|---|"]
        for r in weak:
            L.append(f"| {r['machine']} | {r['procs']} | {r['cars']:,} | {r['T_par_med']:.3f} | "
                     f"{r['weak_efficiency']:.2f} | {r['scaled_speedup']:.2f} | "
                     f"{'yes' if r['all_correct'] else 'NO'} |")
    return "\n".join(L)


def fig_scaling(strong, key, ylabel, fname, ideal):
    sizes = sorted({r["cars"] for r in strong})
    if not sizes:
        return
    fig, axs = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4), squeeze=False)
    for ax, V in zip(axs[0], sizes):
        for lab in sorted({r["machine"] for r in strong}):
            rs = [r for r in strong if r["machine"] == lab and r["cars"] == V]
            if rs:
                ax.plot([r["procs"] for r in rs], [r[key] for r in rs], marker="o", label=lab)
        ps = sorted({r["procs"] for r in strong if r["cars"] == V})
        ax.plot(ps, [ideal(p) for p in ps], "k:", label="ideal")
        ax.set_title(f"{V:,} cars")
        ax.set_xlabel("processes p")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ps)
        ax.set_xticklabels(ps)
        ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_time_vs_cars(strong, fname):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, lab in enumerate(sorted({r["machine"] for r in strong})):
        rs = [r for r in strong if r["machine"] == lab]
        cars = sorted({r["cars"] for r in rs})
        col = f"C{i}"
        ax.plot(cars, [next(r["T_seq_med"] for r in rs if r["cars"] == V) for V in cars], "o--",
                color=col, label=f"{lab} sequential")
        pm = max(r["procs"] for r in rs)
        pts = [(r["cars"], r["T_par_med"]) for r in rs if r["procs"] == pm]
        ax.plot(*zip(*sorted(pts)), "s-", color=col, label=f"{lab} parallel p={pm}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of cars V")
    ax.set_ylabel("execution time (s)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_phases(strong, fname):
    labs = sorted({r["machine"] for r in strong})
    V = max(r["cars"] for r in strong)
    fig, axs = plt.subplots(1, len(labs), figsize=(5 * len(labs), 4), squeeze=False)
    parts = [("t_signals", "signals"), ("t_move", "move cars"), ("t_exchange", "border exchange"),
             ("t_apply", "apply replies"), ("t_density", "density"),
             ("t_wait1", "wait barrier 1"), ("t_wait2", "wait barrier 2")]
    for ax, lab in zip(axs[0], labs):
        rs = sorted([r for r in strong if r["machine"] == lab and r["cars"] == V], key=lambda r: r["procs"])
        bottom = [0.0] * len(rs)
        for k, name in parts:
            vals = [(r[k] or 0.0) for r in rs]
            ax.bar([str(r["procs"]) for r in rs], vals, bottom=bottom, label=name)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_title(f"{lab}\n{V:,} cars: time per worker (mean)", fontsize=8)
        ax.set_xlabel("processes p")
        ax.set_ylabel("seconds")
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def fig_weak(weak, fname):
    fig, ax = plt.subplots(figsize=(6, 4))
    for lab in sorted({r["machine"] for r in weak}):
        rs = [r for r in weak if r["machine"] == lab]
        ax.plot([r["procs"] for r in rs], [r["weak_efficiency"] for r in rs], "o-", label=lab)
    ax.axhline(1.0, color="k", ls=":")
    ax.set_xlabel("processes p (work per process constant)")
    ax.set_ylabel("weak-scaling efficiency")
    ax.set_xscale("log", base=2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="stage3_report")
    a = ap.parse_args()
    paths = [p for pat in a.files for p in glob.glob(pat)]
    rows = load(paths)
    os.makedirs(a.out, exist_ok=True)
    strong, weak = strong_summary(rows), weak_summary(rows)
    write_csv(os.path.join(a.out, "summary_strong.csv"), strong)
    write_csv(os.path.join(a.out, "summary_weak.csv"), weak)
    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write(markdown(strong, weak))
    if plt is None:
        print("matplotlib is not installed: writing the tables only (no figures)")
    if strong and plt:
        fig_scaling(strong, "speedup_med", "speed-up S(p)", os.path.join(a.out, "fig_speedup.png"), lambda p: p)
        fig_scaling(strong, "efficiency_med", "efficiency E(p)", os.path.join(a.out, "fig_efficiency.png"),
                    lambda p: 1.0)
        fig_time_vs_cars(strong, os.path.join(a.out, "fig_time_vs_cars.png"))
        fig_phases(strong, os.path.join(a.out, "fig_phases.png"))
    if weak and plt:
        fig_weak(weak, os.path.join(a.out, "fig_weak.png"))
    bad = [r for r in rows if r["version"] == "parallel" and not r["correct"]]
    print(f"{len(rows)} rows from {len(paths)} file(s); machines: {sorted({label(r) for r in rows})}")
    print(f"runs that violated an invariant: {len(bad)}")
    print(f"written to {a.out}/")
    print(markdown(strong, weak)[:3000])


if __name__ == "__main__":
    main()