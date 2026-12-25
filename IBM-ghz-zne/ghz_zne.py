#!/usr/bin/env python3
"""Noise profiling of a GHZ state and zero-noise extrapolation (ZNE) on IBM Quantum hardware.

Install:
    pip install "qiskit>=2.0" qiskit-ibm-runtime qiskit-aer numpy

Developed with qiskit 2.6.3, qiskit-ibm-runtime 0.53.0, qiskit-aer 0.18.4.

API note: since qiskit-ibm-runtime 0.50 some primitives are implemented client-side,
so older tutorials (option fields, job.inputs, etc.) may not match.

Credentials: a JSON file with an "apikey" (or "token") field, by default
"Desktop/IBM API-key/apikey.json" in your home folder, or pass --credentials PATH.
Never commit that file to a repository.

Examples:
    python ghz_zne.py --dry-run
    python ghz_zne.py --qubits 3 4 5 --shots 4096
    python ghz_zne.py --resume results/20261225-120000_ibm_xyz    (submits no new job)

What is measured (n qubits, at every noise scale):
    population  P = P(00..0) + P(11..1)
    x_parity    <X...X>, ideally +1 (Z parity is 0 for odd n, so it is not useful)
    coherence   C, from parities in n rotated bases
    fidelity    F = (P + C) / 2 ; F > 0.5 certifies genuine n-qubit entanglement
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

TWO_QUBIT_SELF_INVERSE = {"cz", "cx", "ecr"}
METRICS = ("population", "x_parity", "coherence", "fidelity")
SEED = 1234


# ---------------------------------------------------------------- files, account

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def find_credentials(explicit: str | None) -> Path:
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        home = Path.home()
        roots = [home / "Desktop", home / "OneDrive" / "Desktop", home / "OneDrive" / "Asztal"]
        candidates = [r / "IBM API-key" / "apikey.json" for r in roots]
    for path in candidates:
        if path.is_file():
            return path
    sys.exit("Credentials file not found. Searched:\n  "
             + "\n  ".join(map(str, candidates))
             + "\nPass it like this: --credentials \"C:\\...\\apikey.json\"")


def connect(args):
    """Reads the key from JSON; never prints or stores it (no save_account)."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    path = find_credentials(args.credentials)
    data = load_json(path)
    token = data.get("apikey") or data.get("token")
    if not token:
        sys.exit(f"No 'apikey' (or 'token') field in {path}.")
    kwargs = {"channel": "ibm_quantum_platform", "token": token, "plans_preference": ["open"]}
    instance = args.instance or data.get("instance")
    if instance:
        kwargs["instance"] = instance
    return QiskitRuntimeService(**kwargs)


# ---------------------------------------------------------------- circuits

def ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def fold(body: QuantumCircuit, scale: int) -> QuantumCircuit:
    """Local folding: each two-qubit G becomes G^scale (odd scale, G*G = I).

    Runs AFTER transpilation with no further optimization, so the gates are kept.
    """
    out = body.copy_empty_like()
    for inst in body.data:
        out.append(inst.operation, inst.qubits, inst.clbits)
        if len(inst.qubits) == 2 and inst.operation.name != "barrier":
            if inst.operation.name not in TWO_QUBIT_SELF_INVERSE:
                raise RuntimeError(f"Cannot fold two-qubit gate: {inst.operation.name}")
            for _ in range(scale - 1):
                out.barrier(*inst.qubits)
                out.append(inst.operation, inst.qubits)
    return out


def add_measure(qc: QuantumCircuit, phys: list[int]) -> None:
    creg = ClassicalRegister(len(phys), "c")
    qc.add_register(creg)
    for i, q in enumerate(phys):
        qc.measure(q, creg[i])


def build_circuits(pass_manager, qubit_counts, scales):
    """ISA circuits and their metadata. Order is shuffled to spread out device drift."""
    items = []
    for n in qubit_counts:
        body = pass_manager.run(ghz(n))
        phys = (body.layout.final_index_layout() if body.layout else list(range(n)))
        two_q = sum(1 for i in body.data if len(i.qubits) == 2 and i.operation.name != "barrier")
        for scale in scales:
            folded = fold(body, scale)
            meta = {"n": n, "scale": scale, "phys": phys, "two_qubit_gates": two_q * scale}

            z = folded.copy()
            add_measure(z, phys)
            items.append((z, {**meta, "kind": "z", "k": None}))

            # M_k = (cos(t) X + sin(t) Y)^(x n), t = k*pi/n ; k = 0 is the X parity
            for k in range(n):
                c = folded.copy()
                for q in phys:
                    c.rz(-k * math.pi / n, q)
                    c.rz(math.pi / 2, q)  # H = rz(pi/2) sx rz(pi/2)
                    c.sx(q)
                    c.rz(math.pi / 2, q)
                add_measure(c, phys)
                items.append((c, {**meta, "kind": "par", "k": k}))

        # readout error calibration on the same physical qubits
        # all 2^n basis states: also captures correlated / state-dependent readout errors
        for state in range(2 ** n):
            cal = body.copy_empty_like()
            for i, q in enumerate(phys):
                if (state >> i) & 1:
                    cal.x(q)
            add_measure(cal, phys)
            items.append((cal, {"n": n, "scale": None, "phys": phys, "kind": "cal", "k": state}))

    random.Random(SEED).shuffle(items)
    circuits = [c for c, _ in items]
    metas = [m for _, m in items]
    return circuits, metas


# ---------------------------------------------------------------- analysis

def to_vector(counts: dict, n: int) -> np.ndarray:
    vec = np.zeros(2 ** n)
    for bits, c in counts.items():
        vec[int(bits.replace(" ", ""), 2)] += c
    return vec / vec.sum()


def readout_inverses(cal0: np.ndarray, cal1: np.ndarray, n: int):
    """Inverses of the per-qubit (tensored) readout confusion matrices."""
    idx = np.arange(2 ** n)
    inverses = []
    for i in range(n):
        ones = ((idx >> i) & 1) == 1
        e10 = cal0[ones].sum()   # prepared 0, read 1
        e01 = cal1[~ones].sum()  # prepared 1, read 0
        if e10 + e01 >= 0.9:
            return None  # unusable calibration
        inverses.append(np.linalg.inv(np.array([[1 - e10, e01], [e10, 1 - e01]])))
    return inverses


def apply_readout(vec: np.ndarray, inverses) -> np.ndarray:
    n = len(inverses)
    t = vec.reshape((2,) * n)
    for i, inv in enumerate(inverses):
        axis = n - 1 - i  # classical bit 0 is the rightmost one
        t = np.moveaxis(np.tensordot(inv, t, axes=([1], [axis])), 0, axis)
    return t.reshape(-1)


def evaluate(counts_list, metas, mitigate: bool) -> dict:
    """{(n, scale): {metric: value}}"""
    vecs = {(m["n"], m["scale"], m["kind"], m["k"]): to_vector(c, m["n"])
            for c, m in zip(counts_list, metas)}
    result = {}
    for n in sorted({m["n"] for m in metas}):
        inv, full = None, None
        if mitigate and (n, None, "cal", 0) in vecs:
            full = np.linalg.pinv(np.column_stack([vecs[n, None, "cal", j] for j in range(2 ** n)]))
        elif mitigate:  # older runs have only the all-0 / all-1 calibration
            inv = readout_inverses(vecs[n, None, "cal0", None], vecs[n, None, "cal1", None], n)
        if full is not None:
            fix = lambda v: full @ v
        else:
            fix = (lambda v: apply_readout(v, inv)) if inv else (lambda v: v)
        sign = np.array([(-1) ** bin(i).count("1") for i in range(2 ** n)])
        for s in sorted({m["scale"] for m in metas if m["n"] == n and m["scale"]}):
            z = fix(vecs[n, s, "z", None])
            par = [float(sign @ fix(vecs[n, s, "par", k])) for k in range(n)]
            pop = float(z[0] + z[-1])
            coh = sum((-1) ** k * v for k, v in enumerate(par)) / n
            result[n, s] = {"population": pop, "x_parity": par[0],
                            "coherence": coh, "fidelity": (pop + coh) / 2}
    return result


def noise_floor(metric: str, n: int) -> float:
    """Value for the fully depolarized state (asymptote of the exponential fit)."""
    return {"population": 2 / 2 ** n, "fidelity": 1 / 2 ** n}.get(metric, 0.0)


def extrapolate(x, y, floor):
    x, y = np.array(x, float), np.array(y, float)
    linear = float(np.polyfit(x, y, 1)[1])
    z = y - floor
    exponential = None
    if np.all(z > 0.02):  # an exponential fit is meaningless near the noise floor
        _, log_a = np.polyfit(x, np.log(z), 1, w=z)
        exponential = float(floor + np.exp(log_a))
    return linear, exponential


def summarize(counts_list, metas):
    raw = evaluate(counts_list, metas, mitigate=False)
    mit = evaluate(counts_list, metas, mitigate=True)
    rows = []
    for n in sorted({n for n, _ in raw}):
        scales = sorted(s for m, s in raw if m == n)
        for metric in METRICS:
            row = {"n": n, "metric": metric,
                   "raw": raw[n, scales[0]][metric],
                   "readout_corr": mit[n, scales[0]][metric],
                   "zne_linear": None, "zne_exp": None}
            if len(scales) > 1:
                row["zne_linear"], row["zne_exp"] = extrapolate(
                    scales, [mit[n, s][metric] for s in scales], noise_floor(metric, n))
            rows.append(row)
    return raw, mit, rows


def bootstrap(counts_list, metas, reps=200):
    """Statistical error (1 sigma) by bootstrap resampling; does not include drift."""
    rng = np.random.default_rng(SEED)
    samples: dict = {}
    for _ in range(reps):
        fake = []
        for counts in counts_list:
            keys = list(counts)
            freq = np.array([counts[k] for k in keys], float)
            draw = rng.multinomial(int(freq.sum()), freq / freq.sum())
            fake.append(dict(zip(keys, draw.tolist())))
        for row in summarize(fake, metas)[2]:
            for col in ("raw", "readout_corr", "zne_linear", "zne_exp"):
                if row[col] is not None:
                    samples.setdefault((row["n"], row["metric"], col), []).append(row[col])
    return {k: float(np.std(v)) for k, v in samples.items() if len(v) > reps // 2}


def analyze(run_dir: Path, counts_list, metas) -> None:
    raw, mit, rows = summarize(counts_list, metas)
    errors = bootstrap(counts_list, metas)
    cols = ("raw", "readout_corr", "zne_linear", "zne_exp")
    for row in rows:
        for col in cols:
            row[col + "_std"] = errors.get((row["n"], row["metric"], col))

    # A corrected value above 1 (beyond 3 sigma) is impossible: the readout model failed
    bad = {r["n"] for r in rows
           if abs(r["readout_corr"]) > 1 + 3 * (r["readout_corr_std"] or 0)}
    for row in rows:
        row["correction_suspect"] = row["n"] in bad
        if row["n"] in bad:
            for col in ("readout_corr", "zne_linear", "zne_exp"):
                row[col] = row[col + "_std"] = None

    with open(run_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(run_dir / "summary.json", {
        "analyzed_at": now_iso(), "results": rows,
        "per_scale_raw": [{"n": n, "scale": s, **v} for (n, s), v in raw.items()],
        "per_scale_readout_corr": [{"n": n, "scale": s, **v} for (n, s), v in mit.items()],
    })

    def fmt(v, e):
        if v is None:
            return "-"
        return f"{v:.3f}" + (f" +-{e:.3f}" if e is not None else "")

    print(f"\n{'n':<3}{'metric':<12}{'raw':<15}{'readout-corr.':<15}{'ZNE lin.':<15}{'ZNE exp.':<15}")
    for row in rows:
        print(f"{row['n']:<3}{row['metric']:<12}"
              + "".join(f"{fmt(row[c], row[c + '_std']):<15}" for c in cols))
    if bad:
        print(f"\nn = {sorted(bad)}: readout correction gave impossible values, so it and ZNE "
              "are not reported. Use the raw column.")
    print("\nZNE is an estimate, not a measurement: values above 1 or a large lin./exp. gap mean uncertainty.")
    print(f"Results: {run_dir.resolve()}")


def save_counts(run_dir: Path, counts_list, metas) -> None:
    save_json(run_dir / "counts.json",
              [{**m, "counts": c} for m, c in zip(metas, counts_list)])
    with open(run_dir / "counts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["circuit", "n", "scale", "kind", "k", "bitstring", "count"])
        for i, (m, counts) in enumerate(zip(metas, counts_list)):
            for bits, c in sorted(counts.items()):
                writer.writerow([i, m["n"], m["scale"], m["kind"], m["k"], bits, c])


# ---------------------------------------------------------------- execution

def new_run_dir(outdir: str, name: str) -> Path:
    path = Path(outdir) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def run_dry(args) -> None:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ["cz"])
    noise.add_all_qubit_quantum_error(depolarizing_error(0.0005, 1), ["sx", "x"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.03, 0.97]]))
    sim = AerSimulator(noise_model=noise, seed_simulator=SEED)

    pm = generate_preset_pass_manager(
        optimization_level=1, basis_gates=["rz", "sx", "x", "cz"],
        coupling_map=CouplingMap.from_line(max(args.qubits)), seed_transpiler=SEED)
    circuits, metas = build_circuits(pm, args.qubits, args.scale_factors)
    result = sim.run(circuits, shots=args.shots).result()
    counts = [result.get_counts(i) for i in range(len(circuits))]

    run_dir = new_run_dir(args.outdir, "dryrun")
    save_json(run_dir / "manifest.json", {"created_at": now_iso(), "backend": "aer_noisy (simulator)",
                                          "shots": args.shots, "circuits": metas})
    save_counts(run_dir, counts, metas)
    print("DRY RUN: local noisy simulator, uses no QPU time.")
    analyze(run_dir, counts, metas)


def calibration_snapshot(backend) -> dict:
    snap = {"name": backend.name, "num_qubits": backend.num_qubits, "taken_at": now_iso()}
    try:
        props = backend.properties()
        snap["properties"] = props.to_dict() if props else None
    except Exception as exc:  # missing calibration data must not block the run
        snap["properties_error"] = str(exc)
    return snap


def fetch_and_analyze(run_dir: Path, job, manifest) -> None:
    print(f"Waiting for the result (job: {job.job_id()}). The queue may be long.")
    print(f"After Ctrl+C, continue with: python ghz_zne.py --resume \"{run_dir}\"")
    result = job.result()
    counts = [pub.data.c.get_counts() for pub in result]
    save_counts(run_dir, counts, manifest["circuits"])  # save raw data first
    try:
        manifest["usage"] = job.metrics().get("usage")
        save_json(run_dir / "manifest.json", manifest)
        print(f"QPU time used: {manifest['usage']}")
    except Exception as exc:
        print(f"Could not fetch usage data: {exc}")
    analyze(run_dir, counts, manifest["circuits"])


def run_hardware(args) -> None:
    from qiskit_ibm_runtime import SamplerV2 as Sampler

    service = connect(args)
    need = max(args.qubits)
    if args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=need)

    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=SEED)
    circuits, metas = build_circuits(pm, args.qubits, args.scale_factors)

    rep_delay = getattr(backend, "default_rep_delay", None) or 250e-6
    estimate = len(circuits) * args.shots * (rep_delay + 5e-6) + 5
    print(f"Backend: {backend.name} | circuits: {len(circuits)} | shots/circuit: {args.shots}")
    print(f"Rough QPU time estimate: {estimate:.0f} s (limit: {args.max_seconds} s)")
    remaining = None
    try:
        remaining = service.usage().get("usage_remaining_seconds")
        print(f"Remaining quota: {remaining} s")
    except Exception as exc:
        print(f"Could not query the remaining quota: {exc}")

    if estimate > args.max_seconds:
        sys.exit("The estimate exceeds --max-seconds. Reduce the number of shots.")
    if remaining is not None and estimate > remaining:
        sys.exit("Not enough quota for this run.")
    if not args.yes and input("Submit? [y/N] ").strip().lower() != "y":
        sys.exit("Cancelled, nothing was submitted.")

    run_dir = new_run_dir(args.outdir, backend.name)
    manifest = {"created_at": now_iso(), "backend": backend.name, "shots": args.shots,
                "scale_factors": args.scale_factors, "job_id": None, "circuits": metas}
    save_json(run_dir / "calibration.json", calibration_snapshot(backend))
    save_json(run_dir / "manifest.json", manifest)

    sampler = Sampler(mode=backend)  # job mode: the free plan has no Session
    sampler.options.max_execution_time = args.max_seconds
    # Twirling and DD are off so that the effect of folding is clearly visible.
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    sampler.options.dynamical_decoupling.enable = False
    job = sampler.run(circuits, shots=args.shots)

    manifest["job_id"] = job.job_id()
    manifest["submitted_at"] = now_iso()
    save_json(run_dir / "manifest.json", manifest)
    fetch_and_analyze(run_dir, job, manifest)


def resume(args) -> None:
    run_dir = Path(args.resume)
    manifest = load_json(run_dir / "manifest.json")
    if (run_dir / "counts.json").is_file():  # offline re-analysis
        data = load_json(run_dir / "counts.json")
        analyze(run_dir, [d["counts"] for d in data], manifest["circuits"])
        return
    if not manifest.get("job_id"):
        sys.exit("No job_id in the manifest. Check the job list on IBM Quantum Platform.")
    fetch_and_analyze(run_dir, connect(args).job(manifest["job_id"]), manifest)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="GHZ noise profiling and ZNE")
    p.add_argument("--backend", help="device name as shown on the platform; default: least busy")
    p.add_argument("--qubits", type=int, nargs="+", default=[3], help="one or more of 3 4 5")
    p.add_argument("--shots", type=int, default=512)
    p.add_argument("--scale-factors", default="1,3,5", help="comma-separated odd numbers")
    p.add_argument("--dry-run", action="store_true", help="local simulator, zero QPU time")
    p.add_argument("--credentials", help="path to apikey.json")
    p.add_argument("--instance", help="CRN (optional)")
    p.add_argument("--max-seconds", type=int, default=150, help="QPU time limit of the job")
    p.add_argument("--outdir", default="results")
    p.add_argument("--resume", help="folder of an earlier run: fetch / re-analyze results")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = p.parse_args(argv)

    try:
        args.scale_factors = sorted({int(s) for s in args.scale_factors.split(",")})
    except ValueError:
        p.error("--scale-factors: comma-separated integers, e.g. 1,3,5")
    if any(s < 1 or s % 2 == 0 for s in args.scale_factors) or args.scale_factors[0] != 1:
        p.error("--scale-factors: positive odd numbers, including 1")
    args.qubits = sorted(set(args.qubits))
    if any(not 3 <= n <= 5 for n in args.qubits):
        p.error("--qubits: must be between 3 and 5")
    if args.shots < 1:
        p.error("--shots: must be positive")
    return args


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args()
    try:
        if args.resume:
            resume(args)
        elif args.dry_run:
            run_dry(args)
        else:
            run_hardware(args)
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. A submitted job keeps running; use --resume.")


if __name__ == "__main__":
    main()