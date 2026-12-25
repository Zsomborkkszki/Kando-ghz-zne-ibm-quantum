# GHZ noise profiling and zero-noise extrapolation on IBM Quantum

A single Python script that prepares 3–5 qubit GHZ states, amplifies gate noise by folding the two-qubit gates, and compares raw, readout-corrected and extrapolated values. It is designed to be frugal with the 10 minutes of QPU time of the free plan.

## Quick start (Windows PowerShell)
All files are in the `IBM-ghz-zne` folder. Run `cd IBM-ghz-zne` first.
```
python -m venv .venv
.venv\Scripts\python -m pip install "qiskit>=2.0" qiskit-ibm-runtime qiskit-aer numpy
.venv\Scripts\python ghz_zne.py --dry-run
.venv\Scripts\python ghz_zne.py --qubits 3 4 5 --shots 4096
```

On Linux or macOS use `.venv/bin/python`. Hardware runs need an IBM Quantum API key in a JSON file with an `apikey` field, passed with `--credentials path/to/apikey.json`. Never commit that file.

The dry run uses a local noisy simulator. A hardware run prints a time estimate and asks before submitting. `--resume <run folder>` fetches or re-analyzes an earlier run without submitting a new job.

## Results on ibm_fez (25 December 2026)

Fidelity F = (P + C) / 2, where P is the population of 00…0 and 11…1 and C is the coherence from n parity measurements. F > 0.5 indicates genuine n-qubit entanglement.

| Qubits | Raw fidelity | Readout-corrected | Shots per circuit |
|---|---|---|---|
| 3 | 0.925 ± 0.002 | 0.981 ± 0.004 | 4096 |
| 4 | 0.835 ± 0.003 | 0.950 ± 0.006 | 4096 |
| 5 (run 1) | 0.674 ± 0.004 | not reliable | 4096 |
| 5 (run 2) | 0.666 ± 0.005 | not reliable | 4096 |

Uncertainties are one standard deviation from bootstrap resampling. They do not include drift or errors of the correction model. The corrected values are model-dependent estimates.

The two main runs used 158 s of QPU time (89 s and 69 s).

## What did not work

- For 5 qubits, readout correction produced impossible values (for example an X parity above 1), so neither corrected values nor ZNE are reported.
- In run 2, full calibration of all 32 basis states did not fix this. The corrected distributions contain up to about 10% negative probability.
- Physical qubits 141 and 143 misread state 1 in about 16% and 19% of calibration shots. These rates barely depend on the state of the other qubits.
- ZNE did not give a clear improvement beyond readout correction that could be trusted on all sizes.

## Open question

In the 5-qubit runs the unrotated parity (k = 0, the X parity) is higher than the four rotated ones (in run 2 at scale 1: 0.66 versus 0.55–0.59). For an ideal GHZ state with uniform noise they should have equal magnitude. The cause is unknown. Ideas and reproductions are welcome.

## Data

The `results/` folders hold raw counts (`counts.json`, `counts.csv`), circuit metadata and job ID (`manifest.json`), backend calibration (`calibration.json`) and the analysis (`summary.json`, `results.csv`).

- `20261225-110220_ibm_fez`: 3, 4 and 5 qubits, calibration with the all-0 and all-1 states only
- `20261225-111000_ibm_fez`: 5 qubits, calibration with all basis states

The current script calibrates all basis states. Older run folders are re-analyzed with their two-state calibration.

Tested versions during development: qiskit 2.6.3, qiskit-ibm-runtime 0.53.0, qiskit-aer 0.18.4. The script was written with the help of Claude, an AI model by Anthropic.
