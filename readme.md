# FIVES (Fault Inference via Equivalence Separation)

Unified Python implementation of FIVES: perturbation sequence generator, multi-round Bayesian inference (both `fives.MultiRoundBayesianPGM` and the migrated Flock PGM `fives.FlockBayesianNet`), deterministic set-reduce inference, exact branch-and-bound OPT solver, baseline localizers (`DoubleO7Localizer`, `NetBouncerLocalizer`, `ScoreLocalizer`), flow-trace localization CLIs, and Arista EOS testbed tooling.

## Requirements
- Python 3.10+ (`numpy`, `scipy`, `networkx`, `matplotlib`)

## Running Simulation Benchmarks
```bash
python3 -m fives.experiments
```

## Running Flow-Trace Localization & Calibration (Migrated from C++)
```bash
cd faultference
bash ./sweep_inferences_sequences.sh
bash ./flock_calibrate.sh
```
Drop-in entrypoints `faultference/estimator_agg` and `faultference/flock_calibrate` delegate directly to `fives.trace_localization`.

## Running Tests
```bash
python3 -m unittest discover -s fives/tests -v
```
