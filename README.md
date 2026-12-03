# NEUral

A simulation engine for spiking neural models of an organism with a body in an N-dimensional environment, with
experiments on escaping into a hidden dimension (`dimension_escape`). This is a research project and its results are qualitative.

## Installation

```bash
pip install -e .
```

Optional dependencies from `pyproject.toml`:
- `pip install -e .[dev]`: pytest for the tests;
- `pip install -e .[yaml]`: PyYAML for reading YAML configuration;
- `pip install -e .[viz]`: matplotlib for plotting the timeline (without it, plotting is skipped).

## Running

The `neural` console command (after installation; `python -m neural` works too):

```bash
neural run quick                         # positional preset
neural run --preset roll --dry-run       # --preset, only prints the command
neural list                              # table of results from experiments/dimension_escape/results
neural show experiments/dimension_escape/results/<run> [--json]
```

The default organism is `naive` (no innate knowledge); `--organism innate_cpg` brings back the old CPG organism, and
`--components ...` selects the human components of the naive organism.

Presets: `innate` (old CPG organism as a control, 2 dims, 10 seeds, 60 s), `quick` (2 dims, 2 seeds, 5 s), `phase1`
(2 dims, 10 seeds, 60 s), `dims3` (3 dims, 10 seeds, 60 s), `roll` (3 dims, `roll_gain` 0.0125) and `phase4` (2 dims,
`escape_sign` 1, 0.5 mm wall). A preset is given either positionally (`neural run <preset>`) or as `--preset`; giving
both exits with code 2. Other arguments (`--seeds`, `--dims`, `--condition`, `--duration-ms`, `--dt-ms`,
`--roll-gain`, `--workers`, `--out`) are passed to the harness, and the last value wins.

The harness directly, with spike and timeline recording:

```bash
python -m experiments.dimension_escape --dims 2 --seeds 10 --duration-ms 60000 --out experiments/dimension_escape/results/mine --record
python -m experiments.dimension_escape.timeline experiments/dimension_escape/results/mine
```

Exit code: 0 on success, 2 for bad arguments or a missing directory or report. With `roll_gain=0`, report.json has no
`roll` key. Without `--record`, report.json has no `recording_dir` key.

Run outputs (`runs/`, `experiments/*/results/`) stay local and are not tracked in git.

## Structure

- `neural/core`: state, integrators (RK4, exp-Euler), event scheduler, mechanism registry, configuration, seeding.
- `neural/mechanisms`: HH neuron, synapses, STDP, DA-STDP, homeostasis, CPG (Matsuoka).
- `neural/organism`: `NaiveOrganism` (default; no innate motor knowledge, human components are added one by one)
  and the old `Organism` (LIF, E/I 80/20, half-center CPG), now only the `--organism innate_cpg` control.
- `neural/body`: body (sensorimotor interface, motor neurons with dt-scaled noise).
- `neural/environment`: N-D environment (`ChannelWorld`), roll (`roll_gain`, dims=3 only), one-sided wall
  (`escape_sign`).
- `neural/cli`: the `neural` console application.
- `experiments/`: `dimension_escape` harness (reports, recording, timeline, statistics).
- `src/neural`: cellular and systems models.
- `tests/`: tests per component; `tests/contract` holds contract tests (isolation, protocols, determinism).

## What is validated and what is not

Only one thing is validated: the organism with a CPG escapes better than a random motor (`random_motor`) in 2D
(rate 1.00 versus 0.20, 10 seeds).

Not validated:
- DA learning (contribution to escape): frozen and no_da escape as often as full;
- dims3 (dims=3, only 3 seeds, not enough power);
- roll (`roll_gain`) and the one-sided wall (`escape_sign`): implemented, no multi-seed experiment;
- comparison with infants: qualitative, no data.

## Known limitations

- Body motor noise is scaled with dt (`noise_scale` in `neural/body/motor.py`), but earlier results were not recomputed.
- The small organism (205 neurons) is not a model of the human brain; comparisons are qualitative.

## Tests

```bash
python -m pytest -q                      # full suite
python -m pytest -q tests/cli            # console
python -m pytest -q tests/contract       # contracts
```
