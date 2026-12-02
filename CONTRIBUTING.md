# Contributing

This repository holds the code, experiments and manuscript for a controlled study of federated
short-term load forecasting on the Low Carbon London smart-meter data. The results in it back a
journal submission, so some parts are open to change and some are not.

## What is welcome

- Bug fixes in `src/`, with a unit test in `tests/test_core.py` that fails before the fix.
- Reproductions: re-running the experiment matrix on other hardware (CPU, CUDA, other MPS machines),
  other Python or torch versions, or extra seeds, and reporting how close the numbers come. Open an
  issue with the commands, your environment and the resulting `results/metrics/comparison.md`.
- Tests for parts where a silent bug would invalidate a comparison (leakage, partitioning, byte
  accounting, aggregation).
- Documentation fixes in the README, `docs/TECHNICAL.md` and `data/README.md`.
- Support for other data layouts in `src/data/` that leave the LCL path unchanged.

## Discuss in an issue first

Open an issue and wait for agreement before you change any of these:

- **Reported results.** Anything that changes a number in `results/metrics/`, `paper/generated/`
  or the README results section: configs in `configs/`, seeds, the model, the training loop,
  partitioning, metrics, statistics or the byte ledger.
- **Paper and manuscript files.** Everything in `paper/` and `submission/`, including the scripts
  in `paper/docx/` that build the Word manuscript and review responses.
- **Experiment design.** New arms, new matrix rows, or changes to `configs/matrix*.yaml`.
- **Command-line interface** (`--config`, `--set`, `--seed`, `--sample`) and large refactors.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-flower.txt                # optional Flower backend
```

Or `make venv` (and `make flower`). The pinned versions were tested on Python 3.14.7 with torch
2.14.1 on macOS; any Python 3.10 or later with matching wheels should work.

The LCL data are not in the repository. You only need them for real-data runs:

```bash
python -m src.data.download      # about 800 MB into data/raw/
python -m src.data.preprocess
```

## Running the checks

```bash
make test                               # or: python -m pytest
make demo                               # synthetic-data end-to-end run, about 2 min, writes results/demo/
```

Neither needs the LCL data. If you have the data, every experiment command also accepts `--sample`,
which runs on 10 real households for 3 rounds as a quick check, for example:

```bash
python -m src.experiments.run_baselines --sample
```

Do not run the full matrix (`make matrix`, about 8 hours) to check a small change.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep the PR small and focused on one thing.
3. Run `make test` and `make demo` and make sure both pass.
4. In the PR description, say what changed, how you checked it (commands and output), whether
   any reported number could move, and link the issue.

Rules specific to this repository:

- Never commit LCL data. `data/raw/`, `data/processed/` and `data/clients/` are gitignored apart
  from their READMEs; keep it that way.
- Do not commit `results/demo/`, `results/sample/`, `results/models/` or `results/predictions/`.
- Do not hand-edit generated files. `paper/generated/*.tex`, `results/metrics/` and
  `results/plots/` come from `python -m src.experiments.make_report`; the Word manuscript,
  supplement and response come from `make docx`. Change the code or the source text, not the output.
- Runs must stay bit-reproducible on CPU (`test_seeded_runs_are_reproducible`). Per-client
  randomness is derived from (seed, round, client id); keep it that way.
- Every arm shares the one LSTM in `src/models/lstm.py` and the same test half-hours. Do not give
  one arm its own model or test set.

## Reporting bugs

Open an issue with:

- your OS, Python and torch versions, and the device used (CPU, MPS or CUDA);
- the exact command, including any `--config`, `--set` or `--seed` arguments;
- the full output or traceback;
- whether you used real LCL data, `--sample`, or the synthetic demo.

## License

By contributing, you agree that your contributions will be licensed under the same license as
this project (see [LICENSE](LICENSE)).
