# Contributing

- Python 3.10+, standard library only — do not add dependencies.
- Run the suite before submitting: `PYTHONPATH=src python -m unittest discover -s tests -v`
- New subsystems go in `src/ml_tracking/` as their own module, exported
  through `Tracker` when they are user-facing, with tests in `tests/`
  and documentation in `docs/`.
- Keep validation at the boundary and illegal state transitions raising
  `StateTransitionError`.
