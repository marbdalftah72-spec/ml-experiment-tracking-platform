# Architecture

```
            ┌────────────┐   ┌────────────┐
            │    CLI     │   │  Python    │
            │  (cli.py)  │   │    API     │
            └─────┬──────┘   └─────┬──────┘
                  └───────┬────────┘
                    ┌─────▼──────┐
                    │  Tracker   │  facade: validation, audit, autosave
                    │ tracking.py│
                    └─────┬──────┘
   ┌──────────┬───────────┼────────────┬─────────────┐
   ▼          ▼           ▼            ▼             ▼
 models   registry    query /     reporting /   storage
 lifecycle datasets   comparison  export /      (atomic
 artifacts metrics    parameters  visualization  JSON)
```

## Design principles

- **Standard library only** — zero install friction, fully reproducible.
- **Facade over subsystems** — `Tracker` is the only object most users
  touch; each subsystem (metrics, query, registry, …) is independently
  importable and unit-tested.
- **Validation at the boundary** — names, keys, metric values, parameter
  types, statuses, and stages are checked before any mutation.
- **Explicit state machines** — run and model-stage transitions are
  table-driven (`lifecycle.py`); illegal transitions raise
  `StateTransitionError` instead of corrupting state.
- **Atomic persistence** — the JSON store writes to a temp file and
  `os.replace`s it, so a crash never leaves a torn store.
- **Audit everything** — each mutation appends an `AuditEvent`.
- **Safe query language** — expressions are tokenised and parsed into
  predicates; no `eval`, no attribute access beyond known fields.

## Data flow

1. API/CLI call → `Tracker` validates input.
2. Domain objects (`models.py`) mutate in memory.
3. An audit event is recorded.
4. If a store path is configured and `autosave` is on, the whole state is
   serialised atomically to `<store>/store.json`.
