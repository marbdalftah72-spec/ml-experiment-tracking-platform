# Data Model

The store is one JSON document (`store.json`) with `schema_version: 1`:

```json
{
  "schema_version": 1,
  "experiments": {"exp-…": {"id", "name", "description", "tags",
                             "archived", "created_at", "updated_at"}},
  "runs": {"run-…": {"id", "experiment_id", "name", "status", "params",
                      "tags", "notes",
                      "metrics": [{"key", "value", "step", "timestamp"}],
                      "artifacts": [{"id", "run_id", "name", "kind",
                                     "size_bytes", "checksum", "uri",
                                     "created_at"}],
                      "dataset_ids", "started_at", "ended_at"}},
  "datasets": {"data-…": {"id", "name", "version", "rows", "features",
                           "checksum", "source", "split", "tags",
                           "created_at"}},
  "models": [{"id", "model_name", "version", "run_id", "stage",
              "description", "metrics", "created_at"}],
  "audit": [{"id", "action", "entity_type", "entity_id", "detail",
             "timestamp"}]
}
```

## Invariants

- Active experiment names are unique; `(dataset name, version)` is unique.
- Model versions auto-increment per model name, starting at 1.
- At most one version per model sits in `staging` and one in `production`
  (siblings are archived on transition).
- Run statuses follow `scheduled → running → finished|failed|killed`
  (`failed → scheduled` allows retry).
- Metric values are finite numbers; steps are non-negative integers.
- Artifact checksums are SHA-256 of the logged content when provided.
