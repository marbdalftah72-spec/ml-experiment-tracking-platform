# CLI Reference

```
python -m ml_tracking --store ./ml_store <command> [options]
```

| Command | Description |
|---|---|
| `init` | Initialise an empty store |
| `demo` | Create a demo experiment, dataset, and staged model |
| `stats` | Store statistics as JSON |
| `create-experiment NAME [--description D] [--tags a,b]` | Create experiment, prints id |
| `list-experiments [--all]` | List experiments (optionally archived) |
| `archive-experiment EXP` | Archive an experiment |
| `start-run EXP [--name N] [--param k=v ...] [--tags a,b]` | Start a run, prints id |
| `log-metric RUN KEY VALUE [--step N]` | Log one metric point |
| `log-param RUN k=v` | Log one parameter |
| `finish-run / fail-run / kill-run RUN` | Lifecycle transitions |
| `show-run RUN` | Markdown run report |
| `list-runs [--experiment E] [--status S] [--query EXPR] [--sort FIELD]` | List/filter runs |
| `best-run EXP METRIC [--minimize]` | Print the best run |
| `leaderboard EXP METRIC [--limit N]` | ASCII bar-chart leaderboard |
| `report EXP [--format markdown\|html\|text] [--metric M]` | Experiment report |
| `export [--format csv\|metrics-csv\|json] [--experiment E]` | Export data |
| `chart RUN METRIC` | Sparkline + ASCII line chart |
| `register-dataset NAME [--version V] [--rows N] [--features N] [--split S]` | Register dataset |
| `list-datasets` | List datasets |
| `register-model NAME [--run RUN]` | Register a model version |
| `transition-model NAME VERSION STAGE` | Move a version to a stage |
| `list-models` | List model versions |

Experiments and runs may be addressed by id or (unique) name.
Exit codes: `0` success, `1` no matching result, `2` tracking error.
