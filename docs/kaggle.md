# Kaggle — summary

The full guide (uploading, running on GPU T4 x2 with chained sessions and downloading) is
in [`../kaggle/README.md`](../kaggle/README.md). In short, from your PC:

```bash
pip install -U kaggle                                   # plus the API token
python scripts/kaggle_ops.py check --user YOUR_USERNAME
python scripts/kaggle_ops.py upload-code                # private dataset energia-2-code
python scripts/kaggle_ops.py push e0      && python scripts/kaggle_ops.py download e0
python scripts/kaggle_ops.py push pilot   && python scripts/kaggle_ops.py download pilot
python scripts/kaggle_ops.py push main                  # repeat until "BENCHMARK FINISHED"
python scripts/kaggle_ops.py download main --light      # or without --light for everything
```

Two GPUs: 4 workers (2 per T4) over a shared queue (`scripts/run_parallel.py`), no
`DataParallel`. State between sessions: `ram_experiments.sessions` (`pack-state`,
`restore-state`, `progress`). Budget: `budget --session-hours`.
