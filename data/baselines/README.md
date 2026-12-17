# Approved quality baseline

`approved_baseline.json` in this directory is the reviewed reference the CI quality gate compares
against. **It is never created or replaced automatically.** Until a maintainer approves one, the
`rag-quality-regression` workflow reports `INCONCLUSIVE` ("No approved baseline exists").

To approve a baseline (explicit, authorised, with a reason):

- GitHub: run the **approve-baseline** workflow (protected by the `baseline-approval` environment),
  download the `approved-baseline-*` artifact and commit `approved_baseline.json` here in a PR.
- Locally:

  ```bash
  python scripts/ingest.py
  python scripts/evaluate.py                    # note the run_id
  ADMIN_API_TOKEN=... python scripts/approve_baseline.py --run-id <run_id> \
      --approved-by "<your name>" --reason "<why this run is the reference>" --token "$ADMIN_API_TOKEN"
  ```

The CI gate is only meaningful against a baseline produced with the same evaluator and dataset
version (the default CI configuration uses the offline evaluator on the full dataset).
History files (`history/`) are local audit copies and are not committed.
