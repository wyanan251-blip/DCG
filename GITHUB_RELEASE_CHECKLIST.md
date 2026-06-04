# GitHub Release Checklist

Before pushing this repository:

- Confirm the repository name and update package metadata if needed.
- Confirm all authors and affiliations in `CITATION.cff`.
- Verify that no private files are present:
  - `data/`
  - `weights/`
  - `outputs/`
  - `runs/`
- Run:

```bash
python -m compileall src
pytest
```

- Add public links for model weights only if redistribution is allowed.
- Add dataset access instructions in `docs/DATA_AND_MODEL_RELEASE.md`.
- Add the final paper DOI/arXiv link when available.
