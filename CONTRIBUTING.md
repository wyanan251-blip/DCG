# Contributing

Thanks for your interest in CerviGrade.

## Development Setup

```bash
pip install -e ".[detector,wsi,ml,dev]"
```

Run the lightweight checks:

```bash
python -m compileall src
pytest
```

## Pull Requests

- Keep changes focused on one behavior or module.
- Do not commit private WSIs, patient metadata, trained weights, or local paths.
- Add or update tests when feature extraction, pseudo-label filtering, or classifier behavior changes.
- Document new input formats in `README.md`.

## Data and Model Release

Large files should be distributed outside GitHub releases unless they are small and explicitly redistributable. Put local data under `data/` and local checkpoints under `weights/`; both are ignored by Git.
