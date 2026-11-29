# Contributing

## Setup

```bash
pip install -e ".[dev]"
```

## Checks

Run these before every commit:

```bash
python -m pyflakes kax/__init__.py kax/_src kax/seam.py kax/dynamics.py tests examples
python -m pytest
```

## Project rules

- Code is self-explanatory. Do not add comments or docstrings to package code,
  tests or examples. `tests/test_style.py` enforces this.
- Follow the Google Python Style Guide: clear names, lines of at most 100
  characters, and explicit `ValueError` and `TypeError` checks at public
  boundaries.
- Every function in `kax/` has parameter and return type annotations.
- IR values are immutable. Use frozen dataclasses for new term types.
- Each commit is one logical change, with a test that covers it. Keep the
  commit message in the imperative mood and describe that change only.
