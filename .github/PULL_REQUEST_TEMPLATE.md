## Summary

<!-- One topic per pull request. Behaviour changes separate from refactors. -->

## Checklist

- [ ] A test fails before this change and passes after it.
- [ ] If behaviour changed, `docs/semantics.md` is updated in this commit.
- [ ] `CHANGELOG.md` has an entry under the correct category (API changes,
      Numerical semantics, Compatibility, Formatting, Fixed).
- [ ] No new optional runtime dependency.
- [ ] No new public name without a docstring, an `__all__` entry, and a test in
      `tests/test_installation.py`.
- [ ] Benchmarks updated if the scan loop changed, with before/after numbers.

## Checks run

```console
$ python -m pytest
$ python -m ruff check src tests benchmarks
$ python -m ruff format --check src tests benchmarks
$ python -m mypy src
```

## Notes for the reviewer

<!-- Anything a reader of the diff needs to know: rationale, trade-offs,
     fixture regeneration, or a differential-test decision. -->
