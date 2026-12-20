---
name: Bug report
about: Report a wrong verdict, a crash, or a documented rule that the code breaks
title: ""
labels: bug
assignees: ""
---

<!--
Do not use this template for security problems. Report those privately at
https://github.com/khaledTarchi/sciresult/security/advisories/new
-->

## What happened

A clear description of the wrong behaviour.

## What you expected

If the code contradicts `docs/semantics.md`, quote the rule and give the file and
line. A divergence between the code and the specification is a bug even if the
code looks reasonable.

## Minimal reproduction

A short `compare()` / `assert_close()` call that shows the problem. Include the
shapes, dtypes, and any `units` or `standard_name` attributes that matter.

```python
import numpy as np
import xarray as xr

import sciresult

# ...
```

## Versions

- sciresult:
- Python:
- NumPy:
- Xarray:
- Operating system:

## Report output

Paste `report.format()` or the raised error, if you have one. **Check it first**:
a report can contain your data and your coordinate labels.
