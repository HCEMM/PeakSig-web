# Contributing

PeakSig Website is the Streamlit interface for the separate PeakSig command-line engine.

Before submitting changes:

```bash
./scripts/check_example_installation.py
./.venv/bin/python -m unittest discover -s tests -p 'test_validation.py' -v
./.venv/bin/python -m unittest discover -s tests -p 'test_figure_export_retry.py' -v
```

Keep reusable computation in `peaksig/`, workflow rendering in `views/`, and the Rust overlap engine in the separate `peaksig_tool` repository. Do not silently change interval semantics or statistical definitions. PeakSig remains a downstream analysis framework and should not absorb upstream alignment, QC, peak calling, or differential-accessibility testing.
