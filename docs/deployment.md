# Production deployment

The example launcher is intended for a local demonstration. A production deployment should use a dedicated service account, reverse proxy, TLS, process supervision, resource limits, and versioned reference data.

## Environment

```bash
export PEAKSIG_BINARY=/opt/peaksig/bin/peaksig
export PEAKSIG_MATRIX_BINARY=/opt/peaksig/bin/peaksig_matrix
export PEAKSIG_DB_DIR=/mnt/ramdisk/databases
export PEAKSIG_DB_REGISTRY=/mnt/ramdisk/databases/database_registry.json
export PEAKSIG_MAX_THREADS=8
export PEAKSIG_CHROME_PATH=/usr/bin/google-chrome
```

Then start Streamlit from the repository environment:

```bash
.venv/bin/python -m streamlit run app_v1.py \
  --server.address 127.0.0.1 \
  --server.port 8501
```

## Reference data

Keep BEDXP2 indexes, track tables, metadata, annotations, and the registry versioned together. If databases are copied to RAM disk during service startup, copy the registry and every referenced table as the same release unit.

## Figure export

Install Kaleido's managed browser as the Streamlit service user:

```bash
/path/to/peaksig_website/.venv/bin/plotly_get_chrome -y
```

Restart the service after installation. PeakSig serializes export launches and retries transient first-start failures.

## Security

PeakSig does not include a production identity system. Apply authentication, request-size limits, TLS, logging, and access controls at the deployment layer where required.
