# Thin code-only layer over the CPU image already on box 222.
# The base holds the venv, weights and vendored fusion engines; only Python code
# changes between deploys, so a rebuild takes seconds instead of a full install.
# Rebuild the base (not this file) when pyproject.toml / uv.lock / weights change.
ARG BASE=traffic-ai:cpu-plate
FROM ${BASE}
COPY main.py ./main.py
COPY utils ./utils
