# AI-Traffic-Analysis

Start with [README.md](README.md) for API setup and [DEVLOG.md](DEVLOG.md) for recent changes. Use `uv sync` for the main environment. Install the in-process fusion dependencies with `scripts/install_fusion_inproc.sh` when working on fusion endpoints. Run `uv run main.py` for the local API on port 7862.

For API changes, run the relevant tests in `tests/` with `uv run --with pytest pytest -q`. The separate fusion service has its own dependencies and tests in `fusion_svc/`. Verify endpoint behavior against a local test instance before updating the API examples.
