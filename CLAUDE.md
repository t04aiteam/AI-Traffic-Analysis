# AI-Traffic-Analysis

Past findings and gotchas: `docs/agent-notes.md`.

Start with [README.md](README.md) for API setup and [DEVLOG.md](DEVLOG.md) for recent changes. Use `uv sync` for the main environment. Install the in-process fusion dependencies with `scripts/install_fusion_inproc.sh` when working on fusion endpoints. Run `uv run main.py` for the local API on port 7862.

For API changes, run the relevant tests in `tests/` with `uv run --with pytest pytest -q`. The separate fusion service has its own dependencies and tests in `fusion_svc/`. Verify endpoint behavior against a local test instance before updating the API examples.

API docs: the Markdown in `api/md/` is the source. After editing it, run `scripts/build_api_docs.sh` to rebuild `api/html/*.html`, `api/pdf/*.pdf` (needs Google Chrome; run outside the sandbox) and the Vietnamese `api/docx/*.docx` copies, update `api/ocr-bien-so.postman_collection.json` for any new or changed request (that json is what the team shares; there is no Postman cloud workspace to push to), and run `MAIN_URL=<server> uv run scripts/smoke_api_all.py` against the deployed API. Deploy to box 222 with `deploy/box222/deploy.sh stage|promote`. Update the offline L40 prod with the kit in `deploy/site/` (README there).

