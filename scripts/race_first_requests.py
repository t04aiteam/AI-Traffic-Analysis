"""Fire N images at /predict/plates/auto at the same moment and report error items.

Reproduces the 1.2TL.jpg 'processing failed' seen once per full eval run: it is always
one of the first images, which points at concurrent first use of the shared models.
Run right after a container (re)start for the cold case, then again for the warm case.

Usage:
  uv run scripts/race_first_requests.py --url http://192.168.103.222:7863 IMG [IMG ...]
"""

import argparse
import threading
import time
from pathlib import Path

import httpx


def main() -> None:
    """Send every image at once (released by one barrier), print type per image."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("images", nargs="+", type=Path)
    a = ap.parse_args()
    barrier = threading.Barrier(len(a.images))
    out: dict = {}

    def one(p: Path) -> None:
        """POST one image after the barrier releases.

        Args:
            p: image path.
        """
        data = p.read_bytes()
        barrier.wait()
        t0 = time.perf_counter()
        r = httpx.post(
            f"{a.url}/predict/plates/auto", files={"files": (p.name, data)}, timeout=600
        )
        item = r.json()["results"][0]
        out[p.name] = (
            item["type"],
            item.get("error", ""),
            round(time.perf_counter() - t0, 2),
        )

    threads = [threading.Thread(target=one, args=(p,)) for p in a.images]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for name, (typ, err, sec) in out.items():
        print(f"{name:20} {typ:8} {sec:>6}s {err}")
    print("errors:", sum(t == "error" for t, _, _ in out.values()), "/", len(out))


if __name__ == "__main__":
    main()
