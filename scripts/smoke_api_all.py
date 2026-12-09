#!/usr/bin/env python3
"""Smoke-test every endpoint of the main Traffic AI API (7862) and the fusion
sidecar (8100). Synthetic inputs — checks status codes + response shape, not
OCR accuracy. Prints one PASS/FAIL line per check and a final tally.

Run:  uv run scripts/smoke_api_all.py
Env:  MAIN_URL (default http://127.0.0.1:7862), FUSION_URL (default :8100)
"""

import http.client
import io
import os
import struct
import sys
import tempfile
import urllib.parse
import zipfile
import zlib

import cv2
import httpx
import numpy as np

MAIN = os.environ.get("MAIN_URL", "http://127.0.0.1:7862").rstrip("/")
# Fusion is served in-process on the main port now; override only for a split deploy.
FUSION = os.environ.get("FUSION_URL", MAIN).rstrip("/")

_passed = 0
_failed = 0


def check(name, cond, extra=""):
    global _passed, _failed
    mark = "PASS" if cond else "FAIL"
    if cond:
        _passed += 1
    else:
        _failed += 1
    print(f"[{mark}] {name}{(' — ' + extra) if extra else ''}")


def _png_header_bomb(w: int, h: int) -> bytes:
    """Build a ~100-byte PNG whose header declares w x h pixels and holds no data.

    A server without a pixel cap allocates w*h*3 bytes before failing on the data.

    Args:
        w: declared width.
        h: declared height.

    Returns:
        PNG bytes.
    """

    def chunk(kind: bytes, data: bytes) -> bytes:
        """Frame one PNG chunk with its length and CRC.

        Args:
            kind: 4-byte chunk type.
            data: chunk payload.

        Returns:
            chunk bytes.
        """
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b""))
        + chunk(b"IEND", b"")
    )


def _declared_body_status(url: str, length: int) -> int | str:
    """POST headers that declare a huge body, send none, return the status.

    Args:
        url: endpoint URL.
        length: declared Content-Length.

    Returns:
        HTTP status, or the error text when no answer came back in 15 s.
    """
    parts = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=15)
    try:
        conn.putrequest("POST", parts.path)
        conn.putheader("Content-Type", "multipart/form-data; boundary=x")
        conn.putheader("Content-Length", str(length))
        conn.endheaders()
        return conn.getresponse().status
    except Exception as e:
        return repr(e)
    finally:
        conn.close()


def _png(h=32, w=96, val=200):
    img = np.zeros((h, w, 3), np.uint8)
    img[8:24, 10:86] = val
    return cv2.imencode(".png", img)[1].tobytes()


def _scene(w: int = 640, h: int = 480) -> bytes:
    """Fake road scene: gray bg, a dark 'vehicle' box, a bright 'plate'.

    Args:
        w: width in pixels.
        h: height in pixels.

    Returns:
        JPEG bytes.
    """
    img = np.full((h, w, 3), 120, np.uint8)
    cv2.rectangle(img, (220, 200), (420, 400), (60, 60, 60), -1)
    cv2.rectangle(img, (290, 360), (360, 390), (240, 240, 240), -1)
    cv2.putText(img, "51A-123", (292, 383), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _video(n=12, w=320, h=240):
    path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(n):
        f = np.full((h, w, 3), 120, np.uint8)
        x = 40 + i * 5
        cv2.rectangle(f, (x, 100), (x + 120, 200), (60, 60, 60), -1)
        cv2.rectangle(f, (x + 35, 170), (x + 85, 195), (240, 240, 240), -1)
        vw.write(f)
    vw.release()
    return path


def main():
    c = httpx.Client(timeout=180.0)
    img = _scene()
    print(f"== main API {MAIN} ==")

    try:
        r = c.get(f"{MAIN}/")
        check(
            "GET /", r.status_code == 200 and "service" in r.json(), str(r.status_code)
        )
    except Exception as e:
        check("GET /", False, repr(e))
        print("main API unreachable — start it: uv run main.py")
        c.close()
        sys.exit(1)

    r = c.get(f"{MAIN}/health")
    check(
        "GET /health",
        r.status_code == 200 and r.json().get("status") == "healthy",
        str(r.status_code),
    )

    r = c.get(f"{MAIN}/config")
    check(
        "GET /config", r.status_code == 200 and "device" in r.json(), str(r.status_code)
    )

    r = c.post(f"{MAIN}/reset")
    check("POST /reset", r.status_code == 200, str(r.status_code))

    r = c.post(
        f"{MAIN}/predict/frame?frame_number=1",
        files={"file": ("s.jpg", img, "image/jpeg")},
    )
    check(
        "POST /predict/frame",
        r.status_code == 200 and "detections" in r.json(),
        str(r.status_code),
    )

    r = c.post(f"{MAIN}/predict/batch", files={"files": ("s.jpg", img, "image/jpeg")})
    check(
        "POST /predict/batch (1 img -> jpeg)",
        r.status_code == 200 and r.headers["content-type"] == "image/jpeg",
        str(r.status_code),
    )

    multi = [("files", (f"s{i}.jpg", _scene(), "image/jpeg")) for i in range(3)]
    r = c.post(f"{MAIN}/predict/batch", files=multi)
    is_zip = r.headers.get("content-type") == "application/zip"
    n = len(zipfile.ZipFile(io.BytesIO(r.content)).namelist()) if is_zip else 0
    check(
        "POST /predict/batch (3 imgs -> zip)",
        r.status_code == 200 and is_zip and n == 3,
        f"{r.status_code}, {n} entries",
    )

    r = c.post(
        f"{MAIN}/predict/batch", files={"files": ("x.txt", b"notimage", "text/plain")}
    )
    check(
        "POST /predict/batch (garbage -> 400)", r.status_code == 400, str(r.status_code)
    )

    # batch: JSON mode over 2 images
    r = c.post(
        f"{MAIN}/predict/batch?format=json",
        files=[("files", (f"s{i}.jpg", _scene(), "image/jpeg")) for i in range(2)],
    )
    j = r.json() if r.status_code == 200 else {}
    ok = (
        r.status_code == 200
        and len(j.get("results", [])) == 2
        and j["results"][0]["kind"] == "image"
    )
    check("POST /predict/batch (format=json, 2 imgs)", ok, str(r.status_code))

    # batch: a video file -> annotated mp4
    bvid = _video()
    with open(bvid, "rb") as fh:
        r = c.post(
            f"{MAIN}/predict/batch?frame_stride=3",
            files={"files": ("clip.mp4", fh.read(), "video/mp4")},
        )
    check(
        "POST /predict/batch (video -> mp4)",
        r.status_code == 200 and r.headers.get("content-type") == "video/mp4",
        str(r.status_code),
    )

    # batch: a zip of 2 images -> zip of annotated
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        for i in range(2):
            zf.writestr(f"z{i}.jpg", _scene())
    r = c.post(
        f"{MAIN}/predict/batch",
        files={"files": ("imgs.zip", zbuf.getvalue(), "application/zip")},
    )
    nz = (
        len(zipfile.ZipFile(io.BytesIO(r.content)).namelist())
        if r.headers.get("content-type") == "application/zip"
        else 0
    )
    check(
        "POST /predict/batch (zip -> zip of 2)",
        r.status_code == 200 and nz == 2,
        f"{r.status_code}, {nz}",
    )
    os.unlink(bvid)

    r = c.post(
        f"{MAIN}/predict/plates/batch", files={"files": ("s.jpg", img, "image/jpeg")}
    )
    check(
        "POST /predict/plates/batch (1 img -> jpeg)",
        r.status_code == 200 and r.headers["content-type"] == "image/jpeg",
        str(r.status_code),
    )

    crops = [("files", (f"c{i}.png", _png(val=180 + i), "image/png")) for i in range(4)]
    for eng in ("mflpr2", "eott"):
        try:
            r = c.post(
                f"{MAIN}/predict/plates/multiframe?engine={eng}&scale=2", files=crops
            )
            ok = (
                r.status_code == 200
                and r.json().get("engine") == eng
                and "ppocr" in r.json()
            )
            check(f"POST /predict/plates/multiframe ({eng})", ok, str(r.status_code))
        except Exception as e:
            check(f"POST /predict/plates/multiframe ({eng})", False, repr(e))

    try:
        r = c.post(f"{MAIN}/predict/plates/multiframe?engine=bogus", files=crops)
        check(
            "POST /predict/plates/multiframe (bad engine -> 400)",
            r.status_code == 400,
            str(r.status_code),
        )
    except Exception as e:
        check("POST /predict/plates/multiframe (bad engine -> 400)", False, repr(e))

    try:
        mixed = [
            ("files", ("s.jpg", img, "image/jpeg")),
            ("files", ("c.png", _png(), "image/png")),
            ("files", ("v.mp4", b"\x00" * 64, "video/mp4")),
        ]
        r = c.post(f"{MAIN}/predict/plates/auto", files=mixed)
        types = (
            [x.get("type") for x in r.json().get("results", [])]
            if r.status_code == 200
            else []
        )
        check(
            "POST /predict/plates/auto (scene + crop + video -> 3 items, video = error)",
            len(types) == 3
            and types[2] == "error"
            and all(t in ("closeup", "scene") for t in types[:2]),
            f"{r.status_code} {types}",
        )
        r = c.post(f"{MAIN}/predict/plates/auto?same_plate=true", files=crops)
        res = r.json().get("results", []) if r.status_code == 200 else []
        check(
            "POST /predict/plates/auto (same_plate -> 1 fused item)",
            len(res) == 1
            and res[0].get("type") == "fused"
            and res[0].get("frames_used") == 4,
            str(r.status_code),
        )
        # A real video inside a zip must come back as an error item, not be decoded.
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf, open(_video(), "rb") as vf:
            zf.writestr("in/clip.mp4", vf.read())
            zf.writestr("in/crop.jpg", mixed[1][1][1])
        r = c.post(
            f"{MAIN}/predict/plates/auto",
            files={"files": ("mixed.zip", zbuf.getvalue(), "application/zip")},
        )
        items = r.json().get("results", []) if r.status_code == 200 else []
        check(
            "POST /predict/plates/auto (zip: video member -> error item, image read)",
            [(x.get("source"), x.get("type") == "error") for x in items]
            == [("in/clip.mp4", True), ("in/crop.jpg", False)],
            f"{r.status_code} {[(x.get('source'), x.get('type')) for x in items]}",
        )
        r = c.post(
            f"{MAIN}/predict/plates/auto",
            files={"files": ("x.jpg", b"nope", "image/jpeg")},
        )
        check(
            "POST /predict/plates/auto (undecodable -> 400)",
            r.status_code == 400,
            str(r.status_code),
        )
    except Exception as e:
        check("POST /predict/plates/auto", False, repr(e))

    vpath = _video()
    try:
        with open(vpath, "rb") as fh:
            r = c.post(
                f"{MAIN}/predict/plates/video?engine=mflpr2",
                files={"file": ("v.mp4", fh.read(), "video/mp4")},
            )
        check(
            "POST /predict/plates/video",
            r.status_code == 200 and isinstance(r.json(), list),
            str(r.status_code),
        )
    except Exception as e:
        check("POST /predict/plates/video", False, repr(e))
    os.unlink(vpath)

    label = "fusion (in-process)" if FUSION == MAIN else f"fusion sidecar {FUSION}"
    print(f"\n== {label} ==")
    try:
        for eng in ("mflpr2", "eott"):
            r = c.post(
                f"{FUSION}/fuse?engine={eng}",
                files=[
                    ("files", (f"c{i}.png", _png(val=180 + i), "image/png"))
                    for i in range(4)
                ],
            )
            check(
                f"POST /fuse ({eng})",
                r.status_code == 200 and r.headers["content-type"] == "image/png",
                str(r.status_code),
            )
        r = c.post(
            f"{FUSION}/fuse?engine=bogus",
            files=[("files", ("c.png", _png(), "image/png"))],
        )
        check(
            "POST /fuse (bad engine -> 400)", r.status_code == 400, str(r.status_code)
        )
        if FUSION == MAIN:
            # Fusion limits (security review H3). scale=9 on a 32x96 crop is harmless on
            # a server without the limits (288x864 out), so it is the probe: the costly
            # oversize check runs only once the server is known to reject it cheaply.
            r = c.post(
                f"{MAIN}/fuse?engine=mflpr2&scale=9",
                files=[("files", ("c.png", _png(), "image/png"))] * 2,
            )
            limited = r.status_code == 422
            check("POST /fuse (scale=9 -> 422)", limited, str(r.status_code))
            if limited:
                big = _png(h=600, w=600)
                r = c.post(
                    f"{MAIN}/fuse?engine=mflpr2&scale=2",
                    files=[("files", ("b.png", big, "image/png"))] * 2,
                )
                check(
                    "POST /fuse (1.44 MP output -> 400)",
                    r.status_code == 400 and "pixels" in r.text,
                    str(r.status_code),
                )
    except Exception as e:
        check("fusion sidecar reachable", False, repr(e))

    # Upload limits (security review M1).
    r = c.post(
        f"{MAIN}/predict/frame",
        files={"file": ("bomb.png", _png_header_bomb(12000, 10000), "image/png")},
    )
    check(
        "POST /predict/frame (120 MP header, 100 B file -> 413)",
        r.status_code == 413 and "MP" in r.text,
        f"{r.status_code} {r.text[:80]}",
    )
    status = _declared_body_status(f"{MAIN}/predict/frame", 2 * 1024**3)
    check("POST with Content-Length 2 GB, no body -> 413", status == 413, str(status))

    c.close()
    print(f"\n=== {_passed} passed, {_failed} failed ===")
    sys.exit(1 if _failed else 0)


if __name__ == "__main__":
    main()
