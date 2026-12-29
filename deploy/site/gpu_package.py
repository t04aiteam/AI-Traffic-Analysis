"""Say what ONNX Runtime the API's python has, and whether the kit's wheel belongs there.

Usage: python -c "$(cat gpu_package.py)" <python> <machine> <glibc> <cuda major>

The arguments are the NEEDS_ lines of wheels/wheel.conf. Read-only. Prints `key=value`
lines; `wheel=` is the verdict (present, install or skip) and `why=` its reason.
"""

import glob
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import re
import sys
import sysconfig
from typing import Optional

PACKAGE = "onnxruntime"


def one_line(e: BaseException) -> str:
    """An exception as one short line.

    Args:
        e: the exception.

    Returns:
        Type and message, at most 200 characters.
    """
    return " ".join(f"{type(e).__name__}: {e}".split())[:200]


def at_least(have: str, need: str) -> bool:
    """Compare dotted versions.

    Args:
        have: installed version, or an empty string when unknown.
        need: lowest accepted version.

    Returns:
        True when have >= need.
    """
    numbers = [int(n) for n in re.findall(r"\d+", have)]
    return bool(numbers) and numbers >= [int(n) for n in need.split(".")]


def image_cuda() -> str:
    """The CUDA version this image was made for.

    Returns:
        CUDA_VERSION, or the version of /usr/local/cuda, or an empty string.
    """
    version = os.environ.get("CUDA_VERSION", "")
    if version:
        return version
    for lib in glob.glob("/usr/local/cuda*/lib64/libcublas.so.*.*"):
        return os.path.basename(lib).split(".so.")[1]
    return ""


def runtime_distributions() -> list:
    """Every installed distribution that owns the `onnxruntime` package folder.

    Returns:
        importlib.metadata.Distribution objects.
    """
    owners = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        record = dist.read_text("RECORD") or ""
        if name in (PACKAGE, "onnxruntime-gpu") or f"\n{PACKAGE}/__init__.py," in "\n" + record:
            owners.setdefault(str(dist._path), dist)
    return list(owners.values())


def package_folder() -> Optional[str]:
    """Where `import onnxruntime` would load from.

    Returns:
        The package folder, or None when there is none.
    """
    spec = importlib.util.find_spec(PACKAGE)
    places = list(spec.submodule_search_locations or []) if spec else []
    return os.path.realpath(places[0]) if places else None


def verdict(facts: dict, needs: list, folders: set) -> tuple:
    """Decide what to do with the wheel.

    Args:
        facts: what main() found.
        needs: python, machine, glibc and cuda major the wheel needs.
        folders: the folders that hold the installed onnxruntime files.

    Returns:
        (present | install | skip, reason).
    """
    python, machine, glibc, cuda = needs
    if facts["cuda_provider"] == "yes":
        return "present", "ONNX Runtime here already has CUDA support"
    if ".".join(platform.python_version_tuple()[:2]) != python:
        return "skip", f"the wheel is for Python {python}, the API runs on Python {facts['python']}"
    if facts["machine"] != machine:
        return "skip", f"the wheel is for {machine}, this server is {facts['machine']}"
    if not at_least(facts["glibc"], glibc):
        return "skip", f"the wheel needs glibc {glibc} or newer, the API has {facts['glibc'] or 'no glibc'}"
    if not facts["cuda"]:
        return "skip", f"the wheel needs a CUDA {cuda} image, and this image names no CUDA version"
    if facts["cuda"].split(".")[0] != cuda:
        return "skip", f"the wheel needs a CUDA {cuda} image, this one has CUDA {facts['cuda']}"
    if not facts["pip"]:
        return "skip", "the API's python has no pip to install it with"
    if folders - {facts["site"]}:
        return "skip", f"onnxruntime is installed in {', '.join(sorted(folders))}, not in {facts['site']}"
    return "install", "ONNX Runtime here has no CUDA support, and the wheel fits this image"


def main() -> None:
    """Look, decide, print."""
    libc, libc_version = platform.libc_ver()
    facts = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "glibc": libc_version if libc == "glibc" else "",
        "cuda": image_cuda(),
        "site": os.path.realpath(sysconfig.get_path("platlib")),
        "pip": "",
        "cuda_provider": "no",
        "onnx_error": "",
    }
    try:
        facts["pip"] = importlib.metadata.version("pip")
    except importlib.metadata.PackageNotFoundError:
        pass
    owners = runtime_distributions()
    facts["onnxruntime"] = ", ".join(sorted(f"{d.metadata['Name']} {d.version}" for d in owners))
    package = package_folder()
    paths = [os.path.realpath(str(d._path)) for d in owners] + ([package] if package else [])
    facts["entries"] = " ".join(sorted({os.path.basename(p) for p in paths}))
    try:
        if "CUDAExecutionProvider" in importlib.import_module(PACKAGE).get_available_providers():
            facts["cuda_provider"] = "yes"
    except Exception as e:
        facts["onnx_error"] = one_line(e)
    if importlib.util.find_spec("fast_plate_ocr") is None:
        facts["fast_plate_ocr"] = "missing"
    else:
        try:
            importlib.import_module("fast_plate_ocr")
            facts["fast_plate_ocr"] = "yes"
        except Exception as e:
            facts["fast_plate_ocr"] = f"broken: {one_line(e)}"
    facts["wheel"], facts["why"] = verdict(facts, sys.argv[1:5], {os.path.dirname(p) for p in paths})
    for key, value in facts.items():
        print(f"{key}={value}")


main()
