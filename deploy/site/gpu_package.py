"""Say what ONNX Runtime the API's python has, and whether a package of the kit belongs there.

Its arguments are the kit's packages, one word each: <name>=<python>,<machine>,<glibc>,<cuda major>
(the NEEDS_ lines of wheels/<name>.conf). Read-only. Prints `key=value` lines; `wheel=` is the verdict
(present, install or skip), `why=` its reason, and `conf=` the package that fits.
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


def torch_facts() -> dict:
    """What torch says. Imported before ONNX Runtime, which uses the CUDA libraries torch loads.

    Returns:
        torch (its version, or empty), torch_cuda (the CUDA it is built for, or empty) and
        torch_error (why it does not import, or empty).
    """
    facts = {"torch": "", "torch_cuda": "", "torch_error": ""}
    if importlib.util.find_spec("torch") is None:
        return facts
    try:
        torch = importlib.import_module("torch")
        facts["torch"] = str(torch.__version__)
        facts["torch_cuda"] = str(torch.version.cuda or "")
    except Exception as e:
        facts["torch_error"] = one_line(e)
    return facts


def is_linked(site: str) -> bool:
    """Whether the environment or its site-packages is a link, so that others may use it too.

    Args:
        site: site-packages, as this python names it.

    Returns:
        True when a folder from the environment's own down to site-packages is a link.
    """
    above = os.path.dirname(sys.prefix)
    return os.path.realpath(site) != os.path.join(os.path.realpath(above), os.path.relpath(site, above))


def verdict(facts: dict, packages: dict, folders: set) -> tuple:
    """Decide which of the kit's packages belongs here.

    Args:
        facts: what main() found.
        packages: name to what it needs: python, machine, glibc and cuda major.
        folders: the folders that hold the installed onnxruntime files.

    Returns:
        (present | install | skip, reason, name of the package or an empty string).
    """
    if facts["cuda_provider"] == "yes":
        return "present", "ONNX Runtime here already has CUDA support", ""
    if facts["torch_error"]:
        return "skip", f"torch does not import here ({facts['torch_error']})", ""
    python = ".".join(platform.python_version_tuple()[:2])
    built_for = facts["cuda"].split(".")[0]
    if facts["torch"]:
        have_cuda = f"torch here is built for CUDA {facts['cuda']}" if built_for else "torch here is built without CUDA"
    else:
        have_cuda = f"this image has CUDA {facts['cuda']}" if built_for else "this image names no CUDA version"
    checks = (
        ("Python", 0, lambda need: python == need, f"the API runs on Python {facts['python']}"),
        ("processor", 1, lambda need: facts["machine"] == need, f"this server is {facts['machine']}"),
        ("glibc", 2, lambda need: at_least(facts["glibc"], need), f"the API has {facts['glibc'] or 'no glibc'}"),
        ("CUDA", 3, lambda need: built_for == need, have_cuda),
    )
    for what, i, fits, have in checks:
        needed = " or ".join(sorted({needs[i] for needs in packages.values()}))
        packages = {name: needs for name, needs in packages.items() if fits(needs[i])}
        if not packages:
            return "skip", f"the kit's package needs {what} {needed}, and {have}", ""
    if folders - {facts["site"]}:
        return "skip", f"onnxruntime is installed in {', '.join(sorted(folders))}, not in {facts['site']}", ""
    why = "ONNX Runtime here has no CUDA support, and the package fits"
    if facts["conflict"] == "yes":
        why = "two ONNX Runtime packages share one folder here, and the one without CUDA support is loaded"
    return "install", why, min(packages)


def main() -> None:
    """Look, decide, print."""
    sys.dont_write_bytecode = True
    libc, libc_version = platform.libc_ver()
    site = sysconfig.get_path("platlib")
    torch = torch_facts()
    facts = {
        **torch,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "glibc": libc_version if libc == "glibc" else "",
        "cuda": torch["torch_cuda"] if torch["torch"] else image_cuda(),
        "site": os.path.realpath(site),
        "cuda_provider": "no",
        "onnx_error": "",
    }
    owners = runtime_distributions()
    facts["onnxruntime"] = ", ".join(sorted(f"{d.metadata['Name']} {d.version}" for d in owners))
    facts["conflict"] = "yes" if len(owners) > 1 else "no"
    package = package_folder()
    paths = [os.path.realpath(str(d._path)) for d in owners] + ([package] if package else [])
    facts["entries"] = " ".join(sorted({os.path.basename(p) for p in paths}))
    # A folder can only be moved elsewhere by someone who may write to it as well.
    mine = [facts["site"], *(p for p in paths if os.path.isdir(p))]
    facts["writable"] = "yes" if all(os.access(p, os.W_OK) for p in mine) else "no"
    facts["linked"] = "yes" if is_linked(site) else "no"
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
    packages = dict(word.split("=", 1) for word in sys.argv[1:])
    packages = {name: needs.split(",") for name, needs in packages.items()}
    found = verdict(facts, packages, {os.path.dirname(p) for p in paths})
    facts["wheel"], facts["why"], facts["conf"] = found
    for key, value in facts.items():
        print(f"{key}={value}")


main()
