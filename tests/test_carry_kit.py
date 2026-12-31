"""deploy/carry: the builder, the packager and kit/run.sh hold the carry contract."""

import base64
import hashlib
import os
import pathlib
import re
import subprocess
import tarfile
import zipfile

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BASE = "6ec8b18"


def _git(*args: str) -> str:
    """Run git in the repo.

    Args:
        *args: git arguments.

    Returns:
        Its stdout, stripped.
    """
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


HEAD = _git("rev-parse", "--short=7", "HEAD")
NAME = f"traffic-ai-update-{BASE}-to-{HEAD}"


WHEELS = {  # as in carry.conf: name to version, CUDA major and the pinned sha256
    "cp312-cu13": ("1.27.0", "13", "b2b8d6afabf3c23c2c698639a16388816dc7298f388a9ddddf504b283990ea01"),
    "cp312-cu12": ("1.26.0", "12", "3c01119ed4d9449d60367fa8ccffcd02bd3fe736754284e4b198d131f54edad6"),
}


def _wheel_name(version: str) -> str:
    """The file name PyPI uses.

    Args:
        version: package version.

    Returns:
        The wheel's name.
    """
    return f"onnxruntime_gpu-{version}-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"


WHEEL = _wheel_name("1.27.0")
PACKAGE = "onnxruntime_gpu-1.27.0-cp312-linux_x86_64.tar.gz"
DIST_INFO = "onnxruntime_gpu-1.27.0.dist-info"


def _write_wheel(path: pathlib.Path, extra: dict | None = None, record: str = "", link: str = "") -> None:
    """Write a tiny wheel laid out like the real one, with a correct RECORD unless told otherwise.

    Args:
        path: the file to write; its version names the .dist-info folder.
        extra: more files, name to content; they are in RECORD too.
        record: lines added to RECORD.
        link: name of an entry that is a symbolic link.
    """
    dist_info = "-".join(path.name.split("-")[:2]) + ".dist-info"
    files = {
        "onnxruntime/__init__.py": "import os\n",
        "onnxruntime/capi/lib.so": "code",
        "onnxruntime/datasets/__init__.py": "",
        "onnxruntime/datasets/sigmoid.onnx": "a sample",
        f"{dist_info}/METADATA": "Name: onnxruntime-gpu\n",
        **(extra or {}),
    }
    lines = []
    for name, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).decode().rstrip("=")
        lines.append(f"{name},sha256={digest},{len(text)}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (0o120777 if name == link else 0o100775 if name.endswith(".so") else 0o100664) << 16
            z.writestr(info, text)
        z.writestr(f"{dist_info}/RECORD", "".join(lines) + f"{dist_info}/RECORD,,\n" + record)


def _wheel_env(tmp_path: pathlib.Path) -> dict:
    """Build settings with tiny wheels in place of the real ones, "downloaded" from files.

    Args:
        tmp_path: pytest temp dir.

    Returns:
        Environment for build.sh.
    """
    for name, (version, *_) in WHEELS.items():
        source = tmp_path / "pypi" / _wheel_name(version)
        if not source.exists():
            _write_wheel(source)
        conf = (REPO / f"deploy/carry/wheel-{name}.conf").read_text()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        conf = re.sub(r"(?m)^WHEEL_URL=.*", f"WHEEL_URL={source.as_uri()}", conf)
        conf = re.sub(r"(?m)^WHEEL_SHA256=.*", f"WHEEL_SHA256={digest}", conf)
        (tmp_path / f"wheel-{name}.conf").write_text(conf)
    return {
        **os.environ,
        "CARRY_DIST": str(tmp_path / "dist"),
        "CARRY_LOGS": str(tmp_path / "logs"),
        "CARRY_ALLOW_DIRTY": "1",
        "CARRY_WHEEL_CONFS": str(tmp_path),
        "CARRY_WHEELS": str(tmp_path / "wheels"),
    }


def _build(tmp_path: pathlib.Path, head: str = "") -> subprocess.CompletedProcess:
    """Run build.sh against this repo into tmp_path.

    Args:
        tmp_path: pytest temp dir (dist/ and logs/ go there).
        head: commit to build, empty for HEAD.

    Returns:
        The completed build.
    """
    env = _wheel_env(tmp_path)
    return subprocess.run(
        ["bash", str(REPO / "deploy/carry/build.sh"), BASE, *([head] if head else [])],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """One build shared by the layout tests.

    Args:
        tmp_path_factory: pytest factory for a module-wide temp dir.

    Returns:
        The temp dir holding dist/ and logs/.

    Raises:
        AssertionError: the build failed.
    """
    tmp = tmp_path_factory.mktemp("carry")
    r = _build(tmp)
    if r.returncode != 0:
        raise AssertionError(r.stdout + r.stderr)
    return tmp


def test_kit_holds_exactly_the_contract_files(built: pathlib.Path):
    """kit/ has run.sh, the payload and SHA256SUMS covering every other file.

    Args:
        built: the shared build.
    """
    kit = built / "dist" / NAME / "kit"
    files = sorted(str(p.relative_to(kit)) for p in kit.rglob("*") if p.is_file())
    assert files == sorted(
        [
            "run.sh",
            "site.sh",
            "code.tar",
            "VERSION",
            "CARRY",
            "BASE",
            "known_code.txt",
            "identify_commit.py",
            "gpu_package.py",
            "gpu_trial.py",
            "gpu_swap.py",
            *(f"wheels/onnxruntime_gpu-{version}-cp312-linux_x86_64.tar.gz" for version, *_ in WHEELS.values()),
            *(f"wheels/{name}.conf" for name in WHEELS),
            "SHA256SUMS",
        ]
    ), files
    listed = {}
    for line in (kit / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        listed[name.lstrip("*")] = h
    assert set(listed) == set(files) - {"SHA256SUMS"}
    for name, h in listed.items():
        assert hashlib.sha256((kit / name).read_bytes()).hexdigest() == h, name
    assert (kit / "CARRY").read_text() == f"traffic-ai {BASE} -> {HEAD}\n"
    assert (kit / "VERSION").read_text().startswith(HEAD + " ")


def test_code_tar_is_the_runtime_code_without_mac_junk(built: pathlib.Path):
    """code.tar: main.py, utils/, the probe and runtime.env from HEAD; no ._* or .DS_Store.

    Args:
        built: the shared build.
    """
    with tarfile.open(built / "dist" / NAME / "kit" / "code.tar") as t:
        names = [n.removeprefix("./") for n in t.getnames()]
        main = t.extractfile("./main.py").read()
    assert {
        "main.py",
        "runtime.env",
        "scripts/gpu_residency_probe.py",
        "utils/gpu_admission.py",
    } <= set(names)
    assert not [
        n for n in names if "/._" in n or n.startswith("._") or n.endswith(".DS_Store")
    ], names
    head_main = subprocess.run(
        ["git", "-C", str(REPO), "show", "HEAD:main.py"], capture_output=True, check=True
    ).stdout
    assert main == head_main


def test_base_and_known_code_identify_the_base(built: pathlib.Path):
    """BASE names 6ec8b18 and its code twin a29522e; known_code has a29522e's real file hashes.

    Args:
        built: the shared build.
    """
    kit = built / "dist" / NAME / "kit"
    assert (kit / "BASE").read_text().split() == [BASE, "a29522e"]
    rows = [line.split() for line in (kit / "known_code.txt").read_text().splitlines()]
    twin = {p: h for c, p, h in rows if c == "a29522e"}
    blob = subprocess.run(
        ["git", "-C", str(REPO), "show", "a29522e:main.py"],
        capture_output=True,
        check=True,
    ).stdout
    assert twin["main.py"] == hashlib.sha256(blob).hexdigest()
    assert "utils/traffic_analysis.py" in twin and "utils/gpu_admission.py" not in twin
    assert "tracking/sort.py" in twin and "tracking/deep_sort/deep_sort.py" in twin
    assert not [p for p in twin if p.startswith("tracking/") and not p.endswith(".py")], twin
    assert {c for c, _, _ in rows} >= {
        "a29522e",
        _git("log", "-1", "--format=%h", "--abbrev=7", "--", "main.py", "utils", "tracking"),
    }


def test_build_log_says_packages_ok_and_why(built: pathlib.Path):
    """httpx>=0.28.1 is new in requirements.txt, but 6ec8b18's uv.lock already pins httpx 0.28.1.

    Args:
        built: the shared build.
    """
    log = (built / "logs" / f"{NAME}.build.log").read_text()
    assert "PACKAGES OK" in log.splitlines(), log
    assert (
        f"new in requirements.txt: httpx>=0.28.1; {BASE}'s uv.lock already pins httpx 0.28.1" in log
    ), log


def test_build_lets_the_cuda_onnxruntime_be_missing_on_site(built: pathlib.Path):
    """onnxruntime-gpu does not stop a carry: the kit brings the wheel, and without it the code uses the CPU.

    Args:
        built: the shared build.
    """
    log = (built / "logs" / f"{NAME}.build.log").read_text()
    lines = [line for line in log.splitlines() if line.startswith("OPTIONAL")]
    assert lines and all("onnxruntime-gpu" in line for line in lines), log
    assert all(_wheel_name(version) in lines[0] for version, *_ in WHEELS.values()) and "installs one only when" in log, log
    assert "MISSING" not in log


def test_build_never_overwrites_a_carry(built: pathlib.Path):
    """A second build of the same name stops and leaves the first kit as it was.

    Args:
        built: the shared build.
    """
    sums = (built / "dist" / NAME / "kit" / "SHA256SUMS").read_text()
    r = _build(built)
    assert r.returncode != 0 and "never overwriting" in r.stderr
    assert (built / "dist" / NAME / "kit" / "SHA256SUMS").read_text() == sums


STEPS = re.search(r'(?m)^steps="(.*)"$', (REPO / "deploy/carry/rehearse_native.sh").read_text()).group(1).split()


def _rehearsal_log(built: pathlib.Path) -> pathlib.Path:
    """A rehearsal log naming the built kit, as rehearse.sh writes it.

    Args:
        built: the shared build.

    Returns:
        Its path.
    """
    kit_id = hashlib.sha256(
        (built / "dist" / NAME / "kit" / "SHA256SUMS").read_bytes()
    ).hexdigest()
    untested = (REPO / "deploy/carry/untested.txt").read_text().splitlines()
    rl = built / "logs" / f"{NAME}.rehearsal.log"
    rl.write_text(
        "\n".join(
            [f"KIT_ID {kit_id}", "BOX 222", "DATE 2026-12-16", "GATE same as AI-03: x"]
            + [f"PASS {s}" for s in STEPS]
            + [f"UNTESTED {u}" for u in untested]
        )
        + "\n"
    )
    return rl


def _package(built: pathlib.Path) -> subprocess.CompletedProcess:
    """Run package.sh on the shared build.

    Args:
        built: the shared build.

    Returns:
        The completed packaging.
    """
    env = {
        **os.environ,
        "CARRY_DIST": str(built / "dist"),
        "CARRY_LOGS": str(built / "logs"),
    }
    return subprocess.run(
        ["bash", str(REPO / "deploy/carry/package.sh"), NAME],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_package_refuses_an_unrehearsed_kit(built: pathlib.Path):
    """No rehearsal log for this kit: no READMEs, no zip.

    Args:
        built: the shared build.
    """
    rl = built / "logs" / f"{NAME}.rehearsal.log"
    rl.unlink(missing_ok=True)
    r = _package(built)
    assert r.returncode != 0 and "rehearse this kit first" in r.stderr
    rl.write_text(
        "KIT_ID 0000\nBOX 222\nPASS install\nPASS health\nPASS rollback\nPASS rerun\n"
    )
    r = _package(built)
    assert r.returncode != 0 and "is for another kit" in r.stderr
    assert not (built / "dist" / f"{NAME}.zip").exists()


def test_package_refuses_a_rehearsal_that_failed_or_skipped_a_step(built: pathlib.Path):
    """A FAIL at the very end counts, however many steps passed before it; so does each missing PASS and the gate.

    Args:
        built: the shared build.
    """
    rl = _rehearsal_log(built)
    good = rl.read_text()
    bad = {"has a FAIL": good + "FAIL gpu-cu12: FAIL health: the API is down at the end\n", "true to the site": good.replace("GATE ", "")}
    bad |= {f"lacks PASS {s}": good.replace(f"PASS {s}\n", "") for s in STEPS}
    for words, text in bad.items():
        rl.write_text(text)
        r = _package(built)
        assert r.returncode != 0 and words in r.stderr, words + r.stdout + r.stderr
        assert not (built / "dist" / f"{NAME}.zip").exists()
    assert {"check", "dropped-session", "rerun", "reboot", "rollback", "rollback-under-systemd"} <= set(STEPS)


def test_package_writes_readmes_that_hold_the_contract(built: pathlib.Path):
    """READMEs: both shas, the DONE line, STOP/DỪNG, the same commands, every untested item, <= 80 columns.

    Args:
        built: the shared build.
    """
    _rehearsal_log(built)
    r = _package(built)
    assert r.returncode == 0, r.stdout + r.stderr
    out = built / "dist" / NAME
    en = (out / "README.txt").read_text()
    vi = (out / "README-vi.txt").read_text()
    for text in (en, vi):
        assert BASE in text and HEAD in text
        assert f">>> DONE: traffic-ai {BASE} -> {HEAD}" in text
        assert not re.search(r"@[A-Z_]+@", text)
        assert max(len(line) for line in text.splitlines()) <= 80
        assert "./kit" not in text
        assert '"ROLLBACK DID NOT COME BACK HEALTHY"' in text and '"ROLLBACK" ' not in text
        assert '"This step HAD changed the API"' in text
        assert "GPU PACKAGE NOT INSTALLED" in text and "fpo_device=cuda:0 fpo_cpu_fallback=false" in text
        lines = [line.strip() for line in text.splitlines()]
        typed = [i for i, line in enumerate(lines) if re.match(r"(APPDIR=<folder> )?bash kit/run\.sh", line)]
        assert len(typed) == 7 and all(lines[i - 1] == f"cd ~/{NAME}" for i in typed), "each command must work from a new login"
        for words in ("NOT TESTED WITH AN IMAGE", "START AT BOOT IS NOT SET UP YET", "keeps no file permissions", "NO SAFE OPTION"):
            assert words in text, words
    assert "STOP" in en and "DỪNG" in vi
    pattern = r"bash kit/run\.sh(?: [a-z]+)?"
    commands = set(re.findall(pattern, en))
    assert commands == set(re.findall(pattern, vi)) and "bash kit/run.sh probe" in commands
    for item in (REPO / "deploy/carry/untested.txt").read_text().splitlines():
        assert item in en, item
    for item in (REPO / "deploy/carry/untested-vi.txt").read_text().splitlines():
        assert item in vi, item
    assert (
        "-v /tmp/tts-gpu0.lock:/tmp/tts-gpu0.lock" in en
        and "brings the old code back and loses the GPU package" in en
        and "đưa code cũ trở lại và mất gói GPU" in vi
    )
    assert (built / "dist" / f"{NAME}.zip").exists()
    line = (built / "dist" / f"{NAME}.zip.sha256").read_text().split()
    assert line[1] == f"{NAME}.zip"
    assert (
        line[0]
        == hashlib.sha256((built / "dist" / f"{NAME}.zip").read_bytes()).hexdigest()
    )


def test_package_readmes_say_which_gpu_round_passed(built: pathlib.Path):
    """A round the log says passed is named as passed and leaves the probe list; the others stay on it.

    Args:
        built: the shared build.
    """
    rl = _rehearsal_log(built)
    en_items = (REPO / "deploy/carry/untested.txt").read_text().splitlines()
    vi_items = (REPO / "deploy/carry/untested-vi.txt").read_text().splitlines()
    cu12 = next(i for i, item in enumerate(en_items) if item.startswith("GPU round cu12"))
    cu13 = next(i for i, item in enumerate(en_items) if item.startswith("GPU round cu13"))
    rl.write_text(rl.read_text().replace(f"UNTESTED {en_items[cu12]}", "PASS gpu-cu12 on box 222"))
    for old in (built / "dist").glob(f"{NAME}.zip*"):
        old.unlink()
    r = _package(built)
    assert r.returncode == 0, r.stdout + r.stderr
    for readme, items, passed in (
        ("README.txt", en_items, "GPU round cu12 PASSED on box 222"),
        ("README-vi.txt", vi_items, "Vòng GPU cu12 ĐẠT trên box 222"),
    ):
        text = (built / "dist" / NAME / readme).read_text()
        assert passed in text and items[cu12] not in text and items[cu13] in text


STUB_SITE = """#!/usr/bin/env bash
echo "site.sh $* ME=$SITE_ME"
mkdir -p "$(dirname "$0")/logs"; echo "log of $1" > "$(dirname "$0")/logs/$1-x.log"
exit "${STUB_RC:-0}"
"""


def _run(tmp_path: pathlib.Path, *args: str, rc: str = "0") -> tuple:
    """Run kit/run.sh from a carry folder whose site.sh only reports how it was called.

    Args:
        tmp_path: pytest temp dir.
        *args: run.sh arguments.
        rc: exit code the stand-in site.sh returns.

    Returns:
        (completed process, kit dir).
    """
    kit = tmp_path / "carry" / "kit"
    kit.mkdir(parents=True, exist_ok=True)
    (kit / "run.sh").write_text((REPO / "deploy/carry/run.sh").read_text())
    (kit / "site.sh").write_text(STUB_SITE.replace("\n", '\n[ "$1" != may-run ] || exit 0\n', 1))
    (kit / "CARRY").write_text("traffic-ai 6ec8b18 -> abc1234\n")
    (kit / "SHA256SUMS").write_text("")
    r = subprocess.run(
        ["bash", "kit/run.sh", *args],
        cwd=kit.parent,
        env={**os.environ, "STUB_RC": rc},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r, kit


def test_run_sh_rejects_an_unknown_command(tmp_path: pathlib.Path):
    """Only the six commands; anything else prints the usage and changes nothing.

    Args:
        tmp_path: pytest temp dir.
    """
    r, kit = _run(tmp_path, "install")
    assert r.returncode == 2 and "bash kit/run.sh rollback" in r.stdout
    assert not list(kit.glob("results-*"))


def test_run_sh_defaults_to_plan_and_names_itself_in_advice(tmp_path: pathlib.Path):
    """No argument = plan; site.sh's advice must name `bash kit/run.sh`, the command typed.

    Args:
        tmp_path: pytest temp dir.
    """
    r, _ = _run(tmp_path)
    assert "site.sh plan ME=bash kit/run.sh" in r.stdout, r.stdout


def test_run_sh_writes_one_results_file_and_keeps_the_exit_code(tmp_path: pathlib.Path):
    """Every command ends with kit/results-<host>-<time>.tar.gz holding logs and notes.txt.

    Args:
        tmp_path: pytest temp dir.
    """
    kit = tmp_path / "carry" / "kit"
    kit.mkdir(parents=True)
    (kit / "notes.txt").write_text("fan noise\n")
    r, kit = _run(tmp_path, "status", rc="3")
    assert r.returncode == 3
    results = list(kit.glob("results-*.tar.gz"))
    assert (
        len(results) == 1 and f"Results file (bring it home): {results[0]}" in r.stdout
    ), r.stdout
    with tarfile.open(results[0]) as t:
        names = t.getnames()
        facts = [n for n in names if n.startswith("logs/facts-status-")]
        text = t.extractfile(facts[0]).read().decode()
    assert "notes.txt" in names and "logs/status-x.log" in names
    assert (
        "kit: traffic-ai 6ec8b18 -> abc1234" in text and "step status exit 3 in" in text
    )


def test_build_takes_the_code_from_an_explicit_head(tmp_path: pathlib.Path):
    """`build.sh <base> <head>`: the name, VERSION and code.tar follow <head>, not the checkout.

    Args:
        tmp_path: pytest temp dir.
    """
    r = _build(tmp_path, "f534a0d")
    assert r.returncode == 0, r.stdout + r.stderr
    kit = tmp_path / "dist" / f"traffic-ai-update-{BASE}-to-f534a0d" / "kit"
    assert (kit / "VERSION").read_text().startswith("f534a0d ")
    with tarfile.open(kit / "code.tar") as t:
        names = [n.removeprefix("./") for n in t.getnames()]
    assert "utils/idle_worker.py" in names and "utils/gpu_admission.py" not in names


def _conf(path: pathlib.Path) -> dict:
    """Read a KEY=value file the way the scripts do.

    Args:
        path: the file.

    Returns:
        Its values.
    """
    lines = path.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def test_wheel_confs_pin_the_approved_wheels():
    """The exact PyPI files, the needs their tags and builds state, and the CUDA 13 one as in uv.lock."""
    assert _conf(REPO / "deploy/carry/carry.conf")["WHEELS"].strip('"').split() == list(WHEELS)
    assert {p.name for p in (REPO / "deploy/carry").glob("wheel*.conf")} == {f"wheel-{name}.conf" for name in WHEELS}
    for name, (version, cuda, sha256) in WHEELS.items():
        conf = _conf(REPO / f"deploy/carry/wheel-{name}.conf")
        assert conf["WHEEL"] == _wheel_name(version) and conf["WHEEL_URL"].endswith("/" + conf["WHEEL"])
        assert conf["WHEEL_SHA256"] == sha256
        assert conf["PACKAGE"] == f"onnxruntime_gpu-{version}-cp312-linux_x86_64.tar.gz"
        assert (conf["NEEDS_PYTHON"], conf["NEEDS_MACHINE"]) == ("3.12", "x86_64")
        assert (conf["NEEDS_GLIBC"], conf["NEEDS_CUDA"]) == ("2.28", cuda)
    lock = (REPO / "uv.lock").read_text()
    assert f'{WHEEL}", hash = "sha256:{WHEELS["cp312-cu13"][2]}"' in lock


def test_build_fetches_the_wheel_once_and_checks_it_every_time(tmp_path: pathlib.Path):
    """A cached wheel is reused; a damaged one is fetched again; a wrong download stops the build.

    Args:
        tmp_path: pytest temp dir.
    """
    env = _wheel_env(tmp_path)
    source, cached = tmp_path / "pypi" / WHEEL, tmp_path / "wheels" / WHEEL
    good = source.read_bytes()

    def build() -> subprocess.CompletedProcess:
        """Build into an empty dist folder.

        Returns:
            The completed build.
        """
        for p in (tmp_path / "dist").glob("*"):
            p.rename(tmp_path / f"old-{len(list(tmp_path.iterdir()))}")
        return subprocess.run(
            ["bash", str(REPO / "deploy/carry/build.sh"), BASE], env=env, capture_output=True, text=True, timeout=300
        )

    r = build()
    assert r.returncode == 0 and cached.read_bytes() == good, r.stdout + r.stderr
    source.write_bytes(b"not reachable any more")
    r = build()
    assert r.returncode == 0, r.stdout + r.stderr
    cached.write_bytes(b"damaged")
    r = build()
    assert r.returncode != 0 and "does not match its pinned sha256" in r.stderr, r.stdout + r.stderr
    assert not list((tmp_path / "dist").glob("*/kit/SHA256SUMS")) and not cached.exists()


def test_the_package_tar_holds_the_wheel_for_root_and_no_model_file(built: pathlib.Path):
    """Owner 0:0, no write bit for others, runnable files stay runnable, nothing but the two folders.

    The samples named *.onnx stay behind, and RECORD no longer lists them: a carry brings no model.

    Args:
        built: the shared build.
    """
    with tarfile.open(built / "dist" / NAME / "kit" / "wheels" / PACKAGE) as t:
        members = {m.name: m for m in t.getmembers()}
        record = t.extractfile(f"{DIST_INFO}/RECORD").read().decode()
        assert t.extractfile("onnxruntime/__init__.py").read() == b"import os\n"
    files = {
        "onnxruntime/__init__.py": 0o644,
        "onnxruntime/capi/lib.so": 0o755,
        "onnxruntime/datasets/__init__.py": 0o644,
        f"{DIST_INFO}/METADATA": 0o644,
        f"{DIST_INFO}/RECORD": 0o644,
    }
    folders = {"onnxruntime": 0o755, "onnxruntime/capi": 0o755, "onnxruntime/datasets": 0o755, DIST_INFO: 0o755}
    assert {n: m.mode for n, m in members.items() if m.isreg()} == files
    assert {n: m.mode for n, m in members.items() if m.isdir()} == folders
    assert len(members) == len(files) + len(folders)
    assert {(m.uid, m.gid) for m in members.values()} == {(0, 0)}
    assert {line.split(",")[0] for line in record.splitlines()} == set(files)


def test_the_same_wheel_always_makes_the_same_package(tmp_path: pathlib.Path):
    """Two runs, two folders, one checksum.

    Args:
        tmp_path: pytest temp dir.
    """
    _write_wheel(tmp_path / WHEEL)
    outs = [tmp_path / n / PACKAGE for n in ("a", "b")]
    for out in outs:
        out.parent.mkdir()
        r = _pack(tmp_path / WHEEL, out)
        assert r.returncode == 0, r.stdout + r.stderr
    assert outs[0].read_bytes() == outs[1].read_bytes()


def _pack(wheel: pathlib.Path, out: pathlib.Path) -> subprocess.CompletedProcess:
    """Run pack_wheel.sh.

    Args:
        wheel: the wheel.
        out: the tar to write.

    Returns:
        The completed run.
    """
    return subprocess.run(
        ["bash", str(REPO / "deploy/carry/pack_wheel.sh"), str(wheel), str(out)],
        capture_output=True, text=True, timeout=60,
    )


@pytest.mark.parametrize(
    ("wheel", "words"),
    [
        ({"extra": {"setup.py": ""}}, "setup.py"),
        ({"extra": {"onnxruntime_gpu-1.27.0.data/scripts/tool": ""}}, "onnxruntime_gpu-1.27.0.data"),
        ({"extra": {"../planted": ""}}, "../planted"),
        ({"extra": {"onnxruntime/../../planted": ""}}, "onnxruntime/../../planted"),
        ({"extra": {"/tmp/planted": ""}}, "/tmp/planted"),
        ({"extra": {"onnxruntime/a b": ""}}, "onnxruntime/a b"),
        ({"extra": {"onnxruntime/link": "/etc"}, "link": "onnxruntime/link"}, "link"),
        ({"record": "onnxruntime/__init__.py,sha256=AAAA,10\n"}, "onnxruntime/__init__.py"),
        ({"record": "onnxruntime/gone.py,sha256=AAAA,10\n"}, "onnxruntime/gone.py"),
    ],
    ids=["other file", "data folder", "parent", "hidden parent", "absolute", "odd name", "link", "wrong hash", "missing file"],
)
def test_a_wheel_with_anything_unexpected_makes_no_package(tmp_path: pathlib.Path, wheel: dict, words: str):
    """A path outside the two folders, a link, or a file that is not what RECORD says: refused by name.

    Args:
        tmp_path: pytest temp dir.
        wheel: how it differs from a good one.
        words: what the message names.
    """
    _write_wheel(tmp_path / WHEEL, **wheel)
    r = _pack(tmp_path / WHEEL, tmp_path / PACKAGE)
    assert r.returncode != 0 and words in r.stderr and "pack_wheel:" in r.stderr, r.stdout + r.stderr
    assert not (tmp_path / PACKAGE).exists() and not (tmp_path.parent / "planted").exists()


def test_a_file_that_record_does_not_list_makes_no_package(tmp_path: pathlib.Path):
    """A file slipped into the wheel after RECORD was written.

    Args:
        tmp_path: pytest temp dir.
    """
    _write_wheel(tmp_path / WHEEL)
    with zipfile.ZipFile(tmp_path / WHEEL, "a") as z:
        z.writestr("onnxruntime/extra.py", "")
    r = _pack(tmp_path / WHEEL, tmp_path / PACKAGE)
    assert r.returncode != 0 and "onnxruntime/extra.py" in r.stderr, r.stdout + r.stderr
    assert not (tmp_path / PACKAGE).exists()
