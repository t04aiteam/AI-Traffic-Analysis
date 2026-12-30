"""Swap the ONNX Runtime of an API that is a plain program, and undo it exactly.

Run by site.sh as the API's user, with the API's own interpreter and only the standard library:
  gpu_swap.py unpack  <package.tar.gz> <side>                    put the new files next to the installed ones
  gpu_swap.py install <record> <side> <version> [<old name>...]  write the record, then swap by renaming
  gpu_swap.py restore <record>                                   put the old files back, compare them, tidy up
  gpu_swap.py discard <side>                                     delete a side folder that holds nothing old

<side> is a folder in site-packages, so every move is a rename on one disk. The old files are only
ever renamed: uv may share them with another venv by hard link, so they are never written to.
The record is on disk before the first rename, so `restore` works from wherever a kill left things.
Exit status: 0 done, 2 the old files are back but differ from the record, 1 failed.
"""

import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile

SIDE_PREFIX = ".traffic-ai-onnx-"


def move(source: str, target: str) -> None:
    """Rename, and never onto something that is there.

    Args:
        source: path to move.
        target: its new path.

    Raises:
        FileExistsError: target exists.
    """
    if os.path.lexists(target):
        raise FileExistsError(f"{target} is in the way")
    os.rename(source, target)


def manifest(folder: str, names: list) -> dict:
    """What the named packages are made of. Python's own caches are left out: any run rewrites them.

    Args:
        folder: the folder that holds them.
        names: files or folders in it.

    Returns:
        Relative path to [mode, size, sha256] for a file, [mode] for a folder, [target] for a link.
        A name that is not there has no entry.
    """
    found = {}
    todo = [n for n in names if os.path.lexists(os.path.join(folder, n))]
    while todo:
        name = todo.pop()
        path = os.path.join(folder, name)
        info = os.lstat(path)
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISLNK(info.st_mode):
            found[name] = [os.readlink(path)]
        elif stat.S_ISDIR(info.st_mode):
            found[name] = [mode]
            todo += [
                os.path.join(name, n) for n in os.listdir(path) if n != "__pycache__"
            ]
        elif not name.endswith(".pyc"):
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                while block := f.read(1 << 20):
                    digest.update(block)
            found[name] = [mode, info.st_size, digest.hexdigest()]
    return found


def discard(side: str) -> None:
    """Delete a side folder. One that still holds old files is the only copy of them: refused.

    Args:
        side: the side folder; it may be gone already.

    Raises:
        RuntimeError: not a side folder, or old files are in it.
    """
    if not os.path.basename(side).startswith(SIDE_PREFIX):
        raise RuntimeError(f"{side} is not a side folder")
    old = os.path.join(side, "old")
    if os.path.isdir(old) and os.listdir(old):
        raise RuntimeError(f"{old} still holds the old package")
    if os.path.isdir(side):
        shutil.rmtree(side)


def unpack(package: str, side: str) -> None:
    """Unpack the kit's package into <side>/new.

    Args:
        package: the .tar.gz that pack_wheel.sh made.
        side: the side folder to make.
    """
    discard(side)
    new = os.path.join(side, "new")
    os.makedirs(new)
    with tarfile.open(package) as t:
        t.extractall(new, filter="data")


def install(record: str, side: str, version: str, old: list) -> None:
    """Record what is there, move it to <side>/old, and move <side>/new in.

    Args:
        record: file to write first.
        side: the side folder, filled by unpack().
        version: the old packages, in words, for the log.
        old: names in site-packages that make up the installed ONNX Runtime.
    """
    site = os.path.dirname(side)
    new = sorted(os.listdir(os.path.join(side, "new")))
    facts = {
        "side": side,
        "version": version,
        "old": old,
        "new": new,
        "manifest": manifest(site, old),
    }
    with open(record + ".part", "w") as f:
        json.dump(facts, f)
        f.flush()
        os.fsync(f.fileno())
    os.rename(record + ".part", record)
    os.mkdir(os.path.join(side, "old"))
    for name in old:
        move(os.path.join(site, name), os.path.join(side, "old", name))
    for name in new:
        move(os.path.join(side, "new", name), os.path.join(site, name))


def restore(record: str) -> bool:
    """Put the old files back, whatever part of install() or restore() ran before.

    An old name that is not in <side>/old was never moved, or is back already.

    Args:
        record: the file install() wrote. It is renamed once the old files are proven back.

    Returns:
        Whether every old file is the same as before.

    Raises:
        OSError: a rename failed; every other name was still tried.
    """
    with open(record) as f:
        facts = json.load(f)
    side, old = facts["side"], facts["old"]
    site, errors = os.path.dirname(side), []

    def put_aside(name: str) -> None:
        """Move what is at a name now out of the way.

        Args:
            name: name in site-packages.
        """
        if os.path.lexists(os.path.join(site, name)):
            n = 0
            while os.path.lexists(target := os.path.join(side, f"aside.{n}.{name}")):
                n += 1
            move(os.path.join(site, name), target)

    for name in old + [n for n in facts["new"] if n not in old]:
        kept = os.path.join(side, "old", name)
        try:
            if name not in old:
                put_aside(name)
            elif os.path.lexists(kept):
                put_aside(name)
                move(kept, os.path.join(site, name))
        except OSError as e:
            errors.append(e)
    if errors:
        raise OSError("; ".join(str(e) for e in errors))
    if manifest(site, old) != facts["manifest"]:
        return False
    discard(side)
    os.rename(record, record + ".restored")
    print(
        f"  ONNX Runtime is back exactly as before: {facts['version'] or 'not installed'}"
    )
    return True


def main(command: str, *args: str) -> int:
    """Run one command.

    Args:
        command: unpack, install, restore or discard.
        *args: its arguments.

    Returns:
        The exit status.
    """
    os.umask(0o022)
    if command == "restore":
        return 0 if restore(*args) else 2
    if command == "install":
        record, side, version, *old = args
        install(record, side, version, old)
    else:
        {"unpack": unpack, "discard": discard}[command](*args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:]))
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as e:
        print(f"    {type(e).__name__}: {e}")
        sys.exit(1)
