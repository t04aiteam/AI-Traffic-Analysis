"""Name the commit whose runtime files the running code matches.

Usage: python -c "$(cat identify_commit.py)" <app dir> < known_code.txt

Each stdin line is `<commit> <path> <sha256>`. Prints the commit with the most files
whose hashes all match the files under <app dir>, or an empty line when none match.
"""

import hashlib
import os
import sys
from typing import Optional

app_dir = sys.argv[1]
known_code = {}
for line in sys.stdin:
    commit, path, digest = line.split()
    known_code.setdefault(commit, {})[path] = digest
sha_of_file = {}


def sha(path: str) -> Optional[str]:
    """SHA-256 of a file under the app dir, or None when it cannot be read.

    Args:
        path: path relative to the app dir.

    Returns:
        Hex digest, or None.
    """
    if path not in sha_of_file:
        try:
            with open(os.path.join(app_dir, path), "rb") as f:
                sha_of_file[path] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            sha_of_file[path] = None
    return sha_of_file[path]


matching_commits = [
    commit
    for commit, files in known_code.items()
    if all(sha(path) == digest for path, digest in files.items())
]
print(
    max(matching_commits, key=lambda c: len(known_code[c])) if matching_commits else ""
)
