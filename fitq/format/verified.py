# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Private receipts for a complete scan of one immutable set of files."""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time


FRESH_S = 2.0


def verified_dir():
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache"), "fitq", "verified")


def identity(path, file=None):
    st = path.stat() if file is None else os.fstat(file.fileno())
    return (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def receipt(files, signature, manifest, *, publish=False):
    root = os.environ.get("HXFILE_VERIFIED", verified_dir())
    if not root or len(files) < 2 or not signature:
        return False
    directory = Path(root)
    try:
        if publish:
            directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        st = directory.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            return False
        if publish and (st.st_mode & 0o077):
            os.chmod(directory, 0o700)
            st = directory.lstat()
        if st.st_mode & 0o022 or st.st_uid != os.getuid():
            return False
        now = time.time_ns()
        for path, saved in files.items():
            if (not saved[2] or not saved[5] or now - saved[4] <= FRESH_S * 1e9 or identity(path) != saved):
                return False
        data = json.dumps([2, signature, hashlib.sha256(manifest).hexdigest(), list(files.values())]).encode()
        target = directory / (hashlib.sha256(data).hexdigest() + ".json")
        if not publish:
            with target.open("rb") as f:
                st = os.fstat(f.fileno())
                return st.st_uid == os.getuid() and not st.st_mode & 0o077 and f.read(len(data)+1) == data
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(data)
        try:
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return True
    except (OSError, AttributeError):
        return False
