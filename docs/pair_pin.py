"""Pin the exact files in a private, quiescent original/ and fitq/ pair.

Use a trusted publisher's pin on every worker. Keep the pin and any sums
outside ROOT. Separately verify and load the models with stock Fitq tools.
A matching inventory establishes byte identity, not model validity.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


INDEX = "model.safetensors.index.json"
BASENAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
REQUIRED = {"original": {"config.json"}, "fitq": {"fitq_manifest.json", INDEX}}


def _no_follow(path, flags):
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _layout(path, names):
    folder = path.name
    missing = REQUIRED[folder] - names
    if missing:
        raise ValueError(f"missing {folder}/{min(missing)}")
    weights = {name for name in names if name.endswith(".safetensors")}
    if INDEX not in names:
        if weights != {"model.safetensors"}:
            raise ValueError("expected one original/model.safetensors or an indexed set")
        return
    try:
        with open(path / INDEX, encoding="utf-8", opener=_no_follow) as stream:
            index = json.load(stream, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid JSON in {folder}/{INDEX}") from exc
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(v, str) for v in mapping.values()):
        raise ValueError(f"invalid weight_map in {folder}/{INDEX}")
    # Compare names only. Never open paths supplied by an index.
    if set(mapping.values()) != weights:
        raise ValueError(f"indexed weights differ from local files in {folder}")


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_nlink, info.st_mtime_ns, info.st_ctime_ns)


def _snapshot(root, *, validate_layout):
    directories = {}
    files = {}
    for folder in ("", *REQUIRED):
        path = root / folder
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"expected a real directory at {path}")
        directories[folder] = _stamp(info)
        names = set(os.listdir(path))
        if not folder:
            if names != REQUIRED.keys():
                raise ValueError("ROOT must contain exactly original/ and fitq/")
            continue
        for name in names:
            if not BASENAME.fullmatch(name) or ".." in name or name.endswith("."):
                raise ValueError(f"unsupported filename {name!r}")
            info = (path / name).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"expected a regular file with one link at {folder}/{name}")
            files[f"{folder}/{name}"] = _stamp(info)
        if validate_layout:
            _layout(path, names)
    return directories, files


def _digest(path, expected):
    digest = hashlib.sha256()
    with open(path, "rb", opener=_no_follow) as stream:
        if _stamp(os.fstat(stream.fileno())) != expected:
            raise ValueError(f"{path} changed before reading")
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def sums(root):
    before = _snapshot(root, validate_layout=True)
    files = before[1]
    lines = []
    for name in sorted(files):
        digest = _digest(root / name, files[name])
        lines.append(f"{digest}  {name}\n".encode("ascii"))
    if _snapshot(root, validate_layout=False) != before:
        raise ValueError("pair changed during scan")
    return b"".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("pin", "print the SHA-256 digest of the checksum list"),
        ("sums", "write the sorted SHA256SUMS list to stdout"),
        ("check", "fail unless the pair matches the trusted pin"),
    ):
        command = commands.add_parser(name, help=help_text, allow_abbrev=False)
        command.add_argument("root", metavar="ROOT", type=Path)
        if name == "check":
            command.add_argument("--pin", required=True, metavar="HEX")
    args = parser.parse_args()
    if args.command == "check" and not re.fullmatch(r"[0-9a-fA-F]{64}", args.pin):
        parser.error("--pin requires exactly 64 hexadecimal digits")
    try:
        inventory = sums(args.root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"pair_pin: {exc}\n")
    if args.command == "sums":
        sys.stdout.buffer.write(inventory)
    elif args.command == "pin":
        print(hashlib.sha256(inventory).hexdigest())
    elif hashlib.sha256(inventory).hexdigest() != args.pin.lower():
        parser.exit(1, "pair_pin: release pin mismatch\n")


if __name__ == "__main__":
    main()
