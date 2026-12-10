#!/usr/bin/env python3
"""Preview or remove GenoEffects Linux caches and wheel-owned files.

Runs with the Python standard library. The standalone release copy works with
the versioned offline kit, including environments installed without pip.
"""
import argparse
import base64
import configparser
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import venv
import zipfile
from contextlib import contextmanager, ExitStack
from pathlib import Path


def checked_path(value):
    """Keep lexical paths for identity checks and refuse symlink ancestors."""
    path = Path(os.path.abspath(Path(value).expanduser()))
    for parent in (*reversed(path.parents), path):
        if parent.is_symlink():
            raise ValueError(f"Linked path; left untouched: {parent}")
    return path


@contextmanager
def directory_lock(directory, exclusive):
    """A stable directory inode coordinates newer CLI readers and maintenance."""
    if sys.platform != "linux" or not directory.is_dir():
        yield
        return
    import fcntl
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"An analysis or maintenance operation is using {directory}.") from exc
        yield
    finally:
        os.close(fd)


def process_alive(pid):
    if os.name == "nt":
        from ._core.runscope import pid_alive
        return pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def regular_file(path):
    if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Unexpected special file: {path}")
    return path


def linux_mounts():
    if sys.platform != "linux":
        return set()
    def unescape(value):
        return re.sub(rb"\\([0-7]{3})", lambda match: bytes([int(match[1], 8)]), value)
    lines = Path("/proc/self/mountinfo").read_bytes().splitlines()
    return {Path(os.fsdecode(unescape(line.split()[4]))) for line in lines}


def descendants(directory, mounts):
    if directory.is_symlink() or directory in mounts or os.path.ismount(directory):
        raise ValueError(f"Linked directory or mounted filesystem: {directory}")
    files = []
    for path in directory.iterdir():
        if path.is_symlink() or path in mounts or os.path.ismount(path):
            raise ValueError(f"Linked or mounted member: {path}")
        if path.is_dir():
            files.extend(descendants(path, mounts))
        else:
            files.append(regular_file(path))
    return files


def cache_candidates(state, mounts):
    result = []
    for dirname in ("tmp", "cache"):
        parent = checked_path(state / dirname)
        if not parent.exists():
            continue
        if not parent.is_dir() or parent in mounts or os.path.ismount(parent):
            raise ValueError(f"Unexpected state directory: {parent}")
        for folder in sorted(parent.iterdir()):
            if folder.is_symlink() or not folder.is_dir() or folder in mounts or os.path.ismount(folder):
                continue
            if dirname == "tmp":
                match = re.fullmatch(r"run-([1-9][0-9]*)-[0-9a-f]{8}", folder.name)
                if not match:
                    continue
                pid = int(match[1])
                if pid > 2**31 - 1:
                    continue
                if process_alive(pid):
                    raise ValueError(f"An analysis is running (PID {pid}). Close it before cleaning.")
                metadata = folder / "owner.json"
                if not metadata.is_file() or metadata.is_symlink():
                    continue
                try:
                    owner = json.loads(metadata.read_text(encoding="utf-8"))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(owner, dict) or type(owner.get("pid")) is not int or owner["pid"] != pid or not owner.get("command"):
                    continue
                descendants(folder, mounts)
                result.append(folder)
            elif re.fullmatch(r"[a-f0-9]{32}", folder.name):
                entries = {p.name for p in folder.iterdir()}
                metadata = folder / "meta.json"
                if entries not in ({"meta.json", "genotypes.bin"}, {"meta.json", "genotypes.bed"}):
                    continue
                descendants(folder, mounts)
                try:
                    meta = json.loads(metadata.read_text(encoding="utf-8"))
                except (ValueError, UnicodeError):
                    continue
                if isinstance(meta, dict) and meta.get("schema") == "oryvia.genotype_store.v2":
                    result.append(folder)
    return result


def processes_using(prefix):
    """Also recognise old clients with custom state directories."""
    proc = Path("/proc")
    if not proc.is_dir():
        raise ValueError("Unmounted /proc: cannot check for running analyses.")
    prefix_b = os.fsencode(prefix) + b"/"
    for entry in proc.iterdir():
        if not entry.name.isdecimal() or entry.name == str(os.getpid()):
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
            if any(arg.startswith(prefix_b + b"bin/") or arg.startswith(prefix_b + b"lib/") for arg in arguments[:2]):
                raise ValueError(f"Process {entry.name} is using the selected environment.")
            environment = (entry / "environ").read_bytes().split(b"\0")
            if any(v.startswith(b"GENOEFFECTS_ROOT=" + prefix_b) for v in environment):
                raise ValueError(f"An analysis (PID {entry.name}) is using the selected environment.")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return base64.urlsafe_b64encode(h.digest()).decode("ascii").rstrip("=")


def installed_files(prefix):
    if not prefix.exists():
        return [], set()
    regular_file(prefix / "pyvenv.cfg")
    libs = [p for p in (prefix / "lib").glob("python*/site-packages") if not p.is_symlink()]
    distributions = [p for lib in libs for p in lib.glob("genoeffects-*.dist-info")]
    if not distributions:
        return [], set()
    if len(distributions) != 1:
        raise ValueError("Ambiguous installations in this environment.")
    dist = checked_path(distributions[0])
    site = dist.parent
    meta = regular_file(dist / "METADATA").read_text(encoding="utf-8").splitlines()
    if "Name: genoeffects" not in meta or "Version: 0.1.0" not in meta:
        raise ValueError("This maintenance release supports GenoEffects 0.1.0.")
    record = regular_file(dist / "RECORD")
    runners = {prefix / "bin" / n for n in ("genoeffects", "oryvia-science")}
    owned = site / "oryvia_science"
    files = []
    dirs = set()
    with record.open(encoding="utf-8", newline="") as stream:
        for name, digest, length in csv.reader(stream):
            target = checked_path(site / name)
            if not (target in runners or dist in target.parents or owned in target.parents):
                raise ValueError(f"Unexpected wheel RECORD path: {name}")
            if not target.exists():
                continue
            regular_file(target)
            if target == record:
                continue
            # Pip writes the paths of generated bytecode without content hashes.
            if not digest and target.suffix == ".pyc" and target.parent.name == "__pycache__":
                pass
            elif not digest.startswith("sha256=") or file_digest(target) != digest[7:] or (length and target.stat().st_size != int(length)):
                raise ValueError(f"Installed file changed; retained: {target}")
            files.append(target)
            for parent in target.parents:
                if parent == site or parent == prefix / "bin" or not parent.is_relative_to(site):
                    break
                dirs.add(parent)
    files.append(record)
    dirs.add(dist)
    return files, dirs


def dedicated_files(prefix, kit, mounts):
    """Prove ownership against the original four wheels and the local venv template."""
    if not prefix.exists():
        return [], set()
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Run dedicated removal with the system CPython 3.12 used for installation.")
    kit = checked_path(kit)
    if kit.is_relative_to(prefix):
        raise ValueError("Keep the offline kit outside the environment being removed.")
    with regular_file(kit).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "0b51e0b4788a068fbba59e99240246080e0369777cd196cb534f64d82d56284b":
            raise ValueError("Supply the official GenoEffects 0.1.0 offline ZIP.")
    site = checked_path(prefix / "lib/python3.12/site-packages")
    release = {}
    generated = {}
    launchers = {}
    with zipfile.ZipFile(kit) as kit_zip:
        for wheel in kit_zip.namelist():
            if not wheel.endswith(".whl") or Path(wheel).name.startswith("pip-"):
                continue
            with zipfile.ZipFile(io.BytesIO(kit_zip.read(wheel))) as whl:
                record, = (n for n in whl.namelist() if n.endswith(".dist-info/RECORD"))
                info = (site / record).parent
                assert info.parent == site
                for name, digest, _ in csv.reader(io.StringIO(whl.read(record).decode("utf-8"))):
                    rel = Path(name)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError("Unsupported wheel member.")
                    release[site / rel] = digest.removeprefix("sha256=")
                for name in ("INSTALLER", "REQUESTED", "direct_url.json", "RECORD"):
                    generated[info / name] = name
                entry = info.name + "/entry_points.txt"
                if entry in whl.namelist():
                    config = configparser.ConfigParser(interpolation=None)
                    config.optionxform = str
                    config.read_string(whl.read(entry).decode("utf-8"))
                    for name, value in config["console_scripts"].items() if config.has_section("console_scripts") else ():
                        launchers[prefix / "bin" / name] = value.split(":")
    if not (site / "genoeffects-0.1.0.dist-info/RECORD").is_file():
        raise ValueError("Dedicated removal requires the original installed GenoEffects distribution.")
    files, dirs = [], set()
    with tempfile.TemporaryDirectory(prefix="genoeffects-env-check-") as tmp:
        template = Path(tmp) / prefix.name
        venv.EnvBuilder(with_pip=False, symlinks=(prefix / "bin/python").is_symlink()).create(template)
        allowed_dirs = {prefix}
        for path in (*release, *generated, *launchers):
            allowed_dirs.update(p for p in path.parents if p.is_relative_to(prefix))
        for root, children, names in os.walk(prefix, followlinks=False):
            for name in children + names:
                path = Path(root) / name
                ref = template / path.relative_to(prefix)
                symlink = path.is_symlink()
                if path in mounts or os.path.ismount(path):
                    raise ValueError(f"Mounted filesystem inside installation: {path}")
                if symlink:
                    if not ref.is_symlink() or os.readlink(path) != os.readlink(ref):
                        raise ValueError(f"Unexpected symlink in dedicated environment: {path}")
                elif path.is_dir():
                    if not ref.is_dir() and path not in allowed_dirs and path.name != "__pycache__":
                        raise ValueError(f"Unrecognised directory in dedicated environment: {path}")
                    dirs.add(path)
                    continue
                elif not path.is_file():
                    raise ValueError(f"Unexpected special file in dedicated environment: {path}")
                elif path in generated:
                    mode = generated[path]
                    if mode == "INSTALLER" and path.read_text().strip() != "pip":
                        raise ValueError("This environment was not installed with pip.")
                    if mode == "REQUESTED" and path.stat().st_size:
                        raise ValueError(f"Unexpected contents in pip metadata: {path}")
                    if mode == "direct_url.json":
                        direct = json.loads(path.read_text(encoding="utf-8"))
                        if not isinstance(direct, dict) or not str(direct.get("url", "")).endswith(".whl") or "archive_info" not in direct:
                            raise ValueError(f"Unexpected direct-install metadata: {path}")
                    if mode == "RECORD":
                        with path.open(encoding="utf-8", newline="") as stream:
                            if any(len(row) != 3 for row in csv.reader(stream)):
                                raise ValueError(f"Unexpected installed wheel record: {path}")
                elif path in release:
                    if file_digest(path) != release[path]:
                        raise ValueError(f"Installed file was modified: {path}")
                elif path in launchers:
                    module, obj = launchers[path]
                    if path.stat().st_size > 2048 or (f"from {module.strip()} import {obj.strip()}") not in path.read_text():
                        raise ValueError(f"Unexpected console script: {path}")
                elif path.suffix == ".pyc" and path.parent.name == "__pycache__":
                    src = Path(importlib.util.source_from_cache(str(path)))
                    with path.open("rb") as stream:
                        magic = stream.read(4)
                    if src not in release or magic != importlib.util.MAGIC_NUMBER:
                        raise ValueError(f"Unrecognised bytecode: {path}")
                elif ref.is_file() and not ref.is_symlink():
                    actual = path.read_bytes()
                    expected = ref.read_bytes().replace(os.fsencode(template), os.fsencode(prefix))
                    if path.name == "pyvenv.cfg":
                        actual = b"\n".join(l for l in actual.splitlines() if not l.startswith(b"command = "))
                        expected = b"\n".join(l for l in expected.splitlines() if not l.startswith(b"command = "))
                    if actual != expected:
                        raise ValueError(f"Virtual environment file was modified: {path}")
                else:
                    raise ValueError(f"Unrecognised file in dedicated environment: {path}. Omit --dedicated-kit to remove only GenoEffects.")
                files.append(path)
    dirs.add(prefix)
    return files, dirs


def empty_dirs(paths):
    for directory in sorted(paths, key=lambda x: len(x.parts), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()


def release_space(path):
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def maintain(action, state, prefix, apply, apply_option="--apply", dedicated_kit=None):
    state = checked_path(state)
    if state == state.parent or state == Path.home() or state.is_file():
        raise ValueError(f"Choose the GenoEffects state directory, not {state}.")
    mounts = linux_mounts()
    with ExitStack() as locks:
        locks.enter_context(directory_lock(state, exclusive=apply))
        if action == "uninstall":
            if sys.platform != "linux":
                raise ValueError("The uninstall operation supports Linux virtual environments.")
            prefix = checked_path(prefix)
            if prefix == prefix.parent or prefix == Path.home() or prefix.is_relative_to(state) or state.is_relative_to(prefix):
                raise ValueError("Select distinct installation and state directories.")
            if any(path.is_relative_to(prefix) for path in mounts):
                raise ValueError("The installation contains a mounted filesystem.")
            locks.enter_context(directory_lock(prefix, exclusive=apply))
            processes_using(prefix)
        candidates = cache_candidates(state, mounts)
        files, dirs = [], set()
        if action == "uninstall":
            files, dirs = dedicated_files(prefix, dedicated_kit, mounts) if dedicated_kit else installed_files(prefix)
        elif dedicated_kit:
            raise ValueError("--dedicated-kit is only for uninstall.")
        size = sum(p.lstat().st_size for p in files) + sum(p.stat().st_size for folder in candidates for p in descendants(folder, mounts))
        print(f"{action}: {len(candidates)} owned cache/run directories, {len(files)} installed files, {size:,} logical bytes.")
        for candidate in candidates:
            print(candidate)
        if not apply:
            print(f"Preview only. Add {apply_option} to remove these files.")
            return 0
        # The legacy native client predates directory locks. Recheck its owner markers.
        roots = (state, prefix) if action == "uninstall" else (state,)
        changes = mounts.symmetric_difference(linux_mounts())
        if any(m.is_relative_to(root) for m in changes for root in roots) or cache_candidates(state, mounts) != candidates:
            raise ValueError("The state inventory changed; retry when analyses finish.")
        paths = {state}
        if action == "uninstall":
            processes_using(prefix)
            paths.add(prefix)
        volumes = {}
        for path in sorted(paths):
            probe = path
            while not probe.exists():
                probe = probe.parent
            volumes.setdefault(probe.stat().st_dev, path)
        before = {p: release_space(p) for p in volumes.values()}
        for folder in candidates:
            shutil.rmtree(folder)
        for file in files:
            file.unlink()
        empty_dirs(dirs)
        empty_dirs([state / "cache", state / "tmp"])
        if state.name == ".genoeffects":
            empty_dirs([state])
        for path in sorted(before):
            print(f"Volume containing {path}: {release_space(path) - before[path]:+,} bytes net free-space change.")
        if action == "uninstall" and not dedicated_kit:
            print("Virtual environment, dependencies and independent study files are retained.")
        return 0


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("clean", "uninstall"))
    parser.add_argument("--prefix", type=Path, default=Path.home() / ".local/share/genoeffects-0.1.0", help="Linux virtual environment created by the offline installer or pip.")
    parser.add_argument("--state-dir", type=Path, default=Path.home() / ".genoeffects")
    parser.add_argument("--apply", action="store_true", help="Make the previewed changes.")
    parser.add_argument("--dedicated-kit", metavar="OFFLINE_ZIP", type=Path, help="Also remove an unmodified, dedicated 0.1.0 virtual environment after matching its files to the official kit.")
    opts = parser.parse_args(args)
    try:
        return maintain(opts.action, opts.state_dir, opts.prefix, opts.apply, dedicated_kit=opts.dedicated_kit)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"GenoEffects maintenance: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
