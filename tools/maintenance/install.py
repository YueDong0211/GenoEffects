"""Install the maintenance wheel from the original offline kit into a new Linux environment."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


BASE_ARCHIVE_SHA256 = "0b51e0b4788a068fbba59e99240246080e0369777cd196cb534f64d82d56284b"


def install(archive, target):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        raise ValueError("Use CPython 3.12 on x86-64 musl Linux with the published offline dependencies.")
    wheels = list(Path(__file__).resolve().parent.glob("genoeffects-*-py3-none-any.whl"))
    if len(wheels) != 1:
        raise ValueError("Keep the maintenance wheel and installer in the same directory.")
    archive = archive.resolve(strict=True)
    target = target.expanduser().absolute()
    if not target.parent.is_dir():
        raise ValueError("Create the parent of the installation directory first.")
    if target.exists() or target.is_symlink():
        raise ValueError("Choose a new installation directory.")
    env = {**os.environ, "PIP_NO_CACHE_DIR": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_ARCHIVE_SHA256:
            raise ValueError("The dependency archive does not match the published GenoEffects 0.1.0 offline ZIP.")
        stream.seek(0)
        with zipfile.ZipFile(stream) as kit, tempfile.TemporaryDirectory(prefix="genoeffects-wheelhouse-") as directory:
            filenames = [n for n in kit.namelist() if n.startswith("wheelhouse/") and n.endswith(".whl")]
            for member in filenames:
                with kit.open(member) as source, (Path(directory) / Path(member).name).open("xb") as dest:
                    shutil.copyfileobj(source, dest)
            pip, = Path(directory).glob("pip-*.whl")
            # mkdir is exclusive. A failed operation may clean only the target this run created.
            target.mkdir()
            try:
                subprocess.run([sys.executable, "-I", "-m", "venv", "--without-pip", str(target)], check=True)
                python = target / "bin/python"
                subprocess.run([python, "-m", "pip", "install", "--no-compile", "--no-index",
                                "--find-links", directory, str(wheels[0])], env={**env, "PYTHONPATH": str(pip)}, check=True)
                subprocess.run([target / "bin/genoeffects", "doctor", "--verify-payload"], check=True,
                               env={k: v for k, v in env.items() if k != "PYTHONPATH"})
            except BaseException:
                shutil.rmtree(target)
                raise
    print(f"Installed command: {target / 'bin/genoeffects'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official GenoEffects 0.1.0 Linux offline ZIP.")
    parser.add_argument("target", type=Path, help="New installation directory.")
    args = parser.parse_args()
    try:
        install(args.archive, args.target)
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
