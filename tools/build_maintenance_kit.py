"""Build the portable source maintenance kit with the Python standard library."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import tomllib
import zipfile

from wheel_builder import build_wheel


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    output = parser.parse_args().output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    archive = output / f"GenoEffects-{version}-maintenance.zip"
    members = {
        "README.md": ROOT / "tools/maintenance/README.md",
        "install.py": ROOT / "tools/maintenance/install.py",
        "export_observation_summary.py": ROOT / "tools/export_observation_summary.py",
        "genoeffects-maintain.py": ROOT / "src/oryvia_science/maintenance.py",
        "linux-methods-0.1.0.tsv": ROOT / "docs/validation/linux-methods-0.1.0.tsv",
        "LICENSE": ROOT / "LICENSE",
        "CITATION.cff": ROOT / "CITATION.cff",
        "THIRD_PARTY_NOTICES.md": ROOT / "src/oryvia_science/_core/THIRD_PARTY_NOTICES.md",
    }
    with tempfile.TemporaryDirectory(dir=output) as temp:
        wheel = Path(temp) / build_wheel(temp)
        members[wheel.name] = wheel
        sums = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n"
                       for name, path in sorted(members.items()))
        target = Path(temp) / archive.name
        with zipfile.ZipFile(target, "w") as kit:
            for name in sorted([*members, "SHA256SUMS.txt"]):
                info = zipfile.ZipInfo(name, (2026, 12, 10, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_STORED if name.endswith(".whl") else zipfile.ZIP_DEFLATED
                data = sums.encode("ascii") if name == "SHA256SUMS.txt" else members[name].read_bytes()
                kit.writestr(info, data, compresslevel=6)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if archive.exists():
            if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Different content at {archive}. Choose a new output directory.")
        else:
            target.replace(archive)
        print(f"{digest}  {archive.name}")


if __name__ == "__main__":
    main()
