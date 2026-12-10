"""GenoEffects CLI. Importing it does not alter sys.path or load models."""
from pathlib import Path

package_dir = Path(__file__).resolve().parent


def __getattr__(name):
    """__version__ is read on first use, so that --help and the other start-up paths do not read package metadata."""
    if name != "__version__":
        raise AttributeError(name)
    if package_dir.parent.name == "science_package" and (package_dir.parents[1] / "pyproject.toml").is_file():
        # A source checkout can coexist with a different installed release.
        import tomllib
        with (package_dir.parents[1] / "pyproject.toml").open("rb") as project:
            return tomllib.load(project)["project"]["version"]
    # The installed release's metadata file is read directly: importing importlib.metadata costs about a tenth of a second.
    import os
    import sys
    for entry in sys.path:
        try:
            names = [name for name in os.listdir(entry or ".") if name.startswith("genoeffects-") and name.endswith(".dist-info")]
        except OSError:
            continue
        for name in sorted(names):
            metadata = Path(entry or ".") / name / "METADATA"
            if metadata.is_file():
                for line in metadata.read_text(encoding="utf-8").splitlines():
                    if line.startswith("Version: "):
                        return line[len("Version: "):].strip()
            break
    from importlib.metadata import version
    return version("genoeffects")
