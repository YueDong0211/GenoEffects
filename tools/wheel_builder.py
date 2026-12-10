"""PEP 517 builder for the interpreted release and packager for its compiled edition."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BUILD = ROOT / "native"
PACKAGE = "oryvia_science/"
CORE = PACKAGE + "_core/"
MANIFEST = CORE + "ORYVIA_SCIENCE_INSTALL.json"
DIST = "genoeffects-0.1.0.dist-info/"
TAG = "cp312-cp312-musllinux_1_2_x86_64"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_python(name, data):
    """Keep method code unchanged and use Python files for discovery, fingerprints and direct examples."""
    text = data.decode("utf-8-sig")
    replacements = {
        CORE+"isolated_entry.py": [("binary=(root/target).with_suffix('.so')","binary=root/target")],
        CORE+"complete_registry.py": [("value + '.so'", "value + '.py'")],
        CORE+"oryvia_core/provenance.py": [("glob('*.so')","glob('*.py')")],
        CORE+"hpc_pipeline.py": [("glob('*.so')","glob('*.py')")],
        CORE+"prediction_design_contract.py": [("with_suffix('.so')","with_suffix('.py')"),
                                              ("Installed native modules","Installed Python modules")],
        PACKAGE+"cli.py": [("    for wrapper in directory.rglob('regional_susie.R'):",
                             "    if not (CORE / 'genoeffects_r_native.so').is_file():\n        return\n"
                             "    for wrapper in directory.rglob('regional_susie.R'):")],
    }
    for old,new in replacements.get(name, ()):
        if old not in text: raise ValueError(f"Unrecognised source profile in {name}")
        text = text.replace(old,new)
    if "\ndef _native_entry():" in text:
        text += "\n\nif __name__ == '__main__':\n    _native_entry()\n"
    return text.encode("utf-8")


def assemble(output, compiled):
    interpreted = compiled is None
    tag = "py3-none-any" if interpreted else TAG
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    metadata_dir = BUILD / "wheel-metadata"
    reference = list(csv.reader((metadata_dir/"reference-RECORD.csv").read_text().splitlines()))
    modules = json.loads((BUILD/"modules.json").read_bytes())
    entries = {}
    manifest = json.loads((SRC/MANIFEST).read_bytes())
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    distribution = f"genoeffects-{version}.dist-info/"
    routes = {CORE+x["source"] for x in json.loads((BUILD/"r-routes.json").read_bytes())}
    bridge_name = CORE+"genoeffects_r_native.so"
    if not interpreted:
        bridge = (compiled/"rgen/genoeffects_r_native.so").read_bytes()
    for name,_,_ in reference:
        if name in {DIST+"RECORD", MANIFEST}:
            continue
        if name == bridge_name:
            if interpreted: continue
            data = bridge
        elif name in modules:
            if interpreted:
                name = modules[name]["source"]
                data = source_python(name,(SRC/name).read_bytes())
            else:
                data = (compiled/"compiled"/name).read_bytes()
        elif name in routes and not interpreted:
            rel = name.removeprefix(CORE)
            raw = (BUILD/"r-loaders"/rel).read_bytes()
            data = raw.replace(b"280856fcfda43212c2d4a1965f4b72b2c5d564da1bf8349a9b1e68f387ccc8d3", digest(bridge).encode())
        elif name.startswith(DIST+"licenses/"):
            licence = name.removeprefix(DIST+"licenses/")
            if licence == "LICENSE.nature-skills":
                licence = "publication_support/"+licence
            data = (SRC/CORE/licence).read_bytes()
        elif name.startswith(DIST):
            data = (metadata_dir/name.removeprefix(DIST)).read_bytes()
        else:
            data = (SRC/name).read_bytes()
        if interpreted:
            if name in (CORE+"LICENSE",DIST+"licenses/LICENSE"):
                data = (ROOT/"LICENSE").read_bytes()
            elif name == CORE+"CITATION.cff":
                data = (ROOT/"CITATION.cff").read_bytes()
            elif name == CORE+"native_imports.json":
                data = data.replace(b'.so"',b'.py"')
            elif name == DIST+"WHEEL":
                data = b"Wheel-Version: 1.0\nGenerator: GenoEffects source builder\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
            elif name == DIST+"METADATA":
                data = data.replace(b"Native Linux toolkit",b"Python source toolkit")
        entries[name] = data
    maintenance = (SRC / PACKAGE / "maintenance.py").read_bytes()
    entries[PACKAGE+"maintenance.py"] = maintenance
    for group,prefix in (("files",CORE),("frontend_files",PACKAGE)):
        group_entries=[]
        for original in manifest[group]:
            n = prefix+original["path"]
            if interpreted and n in modules:
                n = modules[n]["source"]
            if n not in entries: continue
            member = entries[n]
            group_entries.append({"path":n.removeprefix(prefix),"bytes":len(member),"sha256":digest(member)})
        if group == "frontend_files":
            group_entries.append({"path":"maintenance.py","bytes":len(maintenance),"sha256":digest(maintenance)})
        manifest[group] = group_entries
    if interpreted:
        manifest["documentation_projection"] = "python_source"
        manifest["license"] = "GenoEffects source and binary terms in LICENSE; third-party terms in THIRD_PARTY_NOTICES.md"
    evidence_path = "validation/linux-methods-0.1.0.tsv"
    evidence_bytes = (ROOT / "docs" / evidence_path).read_bytes()
    entries[CORE + evidence_path] = evidence_bytes
    manifest["files"].append({"path": evidence_path, "bytes": len(evidence_bytes), "sha256": digest(evidence_bytes)})
    manifest.update(source_version=version, package_version=version)
    entries[MANIFEST] = json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    metadata = entries[DIST + "METADATA"].replace(b"\nVersion: 0.1.0\n", f"\nVersion: {version}\n".encode(), 1)
    entries[DIST + "METADATA"] = metadata
    entries = {name.replace(DIST, distribution, 1) if name.startswith(DIST) else name: data
               for name, data in entries.items()}
    records=io.StringIO()
    writer=csv.writer(records,lineterminator="\n")
    for name,data in sorted(entries.items()):
        h=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        writer.writerow((name,"sha256="+h,len(data)))
    writer.writerow((distribution+"RECORD","",""))
    entries[distribution+"RECORD"]=records.getvalue().encode()
    result=output/f"genoeffects-{version}-{tag}.whl"
    with tempfile.NamedTemporaryFile(dir=output, suffix=".tmp",delete=False) as handle:
        temp=Path(handle.name)
    try:
        with zipfile.ZipFile(temp,"w") as archive:
            for name,data in sorted(entries.items()):
                entry=zipfile.ZipInfo(name,(2026,12,10,12,0,0))
                entry.create_system=3
                entry.compress_type=zipfile.ZIP_DEFLATED
                entry.external_attr=(0o100755 if name.endswith((".so",".sh")) else 0o100644)<<16
                archive.writestr(entry,data,compresslevel=4)
        os.replace(temp,result)
    finally:
        temp.unlink(missing_ok=True)
    return result


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Build the interpreted wheel using only the Python standard library."""
    return assemble(Path(wheel_directory),None).name


def build_native_wheel(directory, compiled):
    return assemble(directory,compiled)

