"""Recreate the offline archive from the native wheel and four upstream dependency wheels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel",required=True,type=Path)
    parser.add_argument("--wheelhouse",required=True,type=Path)
    parser.add_argument("--out-dir",required=True,type=Path)
    args=parser.parse_args()
    materials=json.loads((ROOT/"native/offline/inputs.json").read_bytes())
    files={}
    for name,item in materials.items():
        src=item["source"]
        if src=="genoeffects":
            if args.wheel.name != name: raise ValueError("Unexpected product wheel name")
            path=args.wheel
        elif src=="dependency": path=args.wheelhouse/Path(name).name
        else: path=ROOT/src
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=item["sha256"]: raise ValueError(f"Incorrect input for {name}")
        files[name]=data
    files["SHA256SUMS"]="".join(hashlib.sha256(data).hexdigest()+"  "+name+"\n"
                                    for name,data in sorted(files.items())).encode("ascii")
    directory=args.out_dir.resolve()
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory,delete=False) as handle:
        temp=Path(handle.name)
    try:
        with zipfile.ZipFile(temp,"w") as archive:
            for name,data in sorted(files.items()):
                entry=zipfile.ZipInfo(name,(2026,12,10,12,0,0))
                entry.compress_type=zipfile.ZIP_STORED if name.endswith(".whl") else zipfile.ZIP_DEFLATED
                entry.create_system=3
                entry.external_attr=(0o100755 if name=="install.sh" else 0o100644)<<16
                archive.writestr(entry,data)
        os.replace(temp,directory/NAME)
    finally:
        temp.unlink(missing_ok=True)
    with (directory/NAME).open("rb") as handle:print(NAME,hashlib.file_digest(handle,"sha256").hexdigest())


if __name__=="__main__":
    main()

