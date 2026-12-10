"""Verify the original Alpine development package and extract its CPython 3.12 headers."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import tarfile

SHA256 = "4dc7d115755a4fe18a8e55f9ac8477b735dc3cf1a2cbc5121b70670d136dbad7"
RUNTIME_SHA256 = "4bd1bf5b980cdf906c04a507258cfae8b44b3070d82b7c4cbf77ef2552bbdb06"
PREFIX = "usr/include/python3.12/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime-apk",type=Path,required=True,help="Matching Alpine python3 package containing the generated target pyconfig.h")
    args = parser.parse_args()
    with args.apk.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest() != SHA256:
            parser.error("The package does not match the SHA-256 for Alpine python3-dev 3.12.16-r0")
    dest = args.output.resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error("Use an empty output directory")
    with tarfile.open(args.apk, mode="r:gz", ignore_zeros=True) as tar:
        headers = {}
        for member in tar:
            if member.isfile() and member.name.startswith(PREFIX):
                relative = PurePosixPath(member.name.removeprefix(PREFIX))
                if relative.is_absolute() or ".." in relative.parts: raise ValueError(relative)
                headers[relative] = tar.extractfile(member).read()
    with args.runtime_apk.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest() != RUNTIME_SHA256:
            parser.error("The runtime package does not match the SHA-256 for Alpine python3 3.12.16-r0")
    with tarfile.open(args.runtime_apk,mode="r:gz",ignore_zeros=True) as tar:
        headers[PurePosixPath("pyconfig.h")] = tar.extractfile(PREFIX+"pyconfig.h").read()
    if len(headers) != 214:
        parser.error("The target header contents are incomplete")
    for relative, data in headers.items():
        path = dest/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle: handle.write(data)
    print(f"Extracted {len(headers)} verified CPython headers.")


if __name__=="__main__":
    main()

