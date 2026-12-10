"""Assemble the offline companion from verified upstream material. No release binary is modified."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import struct
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

BASE = "https://raw.githubusercontent.com"
BRANCHES = [
    ("3.19", "13.2.1_git20231014-r0", "090e168783a86e5c2ba31fc65921b9715bac62ff"),
    ("3.20", "13.2.1_git20240309-r1", "3f9204e1a873a55c29fcfa8ba42ec8209b264472"),
]
KIT = "GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip"
KIT_SHA = "0b51e0b4788a068fbba59e99240246080e0369777cd196cb534f64d82d56284b"
COMPANION = "GenoEffects-0.1.0-third-party-sources.zip"
SHA = lambda b: hashlib.sha256(b).hexdigest()


def get(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "GenoEffects-upstream-component-verification/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def elf(data):
    shoff = struct.unpack_from("<Q", data, 40)[0]
    entry, count, string_table = struct.unpack_from("<HHH", data, 58)
    hdr = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i*entry) for i in range(count)]
    names_hdr = hdr[string_table]
    names = data[names_hdr[4]:names_hdr[4]+names_hdr[5]]
    sections = {names[h[0]:].split(b"\0",1)[0].decode():data[h[4]:h[4]+h[5]] for h in hdr}
    dynamic = []
    strings = sections[".dynstr"]
    for tag, idx in struct.iter_unpack("<qQ", sections[".dynamic"]):
        keys = {1:"NEEDED", 14:"SONAME", 15:"RPATH", 29:"RUNPATH"}
        if tag in keys:
            dynamic.append([keys[tag],strings[idx:].split(b"\0",1)[0].decode()])
    return {
        "build_id":sections[".note.gnu.build-id"][16:].hex(),
        "code_sections_sha256":{k:SHA(sections[k]) for k in (".text",".rodata",".eh_frame")},
        "dynamic":dynamic, "sha256":SHA(data),
        "compiler":sections.get(".comment",b"").decode().strip("\0"),
    }


def apk(args):
    branch, version, commit, name = args
    url = f"https://dl-cdn.alpinelinux.org/alpine/v{branch}/main/x86_64/{name}-{version}.apk"
    data = get(url)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz", ignore_zeros=True) as tar:
        info = tar.extractfile(".PKGINFO").read().decode()
        if f"commit = {commit}\n" not in info:
            raise ValueError(url)
        binary = next(m for m in tar if m.isfile() and ".so" in m.name and m.size > 1000)
        return dict(apk_url=url, apk_sha256=SHA(data), elf_path=binary.name,
                    alpine_version=version, aports_commit=commit,
                    original_elf=elf(tar.extractfile(binary).read()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    parser.add_argument("notice",type=Path)
    args = parser.parse_args()
    kit = args.release / KIT
    if hashlib.file_digest(kit.open("rb"), "sha256").hexdigest() != KIT_SHA:
        raise ValueError("Unexpected offline kit")
    part = args.release / (COMPANION + ".partial")
    final = args.release / COMPANION
    if part.exists() or final.exists():
        raise FileExistsError("Output already exists")
    records, digests = {}, {}
    pool = concurrent.futures.ThreadPoolExecutor(7)
    with zipfile.ZipFile(part, "x") as out, zipfile.ZipFile(kit) as kit_z:
        def add(path, data, store=False):
            if path in digests:
                raise ValueError(f"Duplicate path {path}")
            entry = zipfile.ZipInfo(path, date_time=(2026,12,10,0,0,0))
            entry.compress_type = zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            out.writestr(entry,data)
            digests[path] = SHA(data)
        add("README.md",args.notice.read_bytes())
        accepted_apks = {}
        jobs = [(a,v,c,n) for a,v,c in BRANCHES for n in ("libgcc","libstdc++","libgfortran","libquadmath")
                if a=="3.19" or n!="libstdc++"]
        for original in pool.map(apk,jobs):
            accepted_apks[original["original_elf"]["build_id"]] = original
        records["alpine_gcc"] = []
        for branch,ver,commit in BRANCHES:
            root = f"alpine/{ver}"
            raw = f"{BASE}/alpinelinux/aports/{commit}/main/gcc/"
            recipe = get(raw+"APKBUILD")
            add(root+"/APKBUILD",recipe)
            entries = re.findall(r"^([0-9a-f]{128})  (\S+)$",recipe.decode(),re.M)
            assert len(entries) >= 36
            def recipe_file(row):
                sha, name = row
                url = f"https://distfiles.alpinelinux.org/distfiles/v{branch}/{name}" if name.endswith(".tar.xz") else raw+name
                data = get(url)
                if hashlib.sha512(data).hexdigest() != sha:
                    raise ValueError(f"Alpine SHA512 mismatch {url}")
                return {"path":root+"/"+name,"sha512":sha,"source_url":url},data
            build_entries = []
            for entry,data in pool.map(recipe_file, entries):
                add(entry["path"],data,store=entry["path"].endswith(".tar.xz"))
                build_entries.append(entry)
            records["alpine_gcc"].append(dict(alpine_branch=branch,version=ver,aports_commit=commit,
                recipe_url=raw+"APKBUILD",recipe_sha256=SHA(recipe),sources=build_entries))
            print("Verified Alpine source and patches",ver,len(entries),flush=True)

        records["runtime_libraries"] = []
        records["wheels"] = []
        checked_openblas = {}
        for path in sorted(kit_z.namelist()):
            if not (path.startswith("wheelhouse/") and path.endswith(".whl")):
                continue
            wheel = kit_z.read(path)
            filename = PurePosixPath(path).name
            name,ver = filename.split("-")[:2]
            release = json.loads(get(f"https://pypi.org/pypi/{name}/{ver}/json"))
            wheel_info = next(x for x in release["urls"] if x["filename"]==filename)
            if wheel_info["digests"]["sha256"] != SHA(wheel):
                raise ValueError(filename)
            source = next(x for x in release["urls"] if x["packagetype"]=="sdist")
            records["wheels"].append(dict(wheel=path,sha256=SHA(wheel),upstream_wheel_url=wheel_info["url"],
                source_url=source["url"],source_sha256=source["digests"]["sha256"]))
            with zipfile.ZipFile(io.BytesIO(wheel)) as whl:
                for item in whl.namelist():
                    if ".libs/" not in item or whl.getinfo(item).is_dir():
                        continue
                    data = whl.read(item)
                    if "openblas" in item:
                        version = re.search(rb"OpenBLAS (\d+\.\d+\.\d+)", data).group(1).decode()
                        checked_openblas[version] = dict(wheel_path=path,member=item,sha256=SHA(data),version=version)
                        continue
                    built = elf(data)
                    original = accepted_apks[built["build_id"]]
                    if original["original_elf"]["code_sections_sha256"] != built["code_sections_sha256"]:
                        raise ValueError(item)
                    records["runtime_libraries"].append(dict(wheel_path=path,member=item,wheel_elf=built,**original))
                if name in ("numpy","scipy"):
                    license_file = next(x for x in whl.namelist() if x.endswith(".dist-info/LICENSE.txt"))
                    add(f"notices/{name}-{ver}/binary-wheel-LICENSE.txt", whl.read(license_file))
            if name in ("numpy","scipy"):
                # Keep the actual release sources in their original compressed form.
                # This also preserves attribution embedded in C, Fortran and binding files.
                data = get(source["url"])
                if SHA(data)!=source["digests"]["sha256"]: raise ValueError(source["url"])
                add("python-sources/"+source["filename"], data, store=True)
                with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as src:
                    pre = name+"-"+ver+"/"
                    for f in ("LICENSE.txt","LICENSES_bundled.txt","pyproject.toml"):
                        add(f"notices/{name}-{ver}/"+f,src.extractfile(pre+f).read())
                    if name=="numpy":
                        dragon=src.extractfile(pre+"numpy/_core/src/multiarray/dragon4.c").read()
                        add(f"notices/{name}-{ver}/Dragon4-MIT.txt",dragon[:dragon.index(b"*/")+2]+b"\n")
                        add(f"notices/{name}-{ver}/LAPACK-Lite.txt",src.extractfile(pre+"numpy/linalg/lapack_lite/LICENSE.txt").read())
            print("Verified PyPI wheel",filename,flush=True)
        if len(records["runtime_libraries"])!=12 or len(checked_openblas)!=2:
            raise ValueError("Unexpected runtime inventory")
        for version,info in sorted(checked_openblas.items()):
            # Binary redistribution terms of OpenBLAS and netlib LAPACK appear in
            # both wheels. Preserve the upstream release notices and provenance.
            prefix=f"notices/OpenBLAS-{version}"
            url=f"{BASE}/OpenMathLib/OpenBLAS/v{version}/LICENSE"
            data=get(url)
            add(prefix+"/LICENSE",data)
            info["upstream_notice"] = url
        records["openblas"] = list(checked_openblas.values())
        records["kit"] = {"name":KIT,"sha256":KIT_SHA}
        records["verification"] = "Compared the GNU build ID and SHA-256 of .text, .rodata and .eh_frame for each wheel runtime against its Alpine x86_64 package."
        add("COMPONENTS.json", (json.dumps(records,indent=2,sort_keys=True)+"\n").encode())
        lines="".join(f"{h}  {p}\n" for p,h in sorted(digests.items()))
        add("SHA256SUMS",lines.encode())
    pool.shutdown()
    # Read every packed member again before making the companion available.
    with zipfile.ZipFile(part) as checked:
        if checked.testzip() is not None: raise ValueError("ZIP CRC validation failed")
        for member,h in digests.items():
            with checked.open(member) as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=h: raise ValueError(member)
    part.rename(final)
    print("Final SHA-256",hashlib.file_digest(final.open("rb"),"sha256").hexdigest(),final.stat().st_size)


if __name__=="__main__":
    main()

