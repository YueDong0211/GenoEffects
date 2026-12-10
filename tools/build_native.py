"""Build the CPython 3.12 x86-64 musllinux extensions and R bridge from the release sources."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
NATIVE = ROOT / "native"
TAG = "cp312-cp312-musllinux_1_2_x86_64"


def command(args, cwd, env):
    subprocess.run([str(x) for x in args], cwd=cwd, env=env, check=True)


def module_name(relative):
    name = relative.removeprefix("oryvia_science/_core/").removesuffix(".py").replace("/", ".").replace("-", "_")
    return name.removesuffix(".__init__")


def compile_extensions(opts, temp, env):
    modules = json.loads((NATIVE/"modules.json").read_bytes())
    def compile_one(item):
        binary, reference = item
        relative = reference["source"]
        generated = temp/"generated"/Path(relative).with_suffix(".c")
        compiled = temp/"compiled"/binary
        generated.parent.mkdir(parents=True, exist_ok=True)
        compiled.parent.mkdir(parents=True, exist_ok=True)
        command([sys.executable,"-m","cython","-3","--module-name",module_name(relative),"-X",
                 "annotation_typing=False,infer_types=False,binding=True,always_allow_keywords=True,emit_code_comments=False",
                 Path(relative),"-o",generated], SRC, env)
        command([opts.zig,"cc","-target","x86_64-linux-musl","-O1","-g0","-s","-fPIC","-shared",
                 "-fvisibility=hidden","-fno-strict-aliasing","-fwrapv","-I"+str(opts.headers),
                 "-ffile-prefix-map="+str(temp)+"/=","-ffile-prefix-map="+str(temp)+"\\=",
                 generated,"-o",compiled], SRC, env)
        return binary
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        for i, _ in enumerate(pool.map(compile_one, modules.items()),1):
            if i%20 == 0: print(f"Compiled {i}/{len(modules)} Python modules",flush=True)


def compile_r(opts, temp, env):
    rdir = temp/"rgen"
    rdir.mkdir(exist_ok=True)
    env = {**env, "LC_COLLATE":"C"}
    expected = json.loads((NATIVE/"r-routes.json").read_bytes())
    for route in expected:
        relative = route["source"]
        dest = rdir/"inputs"/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(SRC/"oryvia_science/_core"/relative,dest)
    shutil.copyfile(NATIVE/"compile_r.R",rdir/"compile_r.R")
    command([opts.rscript,"--vanilla","compile_r.R","inputs","."],rdir,env)
    names = (rdir/"r_manifest.txt").read_text().splitlines()
    if names != [x["source"] for x in expected]:
        raise ValueError("The generated R dispatcher differs from the release route order")
    flags=[opts.zig,"cc","-target","x86_64-linux-musl","-O0","-g0","-fPIC","-fvisibility=hidden","-I"+str(opts.r_headers)]
    sources=sorted(rdir.glob("*.c"))
    def compile_one(f):
        command([*flags,"-c",f.name,"-o",f.stem+".o"],rdir,env)
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        list(pool.map(compile_one,sources))
    command([*flags,"-s","-shared",*[f.stem+".o" for f in sources],"-o",rdir/"genoeffects_r_native.so"],rdir,env)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers",required=True,type=Path,help="Headers including pyconfig.h for the target CPython 3.12 musl x86-64 platform")
    parser.add_argument("--r-headers",type=Path,default=NATIVE/"headers/R-4.5.1",help="R public API headers (the matching R 4.5.1 set is included)")
    parser.add_argument("--rscript",default="Rscript")
    parser.add_argument("--zig",default="zig",help="Zig 0.14.1 executable")
    parser.add_argument("--work",required=True,type=Path,help="Directory for generated C and compiled objects")
    parser.add_argument("--out-dir",required=True,type=Path)
    parser.add_argument("--jobs",default=4,type=int)
    args=parser.parse_args()
    args.headers=args.headers.resolve();args.r_headers=args.r_headers.resolve()
    temp=args.work.resolve();temp.mkdir(parents=True,exist_ok=True)
    if not (args.headers/"Python.h").is_file() or not (args.r_headers/"Rinternals.h").is_file():
        parser.error("Provide the target Python and R headers")
    if not 1<=args.jobs<=64: parser.error("--jobs must be between 1 and 64")
    env=dict(os.environ)
    env.setdefault("ZIG_LOCAL_CACHE_DIR",str(temp/"zig-local"))
    env.setdefault("ZIG_GLOBAL_CACHE_DIR",str(temp/"zig-global"))
    compile_extensions(args,temp,env)
    compile_r(args,temp,env)
    from wheel_builder import build_native_wheel
    result=build_native_wheel(args.out_dir.resolve(),temp)
    with result.open("rb") as stream:
        print(result.name,hashlib.file_digest(stream,"sha256").hexdigest())


if __name__=="__main__":
    main()

