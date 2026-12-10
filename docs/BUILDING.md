# Build and verify GenoEffects 0.1.0

To reproduce the archived wheel or ZIP byte for byte, check out the [v0.1.0 release tag](https://github.com/YueDong0211/GenoEffects/tree/v0.1.0). The default development branch includes later fixes and a [maintenance helper](MAINTENANCE.md). Rebuilding that branch includes those changes.

## Install the Python source edition

Use CPython 3.12 and a fresh virtual environment. From a shell with the checkout as the working directory, run the following. Record its absolute path before moving to your usual analysis directory.

```sh
project="$PWD"
python3.12 -m venv "$HOME/.local/share/genoeffects-source-0.1.0"
. "$HOME/.local/share/genoeffects-source-0.1.0/bin/activate"
python -m pip install "$project"
cd "$HOME"
genoeffects --version
genoeffects doctor --verify-payload
genoeffects self-test --output source-self-test.json
python -m unittest discover -s "$project/tests"
```

With a compatible local dependency wheelhouse, the offline command is `python -m pip install --no-index --find-links /path/to/wheelhouse "$project"`. The PEP 517 build backend uses the Python standard library. The published offline installer contains the exact NumPy, SciPy and threadpoolctl wheels used for the x86-64 musl acceptance run. It also contains pip. The optional R methods need a separate R installation and their method-specific packages. The [operating report](OPERATING_REPORT.md) lists the available engines.

The `src/oryvia_science/` tree contains the 169 original Python compilation inputs, the public launcher and five independently licensed Nature Skills scripts. In a source installation, `tools/wheel_builder.py` makes file discovery, implementation fingerprints and direct example invocation use Python files. Estimators and R method bodies come from the same sources used by the compiled edition. The package manifest and its hashes are regenerated for the interpreted files. Released software versions and synthetic results are documented in the [research manuscript](paper/MANUSCRIPT.md).

## Rebuild the native wheel

The [source maintenance kit](../tools/maintenance/README.md) can be rebuilt with `python3.12 tools/build_maintenance_kit.py /path/to/empty/output`. It includes a portable source wheel and small utilities; x86-64 musl Linux users can reuse the dependency wheels in their original offline ZIP.

To reproduce the published 0.1.0 digests, start with the [tagged source](https://github.com/YueDong0211/GenoEffects/releases/tag/v0.1.0). Subsequent source commits add a joint likelihood TSV and method evidence inside the installation. Use a commit ID when reporting a build from a later checkout.

The released wheel targets CPython 3.12 using the musllinux 1.2 x86-64 ABI. The reference build used Cython 3.2.4, Zig 0.14.1, the 213 headers from Alpine `python3-dev-3.12.16-r0`, an R 4.5.1 interpreter and its public C headers. The 15 R headers that were used are included in [native/headers](../native/headers/R-4.5.1/PROVENANCE.json), with their original file notices and R release URLs. Each one matches the recorded upstream source after newline normalisation. The Alpine development APK has SHA-256 `4dc7d115755a4fe18a8e55f9ac8477b735dc3cf1a2cbc5121b70670d136dbad7`. Supply the Zig 0.14.1 executable and Rscript on PATH, or use `--zig` and `--rscript` with their full paths.

```sh
project="$PWD"
work="$(mktemp -d)"
python3 -m venv "$work/build-env"
. "$work/build-env/bin/activate"
python -m pip install 'Cython==3.2.4'
curl -fL 'https://dl-cdn.alpinelinux.org/alpine/v3.22/main/x86_64/python3-dev-3.12.16-r0.apk' -o "$work/python3-dev.apk"
curl -fL 'https://dl-cdn.alpinelinux.org/alpine/v3.22/main/x86_64/python3-3.12.16-r0.apk' -o "$work/python3.apk"
python "$project/tools/prepare_python_headers.py" "$work/python3-dev.apk" "$work/python-headers" --runtime-apk "$work/python3.apk"
cd "$work"
python "$project/tools/build_native.py" --headers "$work/python-headers" --work "$work/objects" --out-dir "$work/dist"
```

The matching Alpine `python3` runtime package supplies one additional header, `pyconfig.h`, and has SHA-256 `4bd1bf5b980cdf906c04a507258cfae8b44b3070d82b7c4cbf77ef2552bbdb06`. The preparation script verifies both packages before extracting all 214 target headers.

Use Python 3.11 or later for the native build scripts. A complete build from the v0.1.0 tag recreated all 169 Python extensions and the R bridge. The tagged native wheel matches the SHA-256 in [SHA256SUMS.txt](../SHA256SUMS.txt). The eight scientific R entry points and five setup or runtime R programs are readable in `src/oryvia_science/_core/`. Their 13 corresponding native loaders are in `native/r-loaders/`. [R route and source digests](../native/r-routes.json) · [Python source and extension digests](../native/modules.json)

## Rebuild the offline installer

Use the v0.1.0 tag to reconstruct the archived installer. Place the four unmodified third-party wheels from the offline kit in a directory or fetch the same versions from PyPI. The [offline input manifest](../native/offline/inputs.json) records the exact filenames and SHA-256 digests, including the native wheel. From the build environment above, run the following command and compare the ZIP digest with the release checksum list.

```sh
python "$project/tools/build_offline.py" \
  --wheel "$work/dist/genoeffects-0.1.0-cp312-cp312-musllinux_1_2_x86_64.whl" \
  --wheelhouse /path/to/wheelhouse --out-dir "$work/dist"
```

The versioned installer instructions and binary terms from the original ZIP are retained as build inputs. The current [repository licence](../LICENSE) covers the author's source edition. Libraries, fonts, public headers and externally maintained utilities retain the rights shown in their own notices. The [third-party source companion](../THIRD_PARTY_SOURCE.md) is supplied alongside the offline installer for the bundled NumPy, SciPy and GCC runtime components.

To assemble the separate third-party source companion, place the verified offline installer in an output directory of its own and run `python tools/build_third_party_sources.py /path/to/that/directory THIRD_PARTY_SOURCE.md` from the checkout. This step retrieves upstream sources, verifies their identities and records the Alpine package and ELF build IDs for the bundled GCC libraries. The third-party source companion is optional for installing and running the application.

