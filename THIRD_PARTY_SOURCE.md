# Third-party source and licence notice for GenoEffects 0.1.0

The Linux offline installer carries unmodified wheels from PyPI. The companion download **GenoEffects-0.1.0-third-party-sources.zip** provides the corresponding source for the GCC runtime libraries in those wheels. Obtain it from the same release download list as **GenoEffects-0.1.0-linux-x86_64-musl-cp312.zip**. It is freely downloadable and can be kept and copied alongside that installer. The companion is optional for running the software.

## Libraries and upstream rights

| Offline component | Materials and terms |
| --- | --- |
| NumPy 2.2.6 and SciPy 1.15.3 | Their complete upstream source distributions are under `python-sources/`. Both use BSD-3-Clause and include components with additional notices. Each source archive preserves the upstream project files and embedded attributions. The binary-wheel notices, source-tree notice indexes and main licences are also collected under `notices/`. |
| OpenBLAS with LAPACK | The NumPy wheel carries ILP64 OpenBLAS 0.3.29. The SciPy wheel carries LP64 OpenBLAS 0.3.28. Both wheels reproduce the OpenBLAS and LAPACK BSD terms. The companion preserves the wheel notices and the OpenBLAS release licences. |
| libgcc_s, libstdc++ and libgfortran | Individually packaged GCC runtime libraries carry GPLv3 with the GCC Runtime Library Exception, subject to individual source file notices. The complete GCC sources contain the upstream licence texts, including `COPYING3` and `COPYING.RUNTIME`. |
| libquadmath | LGPL-2.1-or-later, subject to individual source file notices. GCC source directories carry the applicable notices and full licence text. |
| pip 25.2 and threadpoolctl 3.6.0 | The original wheels retain their MIT and BSD-3-Clause project notices, respectively. pip also carries notices for the packages it vendors. Exact upstream wheel and source URLs and SHA-256 digests are recorded in `COMPONENTS.json`. |
| Optional R and R packages | These are obtained separately by the recipient. The offline ZIP provides the GenoEffects adapter and loaders. |

Third-party source and binaries retain their upstream rights, including redistribution under the terms that accompany them. The GenoEffects terms govern the author's covered original software. This companion contains upstream public material and component-matching records. The project authors' unpublished research files are held separately.

## Corresponding source and Alpine packaging

The `alpine/` directory contains both complete GCC source snapshots, the precise Alpine `APKBUILD` files and all patches and source inputs they name. All source inputs were verified against the SHA-512 digests in their corresponding recipe.

| Alpine x86-64 source package | aports commit |
| --- | --- |
| GCC 13.2.1_git20231014-r0, Alpine 3.19 | `090e168783a86e5c2ba31fc65921b9715bac62ff` |
| GCC 13.2.1_git20240309-r1, Alpine 3.20 | `3f9204e1a873a55c29fcfa8ba42ec8209b264472` |

There are twelve GCC runtime library files in the two wheels. For each file, `COMPONENTS.json` identifies the official x86-64 Alpine package, package digest, aports commit, corresponding upstream shared object and final wheel member. The GNU build ID and the SHA-256 of machine code, read-only data and unwind tables match in every case. The manifest also records both files' SHA-256 digests and dynamic-linker metadata. Wheel assembly changes library file names and dependency paths so that wheels can load their bundled libraries.

On an Alpine x86-64 build system for the matching release, install the standard Alpine packaging tools and the dependencies declared by the selected recipe. Run the following in the extracted companion. Alpine's `abuild` normally runs as an unprivileged user configured for package building and signing. The `-r` option resolves missing build dependencies through the configured Alpine package repositories.

```sh
sha256sum -c SHA256SUMS
cd alpine/13.2.1_git20231014-r0
export SRCDEST="$PWD"
abuild verify
abuild -r
```

Select `alpine/13.2.1_git20240309-r1` for the other release. Each recipe defines preparation, patch application, configure options, compilation, installation and the runtime subpackages. The source distributions in `python-sources/` contain the upstream wheel build configurations. For independent examination of a binary, use `readelf -n` to read its GNU build ID and `readelf -d` to inspect library names and dependencies.

The release downloads page should keep the companion available free of charge alongside the offline ZIP. Anyone distributing the offline ZIP should also supply these third-party materials or arrange equivalent access consistent with the relevant upstream terms.

[Alpine 3.19 GCC recipe](https://github.com/alpinelinux/aports/tree/090e168783a86e5c2ba31fc65921b9715bac62ff/main/gcc) · [Alpine 3.20 GCC recipe](https://github.com/alpinelinux/aports/tree/3f9204e1a873a55c29fcfa8ba42ec8209b264472/main/gcc) · [GCC runtime exception](https://www.gnu.org/licenses/gcc-exception-3.1.html) · [GNU LGPL 2.1](https://opensource.org/license/LGPL-2.1)

