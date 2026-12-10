#!/bin/sh
set -eu
if [ "$#" -gt 1 ]; then echo "Usage: sh install.sh [NEW_INSTALLATION_DIRECTORY]" >&2; exit 2; fi
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
target=${1:-"$HOME/.local/share/genoeffects-0.1.0"}
if [ -e "$target" ] || [ -L "$target" ]; then echo "Choose a new installation directory." >&2; exit 2; fi
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "CPython 3.12 is required.")'
(cd "$here" && sha256sum -c SHA256SUMS)
python3 -m venv --without-pip "$target"
PYTHONPATH="$here/wheelhouse/pip-25.2-py3-none-any.whl" "$target/bin/python" -m pip --disable-pip-version-check install --no-compile --no-index --find-links "$here/wheelhouse" "$here/genoeffects-0.1.0-cp312-cp312-musllinux_1_2_x86_64.whl"
"$target/bin/genoeffects" doctor --verify-payload
echo "Installed command: $target/bin/genoeffects"

