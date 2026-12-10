"""Fit the registered synthetic examples using the installed command-line program."""

import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile


R_METHODS = {
    "bayesian_causal_forest", "bayesian_horseshoe", "bayesian_mr_cause",
    "bayesian_sparse", "generalized_kinship", "regulatory_network",
}


def has_data_row(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows, [])
        return bool(header and any(header) and any(any(row) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="genoeffects")
    parser.add_argument("--suite", choices=["core", "r", "all"], default="core")
    parser.add_argument("--r-library", type=Path, help="Local library containing the optional R packages.")
    args = parser.parse_args()
    command = [args.cli]
    if args.r_library:
        command += ["--r-library", str(args.r_library.resolve())]
    listing = subprocess.check_output([*command, "method", "--list"], text=True)
    names = [row["method_id"] for row in csv.DictReader(io.StringIO(listing), delimiter="\t")]
    if len(names) != 54 or len(set(names)) != 54 or not R_METHODS.issubset(names):
        raise SystemExit("The installed registry differs from the 54 methods in the 0.1.0 release.")
    results = []
    for name in names:
        if (args.suite == "core" and name in R_METHODS) or (args.suite == "r" and name not in R_METHODS):
            continue
        with tempfile.TemporaryDirectory(prefix="genoeffects-example-") as directory:
            dest = Path(directory) / "fit"
            request = subprocess.check_output([*command, "method", name, "--example"], timeout=600)
            fit = subprocess.run([*command, "method", name, "--request", "-", "--output", str(dest)],
                                 input=request, capture_output=True, timeout=600)
            if fit.returncode:
                raise SystemExit(f"{name} exited with {fit.returncode}: {(fit.stderr or fit.stdout).decode(errors='replace')[-2000:]}")
            output = json.loads((dest / "result.json").read_bytes())
            status = output.get("execution_status") or output.get("status")
            tables = list(dest.rglob("*.tsv"))
            if status != "complete" or not any(has_data_row(p) for p in tables):
                raise SystemExit(f"{name} produced status {status!r} and {len(tables)} TSV files.")
            results.append({"method": name, "status": status, "tables": len(tables)})
    print(json.dumps({"suite": args.suite, "methods_completed": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
