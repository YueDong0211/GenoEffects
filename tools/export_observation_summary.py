"""Export the observation_likelihood summary of an existing GenoEffects result as TSV."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def summary_row(path):
    document = json.loads(path.read_bytes())
    result = document.get("analysis", document)
    if result.get("schema") != "oryvia.observation_likelihood.v1":
        raise ValueError("Select the observation_likelihood result.json or observation_likelihood.json.")
    summary = result["summary"]
    fields = ("observed_n", "log_likelihood", "likelihood_state", "exact_observed_n", "censored_n",
              "truncated_n", "missing_n", "uninformative_n", "informative_contribution_n")
    values = {name: summary[name] for name in fields}
    if values["likelihood_state"] in ("finite", "no_observations") and not math.isfinite(values["log_likelihood"]):
        raise ValueError("The reported likelihood state and value disagree.")
    unit = result.get("observation_unit")
    for folder in (path.parent, path.parent / "calculation"):
        replay = folder / "observation_likelihood_replay.json"
        if unit is None and replay.is_file():
            payload = json.loads(replay.read_bytes())["payload"]
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if digest != result["provenance"]["input_sha256"]:
                raise ValueError("The saved input does not match the result's provenance digest.")
            unit = payload["unit"]
            break
    return {"kind": result.get("config", {}).get("kind", "gaussian_observed"), "observation_unit": unit, **values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path, help="Write to a new file (default: standard output).")
    args = parser.parse_args()
    try:
        row = summary_row(args.result)
        if row["observation_unit"] is None:
            print("Observation unit unavailable: the archived result has no accompanying verified replay.", file=sys.stderr)
        stream = args.output.open("x", encoding="utf-8", newline="") if args.output else sys.stdout
        try:
            writer = csv.DictWriter(stream, fieldnames=row, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)
        finally:
            if args.output:
                stream.close()
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
