"""Small synthetic regression tests for the installed source or native distribution."""
from decimal import Decimal
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from oryvia_science.cli import CORE, _environment

def setUpModule():
    global normalize_gwas, table_tsv, mixture_summary, source_qc
    temp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(temp.cleanup)
    original = dict(os.environ)
    def restore():
        os.environ.clear()
        os.environ.update(original)
        sys.path.remove(str(CORE))
    unittest.addModuleCleanup(restore)
    sys.path.insert(0,str(CORE))
    os.environ.update(_environment(Path(temp.name),None))
    from gwas_adapter import normalize_gwas, table_tsv
    from mash_bridge import mixture_summary
    from standard_gwas_figures import source_qc


class InstalledCoreTests(unittest.TestCase):
    def test_all_method_evidence_is_available_in_the_installed_source(self):
        from inference_contracts import CONTRACTS, audit_contracts, get_contract
        self.assertEqual(audit_contracts(list(CONTRACTS))["contract_n"], 54)
        contract = get_contract("bayesian_sparse")
        for pointer in contract["documentation"] + contract["validation_sources"]:
            self.assertTrue((CORE / pointer).is_file(), pointer)
        self.assertEqual(contract["validation_selector"], {"method_id": "bayesian_sparse"})

    def test_observation_likelihood_export(self):
        import observation_likelihood as likelihood

        payload = likelihood.example()
        config = {"missingness_rationale": "Fixed missing index in this synthetic test"}
        analysis = likelihood.analyze(payload, config)
        row, = analysis["tables"]["likelihood_summary"]
        expected = -(2 * math.log(2 * math.pi) + math.log(2) + 3) / 2
        self.assertAlmostEqual(row["log_likelihood"], expected, places=12)
        self.assertEqual((row["observed_n"], row["missing_n"], row["observation_unit"]),
                         (2, 1, payload["unit"]))
        self.assertNotIn("observations", analysis["tables"])
        independent = likelihood.analyze(
            {"rows": [{"state": "observed", "value": 0.1, "mean": 0.0, "sd": 1.0}], "unit": "cm"},
            {"kind": "independent_observations", "independence_confirmed": True})
        self.assertAlmostEqual(independent["tables"]["observations"][0]["log_contribution"],
                               independent["tables"]["likelihood_summary"][0]["log_likelihood"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps({"analysis": analysis}), encoding="utf-8")
            output = path.with_suffix(".tsv")
            converter = Path(__file__).resolve().parents[1] / "tools/export_observation_summary.py"
            command = [sys.executable, "-I", str(converter), str(path), "--output", str(output)]
            subprocess.run(command, check=True, capture_output=True)
            with output.open(encoding="utf-8", newline="") as stream:
                exported, = csv.DictReader(stream, delimiter="\t")
            self.assertEqual(float(exported["log_likelihood"]), row["log_likelihood"])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_quick_start_from_a_clean_study_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            program = [sys.executable, "-I", "-m", "oryvia_science"]
            subprocess.run([*program, "example", "--profile", "core", "--directory", "example-study"],
                           cwd=project, check=True, capture_output=True)
            analysis = [*program, "effects", "--request", "example-study/scientific_minimal.json",
                        "--steps", "posterior_value"]
            subprocess.run([*analysis, "--validate"], cwd=project, check=True, capture_output=True)
            subprocess.run([*analysis, "-o", "example-results"], cwd=project, check=True, capture_output=True)
            output = project / "example-results"
            receipt = json.loads((output / "completion_receipt.json").read_bytes())
            self.assertEqual(receipt["analysis_status"], "complete")
            self.assertTrue(json.loads((output / "output_index.json").read_bytes()))
            with (output / "pattern_results.tsv").open(encoding="utf-8-sig") as stream:
                self.assertGreater(sum(1 for line in stream if line.strip()), 1)

    def test_subnormal_tail_order_and_round_trip(self):
        result = normalize_gwas({"text":"marker_id,trait,beta,se,p_value\na,T,.2,.1,3.1e-324\nb,T,.2,.1,6.9e-324"})
        truth = [-Decimal("6.2e-324").log10(),-Decimal("6.9e-324").log10()]
        for case in (result, normalize_gwas({"text":table_tsv(result["rows"])})):
            qc = source_qc(case,{"plots":["qq"]})
            self.assertEqual(qc["included_rows"],2)
            for row,reference in zip(case["rows"],truth):
                self.assertAlmostEqual(row["input_subset_bh_neg_log10_q"],float(reference),places=11)
            self.assertGreater(qc["rows"][0]["display_neg_log10_p"],qc["rows"][1]["display_neg_log10_p"])

    def test_effect_validity_and_pvalue_family(self):
        text = "marker_id,trait,beta,se,p_value,effect_direction\na,T,2,1,.01,wrong\nb,T,2,1,.3,higher\n"
        row = normalize_gwas({"text":text})["rows"][0]
        self.assertTrue(row["p_value_valid"])
        self.assertFalse(row["effect_se_valid"])
        self.assertEqual(row["input_subset_bh_n"],2)
        self.assertAlmostEqual(row["input_subset_bh_q"],0.02)

    def test_exact_zero_posterior(self):
        result = mixture_summary([1.0],[0.0],[0.0],0.0)
        self.assertEqual(result["prob_benefit_gt_delta_status"],"exact_zero")
        self.assertIsNone(result["log_prob_benefit_gt_delta"])
        self.assertEqual((result["risk"],result["lfsr"],result["pointmass"]),(1.0,1.0,1.0))

    def test_installed_payload_and_synthetic_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable,"-I","-m","oryvia_science","doctor","--verify-payload"],
                                    cwd=directory,capture_output=True,text=True,check=True)
            self.assertTrue(json.loads(result.stdout)["payload_verified"])
            receipt = Path(directory)/"self-test.json"
            subprocess.run([sys.executable,"-I","-m","oryvia_science","self-test","--output",str(receipt)],
                           cwd=directory,capture_output=True,text=True,check=True)
            self.assertEqual(json.loads(receipt.read_bytes())["status"],"PASS")


if __name__=="__main__":
    unittest.main()

