"""Check that the independent reference command fails on failed comparisons.

validation/compare_reference.py compares the compiled cluster code with
an independent Python model (tests/reference/), table by table. Each
row of a table has the status "ok" or "MISS" (outside its target), and
run_validation turns those rows into the final verdict. Only the matched
inputs, the matched nuisance parameters, the production inputs and the
Boolean thread and return-to-point checks are required. The diagnostic
table (a reference with a truncated source kernel, different physics on
purpose) stays advisory.

The full comparison takes minutes, so this test supplies small, known
tables through explicit validation operations and runs the real
run_validation function. For each kind
of failure it checks that the command raises after writing its JSON
record, so a failed run can still be diagnosed. A failure here means
the acceptance rule of run_validation changed.
"""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import compare_reference as validation


class AcceptanceOperations(validation.ValidationOperations):
    """Supply one known row per table while retaining the real verdict logic."""

    def __init__(self, reference, failure):
        self.reference = reference
        self.failure = failure

    def init_c(self, cfg, workdir, threads):
        return None, {}

    def set_nuisance_c(self, ci, cfg, nuisance):
        return None

    def c_evaluate(self, ci, cfg, reference, info, workdir, full):
        return {}

    def load_reference(self, args, cfg, label):
        return dict(self.reference, label=label), "unused"

    def compare_all(self, c_values, reference, cfg, **options):
        status = "MISS" if self.failure == reference["label"] else "ok"
        return [{"name": "known target", "status": status}], {}

    def print_table(self, rows, title):
        return None

    def reference_in_c_layout(self, c_values, reference, cfg):
        return None, None

    def run_determinism(self, args):
        return {
            "omp1_vs_omp8": "determinism" != self.failure,
            "omp1_back_to_point": True,
            "omp8_back_to_point": True,
            "detour_changes_dv": True,
            "omp1_vs_omp8_detour": True,
            "max_abs_diff_omp1_omp8": 0.0,
        }


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "matched",
        "nuisance",
        "production",
        "determinism",
        "diagnostic",
    ],
)
def test_required_failures_raise_after_recording(
    tmp_path,  # pytest's fresh temporary folder (cache and JSON file)
    failure,  # requested failure location or None
):
    """A bad required row or thread invariant cannot return a successful run.

    Arguments:
      tmp_path    = pytest's fresh temporary folder (cache and JSON file).
      failure     = which part fails: None (nothing fails), one of the table
                    labels "matched", "nuisance", "production", "diagnostic",
                    or "determinism" (the one-versus-eight OpenMP thread
                    comparison).

    None and "diagnostic" must return normally; every other case must
    raise RuntimeError("Cluster validation failed ..."). In every case the
    JSON record must exist afterwards.
    """
    # the parsed command line run_validation reads; the Lighthouse
    # comparison (the original CosmoLike cluster code) is skipped
    args = SimpleNamespace(
        cache_dir=str(tmp_path),
        threads=1,
        skip_diagnostics=False,
        skip_production=False,
        skip_determinism=False,
        skip_lighthouse=True,
        json=str(tmp_path / "result.json"),
    )
    # the few reference entries run_validation prints before comparing
    reference = dict(
        cin_mnu=0.06,
        cin_omnuh2=0.001,
        cin_omegam=0.3,
        cin_omegab=0.05,
        cin_H0=70.,
        label="matched",
    )
    # Each row is marked "MISS" only when its label is the requested failure.
    # The determinism result has five required Boolean checks and one
    # informational distance, which does not enter the acceptance verdict.
    operations = AcceptanceOperations(reference, failure)
    config = {"likelihood": {"cluster_hmf_alpha_mode": 0}}
    if failure in (None, "diagnostic"):
        validation.run_validation(
            args,
            config,
            reference,
            "unused",
            str(tmp_path),
            operations=operations,
        )
    else:
        with pytest.raises(RuntimeError, match="Cluster validation failed"):
            validation.run_validation(
                args,
                config,
                reference,
                "unused",
                str(tmp_path),
                operations=operations,
            )
    assert Path(args.json).is_file()
