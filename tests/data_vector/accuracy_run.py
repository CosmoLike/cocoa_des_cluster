"""Survey inputs for the shared MPI data-vector tests.

Each case names one likelihood and its active correlations. The driver
checks the priors before drawing focused and broad rows, then distributes
the comparisons across MPI ranks.
From an activated Cocoa directory run

    python projects/des_cluster/tests/data_vector/accuracy_run.py check
"""

from dataclasses import replace
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))

from shared_test_units.survey_driver import Case, main


CASES = {
    # A steep alignment tilt can require the ×16 versus ×32 shear comparison
    # in both optical and joint cluster predictions.
    # The shared selector uses it only if ×4 versus ×8 fails for the bank.
    "shear": Case(
        example=3,
        probe="cosmic_shear",
        extend_shear_quadrature=True,
        reference="w0wa",
        recenter=True,
    ),
    "2x2pt": Case(
        example=4,
        probe="combo_2x2pt",
        reference="w0wa",
        recenter=True,
    ),
    "3x2pt": Case(
        example=4,
        probe="combo_3x2pt",
        extend_shear_quadrature=True,
        reference="w0wa",
        recenter=True,
    ),
    "4x2pt_N": Case(
        example=1,
        probe="combo_4x2pt_N",
        reference="w0wa",
        sampler=1,
    ),
    "6x2pt_N": Case(
        example=2,
        probe="combo_6x2pt_N",
        extend_shear_quadrature=True,
        reference="w0wa",
        sampler=2,
    ),
    "w0wa_6x2pt_N": Case(
        example=5,
        probe="combo_6x2pt_N",
        extend_shear_quadrature=True,
        reference="w0wa",
        sampler=5,
        lcdm="6x2pt_N",
    ),
}


# These additional optical checks use the nonzero TATT parameters of
# the project's frozen regression tests. They never rewrite MCMC examples.
for label, case in list(CASES.items()):
    if not case.lcdm and "N" not in case.active:
        CASES[label + "_tatt"] = replace(case, tatt=True)


if __name__ == "__main__":
    raise SystemExit(main(project=PROJECT, cases=CASES))
