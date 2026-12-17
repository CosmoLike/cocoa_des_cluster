"""Compute a run-local LCDM Fisher reference for an optical DES probe.

This command uses the optical likelihood and its own parameter list.
The MPI ranks share derivative evaluations around the same fiducial model.
From an activated Cocoa directory run

    python projects/des_cluster/tests/data_vector/survey_fisher_optical.py --help
"""

import argparse
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
CORE = ROOT / "external_modules/code/cosmolike_core"
INTERFACE = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", PROJECT / "interface"))
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(INTERFACE))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(ROOT / "cobaya"))

import shared_test_units.worker_process
import cosmolike_des_cluster_interface as ci
from check_fom_convergence import JOINT_LADDER
from compare_emulator_camb import SIGMA8_WINDOW
from shared_test_units import run_matter_emulator_prior_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--save-fisher-contours", action="store_true", required=True)
    args = parser.parse_args()
    comm = None
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi with several ranks")
    os.chdir(ROOT)
    higher_native, higher_camb = JOINT_LADDER[0]
    failed = run_matter_emulator_prior_check(
        project=PROJECT,
        configuration=args.configuration.resolve(),
        get_precision=ci.get_inv_cov_masked,
        fisher=True,
        save_fisher_contours=True,
        output_dir=args.output.resolve(),
        n_models=25,
        sigma8_window=SIGMA8_WINDOW,
        mpi_comm=comm,
        fisher_accuracy_likelihood=higher_native,
        fisher_accuracy_camb=higher_camb,
        project_name="DES Cluster optical",
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
