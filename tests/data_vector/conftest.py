"""Load the compiled library before pytest collects the data-vector checks.

pytest imports a file named conftest.py before it collects the tests of
its folder, and calls its pytest_configure function once at start-up.
This one fixes the thread counts while the compiled interface loads,
because some libraries read them only at that moment.
"""

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u


def pytest_addoption(parser):
    """Register record routing and MPI distribution for this test folder."""
    u._cct.conftest_addoption(parser, u._H.fastpt_masks)
    parser.addoption("--mpi-classes", action="store_true",
                     help="Distribute whole fiducial test classes over MPI ranks")
    parser.addoption("--mpi-fastpt", action="store_true",
                     help="Distribute FAST-PT probes and alignment points")


def pytest_configure(config):
    """Limit BLAS to one thread and set the native OpenMP team of the tests.

    The OpenMP build of OpenBLAS caps its thread teams at the limit in
    force when it first loads, so the interface is imported with
    OPENBLAS_NUM_THREADS (and its MKL and Accelerate equivalents) at 1.
    CosmoLike's own loops then get REQUIRED_OMP_THREADS = 4 OpenMP threads
    (shared_test_units/), the count the race checks need.

    Arguments:
      config = pytest's parsed options for records and MPI distribution.

    Returns:
      None. allow_missing=True returns without loading anything when the
      compiled interface is absent, so the tests that need it report
      their own import error.
    """
    u._cct_freeze.configure_nmodels_threads(u=u, allow_missing=True)
    if config.getoption("--mpi-classes", default=None) is None:
        # The parent collection has no data-vector command-line options.
        # Keep the same default environment as the standalone tests.
        return
    u._cct.conftest_configure(config)
    if config.getoption("--mpi-classes") and config.getoption("--mpi-fastpt"):
        raise pytest.UsageError("Choose one MPI work distribution.")
    if config.getoption("--mpi-fastpt"):
        from mpi4py import MPI
        u.FASTPT_COMM = MPI.COMM_WORLD


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep each selected class and its shared fixture on one MPI rank."""
    # Collecting tests/ discovers this hook after pytest parses the options.
    # Without an explicit MPI request the full suite belongs to this process.
    if config.getoption("--mpi-fastpt", default=False):
        from shared_test_units.worker_process import distribute_fastpt

        distribute_fastpt(config, items, u.FASTPT_COMM)
    if config.getoption("--mpi-classes", default=False):
        from mpi4py import MPI
        from shared_test_units.worker_process import distribute_classes
        distribute_classes(config=config, items=items, comm=MPI.COMM_WORLD)
