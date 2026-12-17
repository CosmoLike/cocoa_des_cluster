"""Check the separation of Gaussian and halo rules in the joint forecast.

These checks use the project's own survey settings and require
the named numerical and bin selections to remain consistent.

Run from Cocoa/:

  python -m pytest projects/des_cluster/tests/covariance/test_joint_profiles.py
"""

from pathlib import Path
import sys

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT.parents[1] / "external_modules/code/cosmolike_core"))
sys.path.insert(0, str(PROJECT / "covariance"))

from cosmolike_notebook_utils.covariance.accuracy import covariance_accuracy
from shared_test_units.covariance_fom_and_checks import _resolve


def test_joint_gaussian_and_halo_rules():
    """Keep the twelve counts and all field pairs on a short angular grid.

    Five angular bins suffice for the Y transformation. Retain the actual
    catalogs and footprint, but shorten the multipole sums for this test.
    """
    ci, survey, settings, _ = _resolve(project=PROJECT)
    parameters = dict(settings["accuracy_parameters"])
    parameters.update(ell_max=80, mask_ell_max=96, ng_ell_intervals=8, nonlimber_lmax=12)
    settings.update(covariance_accuracy(**parameters))
    settings["theta_edges_arcmin"] = np.geomspace(2.5, 250, 6)
    survey.initialize(interface=ci, settings=settings)

    # The halo trial uses equal quadratures, so it also checks that the
    # shared and separate calculations give the same Gaussian contribution.
    trials = {
        "default": {},
        "gaussian": {"integration_accuracy_limber": 1},
        "halo": {"integration_accuracy_limber": 1, "integration_accuracy_halo": 1},
    }
    matrices = {}
    for name, levels in trials.items():
        controls = dict(parameters)
        controls.update(levels)
        case = dict(settings)
        case.update(covariance_accuracy(**controls))
        result = survey.compute(interface=ci, settings=case, backend=ci.covariance)
        counts = result["count_positions"]
        np.testing.assert_array_equal(counts, np.arange(310, 322))
        np.testing.assert_array_equal(
            result["gaussian"][np.ix_(counts, counts)], np.diag(result["mean_counts"]),
        )
        np.testing.assert_array_equal(result["joint_signal"][counts], result["mean_counts"])
        nulls = result["cluster_lensing_positions"][:, -1]
        assert len(nulls) == 48
        valid = np.delete(np.arange(712), nulls)
        np.testing.assert_array_equal(result["valid_indices"], valid)
        for key in ("gaussian", "ssc", "cng", "total"):
            assert np.all(result[key][nulls] == 0)
            np.testing.assert_array_equal(result[key], result[key].T)
        total = result["total"][np.ix_(valid, valid)]
        scale = np.sqrt(np.diag(total))
        np.linalg.cholesky(total / np.outer(scale, scale))
        matrices[name] = result

    base = matrices["default"]
    refined = matrices["gaussian"]
    halo = matrices["halo"]
    assert not np.array_equal(base["gaussian"], refined["gaussian"])
    assert not np.array_equal(base["mean_counts"], refined["mean_counts"])
    for key in ("ssc", "cng"):
        np.testing.assert_array_equal(base[key], refined[key])
        assert not np.array_equal(refined[key], halo[key])
    for key in ("gaussian", "mean_counts", "joint_signal"):
        np.testing.assert_array_equal(refined[key], halo[key])
