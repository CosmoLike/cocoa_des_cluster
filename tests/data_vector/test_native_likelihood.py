"""Check native optical and joint likelihood scores against their data metrics.

The optical example uses the measured DES Y3 vector, so its residual at the
evaluation point is substantial. The joint example uses synthetic data. Both
checks use the live scale-cut mask and covariance, then replay the prediction
as the Fisher code does after a Cobaya likelihood evaluation. Separate child
processes keep the two native vector layouts from sharing global C state.
"""

from contextlib import chdir
import os
from pathlib import Path
import sys
import unittest

# Native and BLAS libraries read these limits while loading.
os.environ.setdefault(
    "OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(Path(os.environ.get(
    "COCOA_TEST_INTERFACE_DIR", PROJECT / "interface"))))
import cocoa_test_utils as u
import cosmolike_des_cluster_interface as ci
from shared_test_units.small_suites import build_cluster_input_tests


def _case(
    example,  # evaluation example: 3 for shear, 2 for the joint cluster vector
):
    """Score one live prediction with its masked native covariance.

    Cobaya evaluates the likelihood at the example's parameter point. The
    saved prediction is then scored again, matching the Fisher replay that
    checks whether the vector belongs to that likelihood evaluation. An
    additional displacement of one retained bin checks each Python input
    representation against a nonzero residual in the real data metric.

    Arguments:
      example = 3 for optical shear or 2 for the joint cluster vector.

    Returns:
      None. Assertions check the log likelihood and native chi-squared.

    Side effects:
      Initializes the compiled likelihood and CAMB in this child process.
    """
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file
    import cosmolike_des_cluster_interface as ci
    from shared_test_units.baseline_yamls import yaml_folder

    source = Path(yaml_folder(tests_dir=PROJECT / "tests"))
    source = source / f"EXAMPLE_EVALUATE{example}.yaml"
    info = yaml_load_file(str(source))
    center = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info["timing"] = False
    likelihood_name, = info["likelihood"]
    info["likelihood"][likelihood_name]["print_datavector"] = False
    cluster = 2 == example

    with chdir(ROOT), get_model(info) as model:
        likelihood = model.likelihood[likelihood_name]
        point = {}
        for name in model.parameterization.sampled_params():
            point[name] = center[name]

        if cluster:
            mask = np.asarray(ci.get_mask_cluster(), dtype=bool)
            data = np.asarray(ci.get_dv_masked_cluster(), dtype=np.float64)
            precision = np.asarray(ci.get_inv_cov_masked_cluster())
            covariance = np.asarray(ci.get_cov_masked_cluster())
        else:
            mask = np.asarray(ci.get_mask(), dtype=bool)
            data = np.asarray(ci.get_dv_masked(), dtype=np.float64)
            precision = np.asarray(ci.get_inv_cov_masked())
            covariance = np.asarray(ci.get_cov_masked())
        assert mask.any() and (~mask).any()
        assert precision.shape == (mask.size, mask.size)
        assert covariance.shape == precision.shape
        assert data.shape == mask.shape
        assert np.array_equal(data[~mask], np.zeros(np.count_nonzero(~mask)))
        np.testing.assert_allclose(
            likelihood.compute_logp(datavector=data.tolist()),
            0.0,
            rtol=0.0,
            atol=1.0e-12,
        )

        result = model.logposterior(params_values=point, cached=False)
        assert np.isfinite(result.loglike)
        sampled = model.parameterization.check_sampled(point)
        inputs = model.parameterization.to_input(sampled_params_values=sampled)
        prediction = likelihood.get_datavector(**inputs)
        assert prediction.shape == mask.shape
        assert np.isfinite(prediction).all()
        if cluster:
            sampler_list = ci.compute_data_vector_cluster_masked()
        else:
            sampler_list = ci.compute_data_vector_masked()
        assert isinstance(sampler_list, list)
        np.testing.assert_array_equal(sampler_list, prediction)

        residual = prediction[mask] - data[mask]
        metric = precision[np.ix_(mask, mask)]
        expected = float(residual @ metric @ residual)
        assert np.isfinite(expected) and 0.0 < expected
        np.testing.assert_allclose(
            likelihood.compute_logp(datavector=prediction),
            result.loglike,
            rtol=1.0e-12,
            atol=1.0e-8,
        )
        np.testing.assert_allclose(
            likelihood.compute_logp(datavector=sampler_list),
            result.loglike,
            rtol=1.0e-12,
            atol=1.0e-8,
        )
        np.testing.assert_allclose(-2.0 * result.loglike, expected, rtol=1.0e-12,
                                   atol=1.0e-8)

        # One retained bin moves by a tenth of its measured standard deviation.
        # Masked entries remain zero, so the covariance's retained block alone
        # determines the expected change in chi-squared.
        displaced = np.array(prediction, dtype=np.float64, copy=True)
        first = int(np.flatnonzero(mask)[0])
        displaced[first] += 0.1 * np.sqrt(covariance[first, first])
        residual = displaced[mask] - data[mask]
        expected = float(residual @ metric @ residual)
        assert np.isfinite(expected) and 0.0 < expected

        # The native sampler produces a list. Fisher replay holds an owning
        # float64 array; callers may also supply a read-only, strided view.
        list_input = displaced.tolist()
        owning_array = displaced.copy()
        interleaved = np.empty(2 * displaced.size, dtype=np.float64)
        interleaved[::2] = displaced
        interleaved[1::2] = np.nan
        strided_readonly = interleaved[::2]
        strided_readonly.flags.writeable = False
        assert not strided_readonly.flags.c_contiguous
        for candidate in (list_input, owning_array, strided_readonly):
            score = -2.0 * likelihood.compute_logp(datavector=candidate)
            np.testing.assert_allclose(score, expected, rtol=1.0e-12,
                                       atol=1.0e-8)


class TestNativeLikelihood(unittest.TestCase):
    """Exercise each native vector layout in an independent process."""

    @classmethod
    def setUpClass(cls):
        """Require the local Cocoa environment before loading compiled code.

        Returns:
          None. The helper changes the working directory to ROOTDIR.
        """
        u.require_cocoa_environment()

    @u.own_process(__file__)
    def test_optical_shear(self):
        """Replay optical shear scoring on the measured data and mask.

        Returns:
          None. The child process checks all three input representations.
        """
        _case(example=3)

    @u.own_process(__file__)
    def test_joint_cluster(self):
        """Replay joint cluster scoring on the synthetic data and mask.

        Returns:
          None. The child process checks all three input representations.
        """
        _case(example=2)


# Both cluster surveys use the same native array and measurement checks.
TestClusterInput = build_cluster_input_tests(ci=ci, test_file=__file__)


if "__main__" == __name__:
    unittest.main(verbosity=2)
