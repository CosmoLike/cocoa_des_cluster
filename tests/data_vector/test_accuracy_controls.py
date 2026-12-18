"""Check supported accuracy controls without running a cosmological model.

integration_accuracy is the global integration level of CosmoLike: a
higher level selects more integration nodes (the points where an
integrand is evaluated) in the fixed-order quadratures. The value is
signed. Every quadrature reads its magnitude, and the likelihood passes
-1 on its data-vector emulator path (use_emulator: 1). The shared core
accepts levels in [-126, 126]: at 126 the galaxy cross-bin rule reaches
its largest table of 8192 nodes, so a larger level would add nothing.

The checks read numbers and start short subprocesses only; no Cobaya
model is built and no CAMB call is made.
"""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as settings
from shared_test_units.worker_process import run_worker


def test_cluster_shear_reference_ladder():
    """Keep the extended shear convergence pair in both joint cluster cases."""
    from accuracy_run import CASES
    from shared_test_units.survey_points_and_blocks import SHEAR_GRID, grid_levels

    assert SHEAR_GRID == (2, 4, 8, 16, 32)
    for label in ("6x2pt_N", "w0wa_6x2pt_N"):
        case = CASES[label]
        assert "ss" in case.active
        assert case.extend_shear_quadrature, label
        assert grid_levels("integration_accuracy_ss", len(SHEAR_GRID)) == SHEAR_GRID


def test_tatt_fisher_centers():
    """Keep sampled TATT coordinates inside their priors for both stencil ends."""
    from accuracy_run import CASES, PROJECT
    from shared_test_units.fisher import _fisher_bounds_and_steps
    from shared_test_units.survey_driver import configuration

    for label in (
        "shear",
        "2x2pt",
        "3x2pt",
    ):
        ordinary = configuration(project=PROJECT, case=CASES[label])
        tatt = configuration(project=PROJECT, case=CASES[label + "_tatt"])
        likelihood, = tatt["likelihood"]
        assert 1 == tatt["likelihood"][likelihood]["IA_model"]
        assert 0 == ordinary["likelihood"][likelihood]["IA_model"]
        center = tatt["sampler"]["evaluate"]["override"]
        params = tatt["params"]
        names = list(settings.TATT_POINT)
        for name, value in settings.TATT_POINT.items():
            assert center[name] == value
            assert "prior" in params[name]
            assert "value" in ordinary["params"][name]
            assert name not in ordinary["sampler"]["evaluate"]["override"]

        (
            lower,
            upper,
            _,
            steps,
        ) = _fisher_bounds_and_steps(
            names=names,
            params=params,
            center=center,
            steps=None,
            single_step=True,
        )
        for index, name in enumerate(names):
            assert lower[index] < center[name] - 2 * steps[name]
            assert center[name] + 2 * steps[name] < upper[index]


def test_optical_point_masses():
    """Keep the five redMaGiC point masses fixed only in the optical study."""
    from accuracy_run import CASES, PROJECT
    from nonlimber_joint_refinement import joint_settings
    from shared_test_units.nonlimber_checks import load_inputs
    from shared_test_units.survey_driver import configuration, free_bias_model
    from shared_test_units.survey_points_and_blocks import sampled_center

    masses = {f"DES_PM{index}" for index in range(1, 6)}
    biases = {f"DES_B2_{index}" for index in range(1, 6)}
    for label in ("2x2pt", "3x2pt", "2x2pt_tatt", "3x2pt_tatt"):
        info = configuration(project=PROJECT, case=CASES[label])
        for name in masses:
            spec = info["params"][name]
            assert 0 == spec.get("value") and "prior" not in spec, (label, name)
            assert name not in info["sampler"]["evaluate"]["override"], (label, name)

        # This call frees the quadratic biases in the same model. They must
        # all enter the joint Fisher while the point masses stay fixed.
        varied = free_bias_model(info)
        sampled = set(sampled_center(info))
        assert biases == set(varied) and biases <= sampled, label
        assert masses.isdisjoint(sampled), label

    # The joint non-Limber test draws from its own copy of example 4.
    original = settings.EXAMPLES["example4"]["provenance"]
    joint = load_inputs(joint_settings())
    assert original == settings.EXAMPLES["example4"]["provenance"]
    assert all(masses.isdisjoint(row) for row in joint["points"])
    for name in masses:
        assert 0 == joint["info"]["params"][name]["value"]

    # The two MagLim samples have a sixth bin and retain their own priors.
    for label in ("6x2pt_N", "w0wa_6x2pt_N"):
        info = configuration(project=PROJECT, case=CASES[label])
        assert masses | {"DES_PM6"} <= set(sampled_center(info)), label


def test_high_accuracy_uses_supported_ladder():
    """Check that the level of the high-accuracy checks is accepted.

    HIGH_ACCURACY_LIKELIHOOD (cocoa_test_utils.py) sets the level of the
    accuracy checks in test_accuracy.py. A value outside [0, 126] would
    stop the native initializer, so those checks would fail for a
    settings error rather than measure the numerical error.
    """
    assert 0 <= settings.HIGH_ACCURACY_LIKELIHOOD["integration_accuracy"] <= 126


def test_native_accuracy_guard():
    """Run the native initializer at valid and invalid levels.

    Each level runs in a fresh Python process, because the native code
    stops the whole process (exit(1)) on an invalid level. The levels
    -1, 10 and 62 must return exit status 0; -127 and 127, just outside
    the range, must fail with the error text of init_accuracy_boost.
    A failure on a valid level prints the child's output; a failure on
    an invalid level means the range check in generic_interface.cpp
    of cosmolike_core changed or was removed.
    """
    project = Path(__file__).resolve().parents[2]
    # one thread everywhere: the child only checks an argument, and the
    # copy of os.environ keeps the activated Cocoa paths
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    for level in (
        -1,
        10,
        62,
        -127,
        127,
    ):
        command = (
            "import sys; sys.path.insert(0, "
            + repr(str(project.parents[1] / "external_modules/code/cosmolike_core"))
            + "); from shared_test_units.worker_process import RANK_CPUS; "
            "sys.path.insert(0, " + repr(str(project / "interface")) + "); "
            "import cosmolike_des_cluster_interface as ci; "
            "ci.initial_setup(); "
            "ci.init_accuracy_boost(accuracy_boost=1., integration_accuracy="
            + str(level) + ")"
        )
        result = run_worker(
            [
                sys.executable,
                "-c",
                command,
            ],
            env=environment,
            capture_output=True,
            text=True,
        )
        if 126 >= abs(level):
            assert 0 == result.returncode, result.stdout + result.stderr
        else:
            assert 0 != result.returncode
            assert "must be in [-126, 126]" in result.stdout + result.stderr
