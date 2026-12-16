"""Check the production covariance driver and its command-line inputs.

These are reader/configuration checks: CAMB and covariance kernels do not
run. Tests keep malformed input from silently selecting a different model
or a random prior point on an HPC job. The reader is
load_run_configuration (cosmolike_notebook_utils/covariance/command_line.py),
the function compute_covariance.py calls first; each test edits the
shipped EXAMPLE_EVALUATE_COVARIANCE.yaml in memory, writes it into
tmp_path (a fresh temporary folder pytest creates for every test that
names it as an argument) and reads it back.
"""

import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"))

import pytest
from cobaya.yaml import yaml_dump, yaml_load_file

# project = projects/des_cluster; its covariance/ folder holds the survey
# adapter des_cluster_joint_covariance.py, imported below

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project/"covariance"))
import des_cluster_joint_covariance as survey
from cosmolike_notebook_utils.covariance.command_line import load_run_configuration

import cosmolike_des_cluster_interface as ci


def input_info():
    """Read the actual project example without depending on the process cwd."""
    info = yaml_load_file(file_name=str(project/"EXAMPLE_EVALUATE_COVARIANCE.yaml"))
    info["theory"]["camb"]["path"] = str(project.parents[1]/"external_modules/code/CAMB")
    return info


def write_input(
    tmp_path,  # temporary directory supplied by pytest
    info,  # Cobaya configuration to write to evaluate.yaml
):
    """Write a test input using Cobaya's matching YAML serializer."""
    filename = tmp_path/"evaluate.yaml"
    filename.write_text(yaml_dump(info=info))
    return filename


def test_fixed_cosmology_and_independent_boosts(tmp_path):
    """Theory, numerical refinements and the requested point retain their meaning."""
    info = input_info()
    info["params"]["H0"] = {"value": 68.0, "latex": "H_0"}
    info["params"]["w0pwa"] = {"value": "lambda w: w+0.2"}
    info["theory"]["camb"]["extra_args"]["AccuracyBoost"] = 1.5
    info["covariance"]["accuracy_boost"] = 2
    info["covariance"]["window_accuracyboost"] = 3
    info["covariance"]["integration_accuracy"] = 1
    settings, run = load_run_configuration(
        filename=write_input(tmp_path=tmp_path, info=info),
        survey=survey,
        joint=True,
    )
    assert 68.0 == settings["cosmology"]["H0"]
    assert -0.8 == settings["cosmology"]["w0pwa"]
    assert 1.5 == settings["cosmology"]["CAMBAccuracyBoost"]
    # covariance_accuracy's rules: nwindow = 16384 x window boost (3) x
    # global boost (2) + 1 samples; integration_accuracy 1 selects the
    # 128-node quadrature rule
    assert settings["nwindow"] == 16384*3*2+1
    assert 128 == settings["radial_nquad"]
    assert "real" == run["space"]
    assert run["threads"] == int(os.environ["OMP_NUM_THREADS"])


def test_separate_covariance_integration_levels(tmp_path):
    """The production YAML reader keeps both overrides separate from binning."""
    info = input_info()
    info["covariance"].update(
        integration_accuracy=0,
        integration_accuracy_limber=3,
        integration_accuracy_halo=1,
    )
    settings, _ = load_run_configuration(
        filename=write_input(tmp_path=tmp_path, info=info),
        survey=survey,
        joint=True,
    )
    assert 512 == settings["limber_nquad"]
    assert 128 == settings["halo_mass_nquad"] == settings["radial_nquad"]
    assert 128 == settings["tree_nquad"]
    assert 21 == settings["tree_npanel"]
    assert 96 == settings["angle_nquad"]
    assert 4097 == settings["nonlimber_nchi"]


def test_evaluate_override_is_explicit(tmp_path):
    """A prior parameter takes its specified override, never a random ref draw."""
    info = input_info()
    info["params"]["H0"] = {"prior": {"min": 55, "max": 91}, "ref": 70}
    filename = write_input(tmp_path=tmp_path, info=info)
    with pytest.raises(ValueError, match="override must supply"):
        load_run_configuration(filename=filename, survey=survey, joint=True)
    info["sampler"]["evaluate"]["override"] = {"H0": 67.0}
    settings, run = load_run_configuration(
        filename=write_input(tmp_path=tmp_path, info=info),
        survey=survey,
        joint=True,
    )
    assert 67.0 == settings["cosmology"]["H0"]


def test_unsupported_physics_or_misspelled_options_fail(tmp_path):
    """Unsupported theory and sampled cosmologies fail before numerical setup."""
    info = input_info()
    info["params"]["mnu"] = 0.06
    with pytest.raises(ValueError, match="requires mnu: 0"):
        load_run_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
            joint=True,
        )
    info = input_info()
    info["theory"]["camb"]["extra_args"]["AccuracyBost"] = 2
    with pytest.raises(ValueError, match="unsupported CAMB options"):
        load_run_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
            joint=True,
        )
    info = input_info()
    info["sampler"] = {"mcmc": {}}
    with pytest.raises(ValueError, match="sampler: evaluate"):
        load_run_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
            joint=True,
        )


def test_gaussian_choices_and_environment_threads(tmp_path):
    """Keep Gaussian physics and shell resource choices explicit in the YAML."""
    info = input_info()
    info["covariance"]["gaussian"] = {
        "nonlimber": True,
        "rsd": True,
        "ia": "none",
    }
    info["covariance"]["accuracy_boost"] = 2
    info["covariance"]["nonlimber_accuracyboost"] = 2
    settings, unused = load_run_configuration(
        filename=write_input(tmp_path=tmp_path, info=info),
        survey=survey,
        joint=True,
    )
    assert settings["gaussian"]["rsd"] is True
    assert settings["nonlimber_nchi"] == 4096*2*2+1
    assert 2000 == settings["nonlimber_lmax"]
    info["covariance"]["threads"] = 8
    with pytest.raises(ValueError, match="OMP_NUM_THREADS"):
        load_run_configuration(
            filename=write_input(tmp_path=tmp_path, info=info),
            survey=survey,
            joint=True,
        )


def test_production_array_ownership_and_layout():
    """The direct boundary borrows C-order inputs and returns independent values."""
    import numpy as np
    import pytest

    left = np.arange(24, dtype=np.float64).reshape(4, 6)/10.0
    right = np.arange(18, dtype=np.float64).reshape(3, 6)/7.0
    weight = np.linspace(
        0.2,
        1.0,
        6,
    )
    saved = left.copy()
    left.flags.writeable = False
    result = ci.covariance.covariance_project(
        left=left,
        right=right,
        weight=weight,
    )
    expected = (left*weight) @ right.T
    np.testing.assert_allclose(
        result,
        expected,
        rtol=5.e-16,
    )
    np.testing.assert_array_equal(left, saved)
    ci.covariance.covariance_project(
        left=right,
        right=left,
        weight=weight,
    )
    np.testing.assert_allclose(
        result,
        expected,
        rtol=5.e-16,
    )
    assert result.flags.c_contiguous
    assert result.flags.owndata

    # No hidden layout copy in production. Notebook wrappers still accept
    # Fortran and sliced arrays; callers of this direct path must pack them.
    with pytest.raises(TypeError):
        ci.covariance.covariance_project(
            left=np.asfortranarray(left),
            right=right,
            weight=weight,
        )
