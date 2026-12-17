"""Read DES joint covariance profiles from the measured MCMC5 controls.

The ordinary and postprocessing endpoints define the covariance
accuracy ladder; separate halo trials refine mass integration.
The shared profile reader applies these project controls. From
Cocoa/, inspect them through the small profile test:

  python -m pytest projects/des_cluster/tests/covariance/test_fom_accuracy.py
"""

from pathlib import Path
import sys


def profiles():
    """Return the measured joint endpoints, midpoint and halo-only trials."""
    project = Path(__file__).resolve().parents[2]
    core = project.parents[1] / "external_modules/code/cosmolike_core"
    sys.path.insert(0, str(project / "interface"))
    sys.path.insert(0, str(core))
    from shared_test_units.covariance_fom_and_checks import measured_profiles

    return measured_profiles(
        project=project,
        example=5,
        likelihood="combo_6x2pt_N",
        dataset="des_cluster_y6_6x2ptN.dataset",
        post_case="native L5(1,1,1,1,1,1,1) + raised other controls",
        pk_z_refinement=1,
        fourier=None,
    )
