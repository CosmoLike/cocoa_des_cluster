"""DES cluster inputs for the shared survey test drivers."""

OPTICAL_BLOCKS = ("ss", "gs", "gg")
CLUSTER_BLOCKS = ("ss", "gs", "gg", "cg", "N", "cc", "cs")

SETTINGS = {
    "covariance": {
        "adapter": "des_cluster_joint_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": True,
        "matched_derivatives": False,
        "cluster_precision": True,
        "highest": (3, 2, 32, 3, 75),
    },
    "derivative_case": (5, "combo_6x2pt_N"),
    "fisher_remove_amplitude_cut": True,
    "fisher_keep_dark_energy": False,
    "fisher_amplitude_benchmark": None,
    "bounded_proposal": False,
    "redshift_physical_covariance": True,
    "block_probe_overrides": {},
    "block_diagnostics": True,
    "projection_gg_cap": "strict",
    "two_by_two_parent_sampler": None,
    "two_by_two_parent_examples": {},
    "fisher_reference_suffix": None,
    "bias_fisher": {},
    "bias_production": None,
    "bias_fourier_layout": False,
    "benchmarks": (("w0wa/benchmark.yaml", "4x2pt_N", "combo_4x2pt_N"),),
    "live_e5": (("EXAMPLE_EVALUATE5.yaml", "w0wa_6x2pt_N", "combo_6x2pt_N"),),
    "block_cases": {
        "cosmic_shear": (OPTICAL_BLOCKS, ("ss",)),
        "combo_2x2pt": (OPTICAL_BLOCKS, ("gs", "gg")),
        "combo_3x2pt": (OPTICAL_BLOCKS, OPTICAL_BLOCKS),
        "combo_4x2pt_N": (CLUSTER_BLOCKS, ("gg", "cg", "N", "cc", "cs")),
        "combo_6x2pt_N": (CLUSTER_BLOCKS, CLUSTER_BLOCKS),
    },
}
