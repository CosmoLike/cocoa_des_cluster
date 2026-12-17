# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests check three things:

- the DES cluster and galaxy likelihoods read their inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for each data vector.

Separate comparisons test the hybrid emulator pipeline against CAMB.
In this pipeline, called EMUL2, neural-network emulators replace CAMB
and CosmoLike still computes the projections.

Many of these checks are shared: the same test code runs in several
CosmoLike projects. The Cosmolike Core README, section "The shared
data-vector checks", says what each shared check tests. The shared test
units README of Cosmolike Core explains their method, the run of the
tests and every command that differs across projects only by the
project name. This guide records what des_cluster runs, what it
measured, the commands that differ and the additional checks for
cluster probes.

The tests compare against a saved snapshot of the project, the folder
`tests/frozen/`; in this guide, "frozen" means "stored in that
snapshot". They measure numerical accuracy with the prediction distance

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference prediction
on the data rows kept by the scale-cut mask, and $`C`$ is the measurement
covariance. The focused native setting passes when $`\Delta\chi^2<0.2`$
at every tested point. Broad-prior distances guide postprocessing and
do not veto that focused MCMC result. The shared test units README of
Cosmolike Core, section "Reading a prediction comparison", explains the
limit.

The fiducial accuracy checks, broad native scan, all-settings cost
diagnostic, and E5 emulator comparison report their measured distances
without using them to reject an MCMC setting. Other tests assert the
conditions in their sections below.

They cover the two cluster combinations of arXiv 2503.13631 on the
synthetic DES Y6-like data set, and the three galaxy-only likelihoods
of this project on the DES Y3 placeholder data set (Table 1).

**Table 1.** The examples: their likelihoods, data sets and
data-vector blocks.

| example | likelihood | data set | blocks of the data vector |
|---|---|---|---|
| `example1` | `des_cluster.combo_4x2pt_N` (4x2pt + N, the paper's CL+GC) | synthetic DES Y6-like | cluster counts N, cluster lensing, cluster clustering, cluster x galaxy, galaxy clustering (MagLim bins 1-3) |
| `example2` | `des_cluster.combo_6x2pt_N` (6x2pt + N, the paper's CL+3x2pt) | synthetic DES Y6-like | the blocks of `example1` plus cosmic shear, galaxy-galaxy lensing, and galaxy clustering of all six MagLim bins |
| `example3` | `des_cluster.cosmic_shear` | DES Y3 placeholder | cosmic shear |
| `example4` | `des_cluster.combo_3x2pt` | DES Y3 placeholder | cosmic shear, galaxy-galaxy lensing, galaxy clustering (redMaGiC bins 1-5) |
| `example4_2x2pt` | `des_cluster.combo_2x2pt` | DES Y3 placeholder | galaxy-galaxy lensing and galaxy clustering: `example4` with the likelihood renamed |

The cluster combinations use nonlinear alignment (NLA) for
intrinsic alignment: the cluster lensing code has no tidal alignment and
tidal torquing (TATT) model. The galaxy-only likelihoods test both NLA
and TATT.

The appendix section [FAQ: What do the survey terms mean?](#terms)
defines the des_cluster bins, probes and likelihoods.

# Table of contents

1. [Running the tests](#run_tests)
    1. [End-to-end run](#end_to_end)
    2. [Numerical selections](#numerical_selections)
    3. [How the run works](#how-the-run-works)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [CFASTPT vs FAST-PT](#cfastpt_fastpt)
    3. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Native integration refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    4. [Accuracy checks](#accuracy_checks)
        1. [All-settings cost diagnostic](#accuracy_cost)
    5. [N-random-models accuracy check](#nmodels_check)
        1. [How the points are drawn](#nmodels_draw)
        2. [Measured N-random-models results](#nmodels_results)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Running the N-random-models check](#nmodels_running)
    6. [The photo-z convention checks](#photoz_conventions)
    7. [The non-Limber galaxy-galaxy lensing check](#nonlimber_ggl)
    8. [The non-Limber galaxy clustering check](#nonlimber_gg)
    9. [The cold dark matter + baryon halo field](#neutrino_cb)
    10. [The sector-ladder cache check](#cache_ladder)
    11. [The TATT sector ladder](#cache_ladder_tatt)
    12. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Live radial projection accuracy](#radial_projection_accuracy)
4. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Regenerating the saved reference](#fisher_reference_regeneration)
5. [FoM convergence](#fom-convergence)
    1. [Measured FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Quick screen](#fom_quick_screen)
    4. [Running the FoM checks](#fom_running)

### Common questions

6. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: What are the other folders under tests?](#other_folders)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
7. [Appendices about the stored inputs](#appendix_inputs)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: Why is the reference $\chi^2$ near zero?](#synthetic_vectors)
    3. [FAQ: Why do some tests start a process of their own?](#own_process)

## Running the tests <a name="run_tests"></a>

Every output of the tests goes below the project's `chains/` folder,
`projects/des_cluster/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/native_integration/`; commands keep the full path, because they
run from `Cocoa/`.

To run every pytest check of this folder, run the commands of the
shared test units README of Cosmolike Core, section "Running only the
pytest checks", with `COCOA_PROJECT=des_cluster`.

**Threads.** Most scripts of this project take their OpenMP thread
count from `COCOA_TEST_OMP_THREADS` (default 4) and write it into
`OMP_NUM_THREADS` before CosmoLike loads. The shared commands, at four
threads, therefore run unchanged. A section of this guide that needs
another count sets both variables. The commands of a section without
its own thread step use the four threads of the shared section above.

The reference, race-condition and fiducial accuracy tests build each
model in its own process because the cluster and galaxy examples use
different data vector dimensions.

The two covariances of the frozen data
(`frozen/data/des_cluster_y6_cov.npy`, 32 MB, and
`frozen/data/des_y3_cov_unblinded_final.txt`, 19 MB) are stored with Git
LFS. A clone without `git lfs pull` holds a pointer file in place of
each, and every test except the four that read the live data set
(`test_neutrino_cb.py`, `test_cluster_area.py`,
`test_cluster_zdist_convention.py`, `test_nonlimber_cluster.py`) then stops
at the manifest check, naming the file.

### Run the end-to-end tests <a name="end_to_end"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the end-to-end tests", with
`COCOA_PROJECT=des_cluster`. The driver sets `COCOA_TEST_OMP_THREADS` of
each step from `OMP_NUM_THREADS`. The
[covariance tests](../covariance/README.md) have a separate runner.
They hold the data-vector derivatives fixed and vary the covariance.

### What the numerical selections measure <a name="numerical_selections"></a>

The optical checks use **cosmic shear, 2×2pt and 3×2pt**. Two more
checks use the synthetic **4×2pt+N and 6×2pt+N** data vectors.
The separate integration controls are `integration_accuracy_cg` for
cluster–galaxy clustering, `integration_accuracy_n` for counts,
`integration_accuracy_cc` for cluster clustering and `integration_accuracy_cs`
for cluster lensing. Each comparison uses the mask and inverse covariance
of its own combination. The cluster tests keep the cold-matter calculation
and the localized cluster-lensing statistic.

**Which points set the accuracy?** Each probe uses 25 focused points and
25 broad points. The focused draws vary cosmology and nuisance parameters
near the Fisher center. The broad draws range across the prior. The prior
cuts apply to both sets. A 2×2pt diagnostic uses the 3×2pt controls and
its own masked data vector. No separate 2×2pt Fisher calculation is needed.

When a matching Fisher matrix is unavailable, `points.json` identifies the
source of the proposal, any shift of its center and the nuisance parameters
drawn from their priors. Its contours then describe how the points were
chosen. They do not measure the forecast of a different likelihood.

**How are the settings compared?** For a prediction difference $`\delta d`$
and the inverse covariance $`P`$ on the retained rows, the test computes
$`\Delta\chi^2=\delta d^\mathsf{T}P\delta d`$. A focused point passes
when the result is strictly below 0.2. The [numerical runner](run_numerical_accuracy.sh)
keeps the same points across trials and gathers them in their original order.

**Table 2.** What each comparison of the numerical selections changes, and the record that holds its result.

| Question | What changes | Where to read the result |
| --- | --- | --- |
| Which observable is sensitive to integration? | Refine one local multiplier at a time and check the retained rows of every block. | `blocks.json`, `projection_checks.json` and `grid_selection.json` |
| Is Limber accurate enough? | Compare Limber with a low-multipole non-Limber calculation for galaxy clustering and galaxy–shear where present. The cluster cases also test cluster clustering and cluster–galaxy clustering separately. Only galaxy clustering uses the SVD comparison. | `projection_checks.json` |
| Is the target accurate enough? | Compare the reference prediction with a second, more finely sampled prediction at the same physical point. This measures how much the target itself moved. | `distances.json`, `reference_to_finer` |
| Is the MCMC setting accurate enough? | Compare each candidate with the more finely sampled prediction. Report focused and broad errors separately. | `results.json` and `accuracy.png` |
| What does the improvement cost? | Pair the baseline and candidate on the same MPI rank for each timing point. Measure CosmoLike and CAMB separately. | `table1_paired.md` in the run's `tests/data_vector/survey_accuracy/` folder |

**Where does the difference come from?** Each trial in
`projection_checks.json` records the number of retained rows that changed
when the test refined one local integration control. This check runs at
all 50 points. A change in a different block fails the test. A zero count
means that this trial left the result unchanged at that point.

The `blocks` entry of `distances.json` separates the joint distance into
one term per active observable and one signed term per pair. For the
difference $\delta_b$ in block $b$, the diagonal term is
$\delta_b^\mathsf{T} P_{bb} \delta_b$. The pair term adds both
orientations of $\delta_b^\mathsf{T} P_{bc} \delta_c$. These are blocks
of the full masked precision matrix. Their sum must reproduce the joint
distance. The joint distance still determines whether a setting passes.

The 4×2pt+N mask keeps galaxy clustering, cluster–galaxy clustering,
counts, cluster clustering and cluster lensing. The 6×2pt+N mask also
keeps cosmic shear and galaxy–galaxy lensing. The same decomposition
appears in the N-models scores and the native postprocessing results.
A combined postprocessing row that reuses an existing score names its
setting in `block_setting_in_distances`.

The grid test reuses CAMB predictions when only the native calculation
changes. It measures the ordinary and doubled resolutions against ×4 and
×8. The two reference predictions must also agree. The full-setting
comparison checks the combined choices. It measures paired costs after
warm-up on ten changing points per configuration. A higher setting must
improve the focused or broad median by at least 0.1 and cost less than 10%
extra or less than 0.01 s extra in each component to replace a passing base.
Broad errors guide the postprocessing setting used to reweight chains.

For a w₀wₐ MCMC example, the first candidate uses the matching ΛCDM
selection. The separate native postprocessing calculation keeps the CAMB
options fixed. It records the wavenumber range that CosmoLike requests
from CAMB, since changing a native control can extend that range.
The combined postprocessing calculation checks both sets of controls
against the same more finely sampled prediction. See
`native_postprocessing.json` and `combined_postprocessing.json`.

The [N-random-models check](run_nmodels.sh) measures 4×2pt+N and
6×2pt+N separately. Each uses 25 focused and 50 broad points and saves
its own `nmodels75/scores.json`. The [quadratic-bias comparison](run_bias_study.sh) checks the
clustering approximation separately. The additional quadratic-bias coordinates come from their own uniform priors. The focused region applies to the original survey coordinates.

### How the run works <a name="how-the-run-works"></a>

The shared test units README of Cosmolike Core, FAQ "What does the
end-to-end run do?", describes the stages of the run, and its FAQ "How
do I resume a run or repeat a step?" the resume. The numerical records
of a run sit under its `tests/data_vector/survey_accuracy/<probe>/`; the
paired timing files belong to the run and are never read from another
run. The run changes no yaml of the repository: its
`recommended_settings.tsv` lists the selected settings, and users copy
them into their own yamls by hand.

## The tests <a name="the_tests"></a>

Each example gets a $\chi^2$ drift check and a race-condition check;
the galaxy-only examples get both in the NLA and in the TATT
intrinsic-alignment model. The TATT variants set the values of
Table 3.

**Table 3.** The settings of the TATT variants.

| Setting | Value |
| --- | ---: |
| `IA_model` | 1 |
| `DES_A2_1` | 0.05 |
| `DES_BTA_1` | 0.05 |
| `DES_A2_2` | -1.51541 |

The two checks and their pass limits are the shared frozen-reference
and race-condition contract
(mechanism and pass limits: the CosmoLike core README, section "Frozen references and the race check").
Everything the tests compare against, except in `test_neutrino_cb.py`,
lives under `frozen/`: one snapshot of configurations, data, and
reference values, pinned together by the manifest. The
[Appendix](#appendix) lists what this project's snapshot holds.

This project follows the cluster-survey layout of the shared
test-file naming convention (the CosmoLike core README, section
"Finding a project check"). The examples lead with the cluster
flagships, so `test_example1` and `test_example2` cover the 4x2pt + N
and 6x2pt + N probes and cosmic shear is `test_example3`. Table 4
lists the test files and the configurations they cover.

**Table 4.** The test files, their configurations and what each
checks.

| test | file | configuration | what it checks |
|---|---|---|---|
| 1 | `test_examples.py` | 4x2pt + N; IA modeling: NLA | χ² score drift against the stored fiducial reference |
| 2 | `test_examples.py` | 4x2pt + N; IA modeling: NLA | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 3 | `test_examples.py` | 6x2pt + N; IA modeling: NLA | χ² score drift against the stored fiducial reference |
| 4 | `test_examples.py` | 6x2pt + N; IA modeling: NLA | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 5 | `test_examples.py` | cosmic shear; IA modeling: NLA | χ² score drift against the stored fiducial reference |
| 6 | `test_examples.py` | cosmic shear; IA modeling: NLA | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 7 | `test_examples.py` | cosmic shear; IA modeling: TATT | χ² score drift against the stored fiducial reference |
| 8 | `test_examples.py` | cosmic shear; IA modeling: TATT | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 9 | `test_examples.py` | 3x2pt; IA modeling: NLA | χ² score drift against the stored fiducial reference |
| 10 | `test_examples.py` | 3x2pt; IA modeling: NLA | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 11 | `test_examples.py` | 3x2pt; IA modeling: TATT | χ² score drift against the stored fiducial reference |
| 12 | `test_examples.py` | 3x2pt; IA modeling: TATT | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 13 | `test_examples.py` | 2x2pt (`des_cluster.combo_2x2pt`); IA modeling: NLA | χ² score drift against the stored fiducial reference |
| 14 | `test_examples.py` | 2x2pt (`des_cluster.combo_2x2pt`); IA modeling: NLA | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 15 | `test_examples.py` | 2x2pt (`des_cluster.combo_2x2pt`); IA modeling: TATT | χ² score drift against the stored fiducial reference |
| 16 | `test_examples.py` | 2x2pt (`des_cluster.combo_2x2pt`); IA modeling: TATT | race condition (OpenMP threading): fiducial alone vs after nine other cosmologies |
| 17 | `test_fastpt.py` | cosmic shear; IA modeling: TATT | CFASTPT and Python FAST-PT prediction difference over 30 alignment points |
| 18 | `test_fastpt.py` | 3×2pt; IA modeling: TATT | CFASTPT and Python FAST-PT prediction difference over 30 alignment points |
| 19 | `test_fastpt.py` | 2×2pt; IA modeling: TATT | CFASTPT and Python FAST-PT prediction difference over 30 alignment points |
| - | `test_cache_consistency.py` | 4x2pt + N and 6x2pt + N; IA modeling: NLA | the sector ladder: every parameter group moves its own blocks of the data vector and no other, and the result never depends on the update history |
| - | `test_cache_consistency_tatt.py` | 3x2pt; IA modeling: TATT | the sector ladder with the FAST-PT tables of TATT: the result never depends on the update history |
| - | `test_nonlimber_ggl.py` | 3x2pt; IA modeling: NLA | Limber vs non-Limber galaxy-galaxy lensing (`adopt_limber_gs`): the flag reaches the code and moves γₜ alone |
| - | `test_nonlimber_gg.py` | 3x2pt; IA modeling: NLA | Limber vs non-Limber galaxy clustering (`adopt_limber_gg`): the flag reaches the code and moves w(θ) alone |
| - | `test_photoz_conventions.py` | cosmic shear; IA modeling: NLA | the n(z) interpolation and z-column conventions: each flag reaches the code and the n(z) caches rebuild |
| - | `test_nz_cache_roundtrip.py` | no cosmology; synthetic histograms read by the compiled interface | the n(z) reading and reconstruction switches (left edges or sample points, midpoint curve or histogram plus Akima) take effect at the next query, and restoring the original choice restores every value bit for bit; shared core checks |
| - | `test_setting_sequences.py` | the examples' configurations | settings changed in one process against a fresh process at the final settings, bit for bit; a change the loaded data layout cannot follow stops with a named error (mechanism: the CosmoLike core README, section "Setting sequences") |
| - | `test_nonlimber_endpoint.py` | 6x2pt + N (`example2`) with both cluster projections non-Limber; IA modeling: NLA | the end of the non-Limber radial grid (`nonlimber_zmax`; core default and this project's value 4.0, values below 4 refused): presets, resets, and moves to 5, 4.5 and back to 4 against fresh processes, bit for bit |
| - | `test_nonlimber.py` | galaxy 3x2pt (`example4`); IA modeling: NLA | the FKEM and low-rank SVD engines of non-Limber galaxy clustering (`nonlimber_lowrank_gg`): only clustering entries move, the return to FKEM is bitwise, and Δχ² between the engines matches the measured value to 10% |
| - | `test_cluster_area.py` | 4x2pt + N on the Python reference's CAMB run (no cobaya) | the optional survey area as a function of redshift (`cluster_area_file`): an empty table is the default, a constant table gives the default counts and leaves every two-point entry exact, a taper matches an independent integral, removing it restores the default, and a table that misses a cluster bin stops the process |
| - | `test_cluster_zdist_convention.py` | 4x2pt + N on the Python reference's CAMB run (no cobaya) | the z convention of the cluster table (`cluster_zmid_convention`): left cell edges equal the cell centres read as sample points, exactly, and the default returns exactly |
| - | `test_nonlimber_cluster.py` | 4x2pt + N on the Python reference's CAMB run (no cobaya) | non-Limber cluster–cluster correlation and cluster–galaxy correlation (`cluster_adopt_limber_cc`, `cluster_adopt_limber_cg`): only those blocks move, the measured ratios to Limber hold to 5%, the redshift-space boost is positive at 177 arcmin, the result is the same at 1, 8 and 4 threads, and Limber returns exactly |
| - | `test_neutrino_cb.py` | 4x2pt + N on the Python reference's CAMB run (no cobaya) | evolving cb variance: the massless limit, both fields against independent quadrature at four scale factors, counts and bias, cache invalidation, thread determinism, and the missing-spectrum guard |
| A1-A6 | `test_accuracy.py` | 4x2pt + N, 6x2pt + N, cosmic shear, 2x2pt, 3x2pt with NLA; 3x2pt with TATT | advisory: Δχ² of the default numerical settings against high-accuracy settings (no pass/fail) |
| - | `test_native_integration_accuracy.py` | 4×2pt+N and 6×2pt+N, NLA | check all 50 saved broad points against both live priors; all 25 focused points must pass both native references and the early-exit guard; 25 eligible broad stress points compare 23 candidate integration settings for postprocessing, with the unstable extra point retained in the record |
| - | `test_accuracy_controls.py` | no model; the compiled interface alone | the integration-level range: levels in [-126, 126] run, levels outside stop with the documented error |
| - | `test_projection_accuracy.py` | live 4x2pt + N and 6x2pt + N | each probe's radial integration multiplier moves its own block alone; CAMB and native refinement together keep Δχ² < 0.2 ([section](#radial_projection_accuracy)) |
| - | `test_emul2.py` | hybrid-emulator 4x2pt + N benchmark | E5: emulator against CAMB at 50 broad and 25 focused saved cosmologies, advisory ([section](#hybrid-emulator-accuracy-test)) |
| - | `test_validation_acceptance.py` | `validation/compare_reference.py` with stand-in tables | the reference comparison fails when a required table or thread check fails, after writing its record |

### CAMB settings of the checks <a name="camb_baseline"></a>

The live examples, the projection accuracy checks, the hybrid-emulator
benchmark and the default tier of the FoM convergence check use the
CAMB settings of `EXAMPLE_EVALUATE1.yaml` and `EXAMPLE_EVALUATE2.yaml`.
The N-random-models check runs `EXAMPLE_EVALUATE4.yaml` as its samplers
run it, with the same CAMB settings (Table 5).

**Table 5.** The CAMB settings of the examples, benchmarks and the
N-random-models check.

| Setting | Examples, benchmarks and N-random-models check |
| --- | ---: |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |

### CFASTPT vs FAST-PT (`test_fastpt.py`, tests 17–19) <a name="cfastpt_fastpt"></a>

**Mechanism** (the CosmoLike core README, section "The CFASTPT vs FAST-PT sweep").
At a fixed cosmology, vary the five TATT intrinsic-alignment parameters
over the 30 shared comparison points. The C implementation supplies the
reference prediction at each point. The test measures $`\Delta\chi^2`$
against that vector using the corresponding DES Y3 mask and covariance.
It checks the default Python grids against the 0.2 target and reports
the result with both Python grid boosts doubled from 1 to 2:
`accuracyboost`, the density of the output table, and
`internal_accuracyboost`, the density of the convolution grid.

Each grid column gives the maximum $`\Delta\chi^2`$ over the same 30
points. Raised controls use the high-accuracy CAMB and CosmoLike
settings; only the Python FAST-PT grid changes within each pair.

**Table 6.** Largest distance from CFASTPT over the 30 TATT
points, at the MCMC and at the raised CAMB and CosmoLike settings, with
the default and the doubled FAST-PT grids.

| Optical likelihood | CAMB and CosmoLike controls | Default FAST-PT grid, max $`\Delta\chi^2`$ | Doubled FAST-PT grid, max $`\Delta\chi^2`$ |
| --- | --- | ---: | ---: |
| Cosmic shear | MCMC | 1.084×10⁻⁴ | 7.336×10⁻⁵ |
| 3×2pt | MCMC | 1.115×10⁻⁴ | 7.589×10⁻⁵ |
| 2×2pt | MCMC | 3.539×10⁻⁶ | 2.786×10⁻⁶ |
| Cosmic shear | Raised | 5.416×10⁻⁵ | 3.049×10⁻⁵ |
| 3×2pt | Raised | 5.550×10⁻⁵ | 3.138×10⁻⁵ |
| 2×2pt | Raised | 1.492×10⁻⁶ | 9.099×10⁻⁷ |

All 30 points pass the 0.2 target for every likelihood and control
setting. Grid refinement reduces the largest distance in each group;
none of the six groups relies on that refinement to pass.

<img src="figures/fastpt_grid_comparison.png" width="900" alt="CFASTPT versus Python FAST-PT prediction distances at 30 DES cluster TATT points for MCMC and raised controls">

[All 180 point pairs, two grids each, and settings](figures/fastpt_grid_comparison.json)

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The
Python FAST-PT package must be installed.

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the optical alignment comparisons.

```bash
python -m pytest -s projects/des_cluster/tests/data_vector/test_fastpt.py
```

**Step :three:**: Regenerate the two-grid, two-control figure from the
30-point comparisons.

```bash
python projects/des_cluster/tests/data_vector/generate_fastpt_grid_record.py
```

### Native integration accuracy (`test_native_integration_accuracy.py`) <a name="native_integration_accuracy"></a>

**Mechanism** (the CosmoLike core README, section "Accuracy checks").
The native integration check follows the decision order of
LSST Y1 (`tests/data_vector/README.md` in the lsst_y1 project, section "Native integration accuracy in ΛCDM"):
focused points drawn for the model of the MCMC example decide its setting,
fiducial checks isolate individual controls, and broad-prior points guide
postprocessing.

The saved cluster focused bank is a CPL stress bank, while the MCMC
examples of the cluster combinations fix dark energy to ΛCDM. Its
scores therefore show the behavior of the proposed numerical controls
across CPL points, but do not replace a model-matched ΛCDM focused
check. Every comparison holds CAMB, the physical parameters, the survey mask
and covariance fixed while changing the radial integration nodes.

The two cluster likelihoods have seven local controls. A multiplier
changes its named observable; the global level changes every integration.
The 4×2pt+N likelihood does not contain the cosmic-shear or
galaxy–shear blocks, so those two local controls have no effect there.

**Table 7.** The integration keys of the native check, with
their MCMC, reference and finer-check values.

| Observable | Control | MCMC 4×2pt+N | MCMC 6×2pt+N | Reference | Finer check |
| --- | --- | ---: | ---: | ---: | ---: |
| All integrations | `integration_accuracy` | 1 | 2 | 10 | 10 |
| Cosmic shear | `integration_accuracy_ss` | — | 4 | 3 | 4 |
| Galaxy–shear | `integration_accuracy_gs` | — | 2 | 3 | 4 |
| Galaxy clustering | `integration_accuracy_gg` | 1 | 1 | 3 | 4 |
| Cluster–galaxy | `integration_accuracy_cg` | 1 | 1 | 3 | 4 |
| Cluster counts | `integration_accuracy_n` | 1 | 1 | 3 | 4 |
| Cluster clustering | `integration_accuracy_cc` | 1 | 1 | 3 | 4 |
| Cluster lensing | `integration_accuracy_cs` | 1 | 1 | 3 | 4 |

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The [saved focused bank](../fisher_reference/w0wa/native_focused_25.npz)
retains all 25 joint rows of the 4×2pt+N bounded CPL Fisher reference.
It completes the 12 additional 6×2pt+N coordinates under the live
prior, replacing an unsupported completion until that Fisher row has a
valid full point. The [provenance](../fisher_reference/w0wa/native_focused_25_provenance.json)
records the input hashes and how many proposals each row needed. Every
one of the 25 rows must have $`\Delta\chi^2<0.2`$ against both the
reference and the finer check. Their mutual distance must also be below
0.2. Turning the non-Limber early exit off must move the ordinary
prediction by $`\Delta\chi^2<0.1`$ at every row.

All 25 CPL rows pass for each cluster likelihood at the proposed MCMC
numerical controls. Table 8 gives the maxima over the 25 rows.

"MCMC → reference" compares the proposed setting with level 10 and local
multiplier 3. "MCMC → finer" compares it independently with level 10 and
local multiplier 4. "Reference → finer" checks whether those two refined
calculations agree, so a small MCMC distance cannot be credited to an
unstable reference.

**Table 8.** The focused native check: the largest Δχ² over the
25 CPL rows of each cluster likelihood.

| Likelihood | MCMC → reference Δχ² | MCMC → finer Δχ² | Reference → finer Δχ² | Early exit on → off Δχ² |
| --- | ---: | ---: | ---: | ---: |
| 4×2pt+N, global level 1 | 0.000293 | 0.000293 | 5.35×10⁻¹⁵ | 0.0794 |
| 6×2pt+N, global level 2 | 0.0936 | 0.0936 | 5.10×10⁻⁹ | 0.0799 |

The following figures use the same panel layout and point symbols as the
LSST Y1 N-random-models figure (`tests/data_vector/README.md` in the lsst_y1 project, section "Limited N-random-models check in ΛCDM").
They show **native integration only**, with CAMB held fixed. The optical
3×2pt combined CAMB+CosmoLike check below is a different measurement.

![DES cluster 6×2pt+N and 4×2pt+N native integration distances at broad and CPL Fisher-focused points in matching LSST Y1 panel layouts](figures/cluster_native_lsst_layout.png)

The upper subfigure is 6×2pt+N; the lower is 4×2pt+N. Both use the
same logarithmic $`\Delta\chi^2`$ bounds and color scale.

Circles are the 25 eligible broad stress points and triangles are all 25
joint CPL Fisher points. Solid and dashed curves show the 68% and 95%
bounded, marginalized **4×2pt+N CPL Fisher** projection in
$`(\Omega_m,10^9A_s)`$. The 6×2pt+N check uses the same 25 Fisher
coordinates, completed with its additional parameters under the live
prior; these curves are not a 6×2pt+N Fisher forecast. Selection in the
full parameter space allows a focused point outside a two-dimensional
95% contour. Color saturates at $`\Delta\chi^2=1`$, and the dashed
horizontal line marks the 0.2 accuracy target.

All 25 CPL focused points pass for both likelihoods. Among the 25 eligible
broad stress points, all pass for 4×2pt+N and 9 exceed 0.2 for
6×2pt+N. Seed 148 is recorded in the scan but excluded from these
broad accuracy scores because its raised reference is unstable.
[Saved Fisher contours](../fisher_reference/w0wa/contours.json) ·
[Focused and broad point banks](../fisher_reference/w0wa/)

**Step :one:**: Redraw the paired LSST-layout figure from the saved
measurements.

```bash
python projects/des_cluster/tests/data_vector/plot_cluster_nmodels_layout.py
```

The 6×2pt+N setting uses global level 2 because level 1 exceeded 0.2
on two focused rows. The broad-prior study below has a separate
postprocessing decision. [4×2pt+N pointwise scores](figures/focused_cluster_4x2pt_N.txt) ·
[6×2pt+N pointwise scores](figures/focused_cluster_6x2pt_N.txt)

#### Broad-prior stress points <a name="native_integration_selection"></a>

The separate [50-point broad bank](../fisher_reference/w0wa/native_broad_50.npz)
starts with draws from the full live 6×2pt+N prior and retains only points
also supported by the 4×2pt+N prior. It took 83 candidate seeds to retain
50 full points (every sampled parameter); the [provenance](../fisher_reference/w0wa/native_broad_50_provenance.json)
records every retained seed and the rejected seeds. The scan uses 25
eligible stress rows:

- five with the largest clustering-amplitude ratio;
- five with the largest mass–richness amplitude `DES_CL_LNLAMBDA0`;
- five with the largest selection-bias scale `DES_CL_R0`;
- ten other draws.

It evaluates 23 candidate settings, including global levels up to 16 and
local multipliers, for both cluster likelihoods. Its passing candidates
and timing-based selection apply to postprocessing on these tested
tails; they do not veto the MCMC setting.

The scan also measures seed 148 but excludes it from the accuracy
selection, then takes the next bank draw so 25 eligible rows remain.
At this supported broad point the 6×2pt+N reference with global level
10 and every local factor 3 differs from the local-factor-4 check by
$`\Delta\chi^2=89.15`$. It cannot serve as a converged reference for
choosing a candidate there. The [exception record](../fisher_reference/w0wa/native_reference_exceptions.json)
is tied to this bank's SHA-256; a regenerated bank does not inherit it.
The measured exception stays in the pointwise output and is labeled in
the selection table and figure. The resulting recommendation covers
the 25 eligible points, not every point in the full prior hypercube.

#### Native integration refinement for postprocessing <a name="native_integration_results"></a>

Ten of the 23 candidates pass both reference comparisons at every one
of the 25 eligible broad points for both cluster likelihoods. The
selected postprocessing setting is global `integration_accuracy: 5`
with all seven local multipliers at 1. Its largest $`\Delta\chi^2`$
is $`8.55\times10^{-5}`$ for 4×2pt+N and 0.142 for 6×2pt+N. The
sum of the two mean CosmoLike times is 1.67 seconds per changing point,
versus 9.77 seconds for the level-10, local-×3 reference at eight
OpenMP threads. Level 7 with the same local multipliers also passes,
but takes 4.07 seconds. The extra accuracy therefore has a measured
cost here; the gray band marks level 5 for the tested broad tails.

<img src="figures/native_integration_candidates.png" width="900" alt="DES Cluster 4×2pt+N and 6×2pt+N native integration accuracy and evaluation time across 23 candidate settings">

The upper panel shows the largest prediction distance at the eligible
stress points. Its dashed line is the $`\Delta\chi^2=0.2`$ target. The
lower panel shows the change in CosmoLike evaluation time relative to
the reference. The annotation identifies seed 148, which is measured
but excluded from the selection because its 6×2pt+N reference grids
disagree by $`\Delta\chi^2=89.15`$. The largest reference-grid drift
among the 25 eligible points is 0.00101. [Selection table](figures/native_integration_selection.txt) ·
[4×2pt+N pointwise scores](figures/native_integration_cluster_4x2pt_N.txt) ·
[6×2pt+N pointwise scores](figures/native_integration_cluster_6x2pt_N.txt) ·
[Reference-grid stability by point](figures/native_reference_stability.txt)

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings. The shared test units README of
> Cosmolike Core, FAQ "How much RAM should I allow for a data-vector
> run?", explains the estimate, and the appendix section
> [FAQ: How do I run the tests on a cluster?](#memory_estimate) says how
> to run it for this project.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in an activated `Cocoa/` directory after `source start_cocoa.sh`.
Each output command takes a fresh directory.

**Step :one:**: Build the focused and broad point banks for the current
likelihood. Both commands below read them from
`chains/prepare_native_integration_points/`. The end-to-end runner builds
a separate copy in each run folder.

```bash
python projects/des_cluster/tests/fisher_reference/prepare_native_integration_points.py
```

**Step :two:**: Score every focused point at four OpenMP threads and one BLAS
thread.

```bash
COCOA_TEST_OMP_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 COBAYA_NOMPI=1 \
  python projects/des_cluster/tests/data_vector/test_native_integration_accuracy.py \
  --focused-output projects/des_cluster/chains/native_integration/focused_run
```

**Step :three:**: Scan broad points at eight OpenMP threads and one BLAS
thread. The scan accepts any thread count and writes it next to its
times, which compare only with times at the same count; the committed
records use eight.

```bash
COCOA_TEST_OMP_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 COBAYA_NOMPI=1 \
  python projects/des_cluster/tests/data_vector/test_native_integration_accuracy.py \
  --native-output projects/des_cluster/chains/native_integration/broad_run
```

The broad run writes a pointwise table, a selection table and the
`native_integration_candidates.png` figure in its chosen output folder.

### Accuracy checks (`test_accuracy.py`, A1-A6) <a name="accuracy_checks"></a>

Checks A1 (4x2pt + N), A2 (6x2pt + N), A3 (cosmic shear), A4 (2x2pt),
and A5 (3x2pt), all with NLA, and A6 (3x2pt with TATT) evaluate the
frozen configuration again at its frozen point, with every numerical
setting pushed far beyond the defaults at once. They report the
$\Delta\chi^2$ between the high-accuracy evaluation and the stored
default-settings reference: the numerical error of the defaults.
There is no pass/fail.

The shared accuracy checks (the CosmoLike core README, section
"Accuracy checks") document the setting meanings and the cost order for
settling them. Table 9 lists this project's pushed values.

**Table 9.** The pushed values of checks A1-A6.

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `integration_accuracy` (cosmolike) | 10 |
| `lmax` (cosmolike) | 200000 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

Table 10 gives the combined prediction distances at the frozen
fiducial.

**Table 10.** Distance of the prediction with every setting
pushed from the default prediction, at the frozen fiducial.

| Likelihood | Alignment | Δχ² to the combined refinement |
| --- | --- | ---: |
| 4×2pt+N | NLA | 0.00458 |
| 6×2pt+N | NLA | 0.00609 |
| Cosmic shear | NLA | 0.000124 |
| 2×2pt | NLA | 0.00418 |
| 3×2pt | NLA | 0.00454 |
| 3×2pt | TATT | 0.00484 |

These single-point distances include cross terms among the changed
controls. They do not replace the [25-point focused check](#native_integration_accuracy).
[Saved fiducial scores](figures/accuracy_combined_fiducial.txt)

`integration_accuracy` is the global integration level: a higher level
selects more nodes in cosmolike's fixed-order Gauss-Legendre quadratures,
the cluster mass integrals included. The MCMC level is 1 for 4×2pt+N,
2 for 6×2pt+N, and 0 in the galaxy-only likelihoods. The radial rules of
the angular spectra reach their largest table, 8192 nodes per panel, at
level 7, so level 10 is at the top of those ladders.

This fiducial comparison raises `accuracyboost` to 3. The separate
[FoM ladder](#fom-convergence) tests boost 4 for derivative convergence;
neither value changes the MCMC setting.

The numbers are those of the scale cuts in each example's mask, which
hide the smallest scales, where the numerical error is largest.
`validation/knob_sweep.py` measures the settings one at a time on the
cluster combinations with the small scales visible.

TATT gets one check, A6: the TATT tables enter cosmic shear and
galaxy-galaxy lensing, and the 3x2pt vector holds both blocks.

> [!NOTE]
> High-accuracy evaluations take minutes.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the tests. Run one of these alternatives.

The accuracy checks only:

```bash
python -m pytest -s projects/des_cluster/tests/data_vector/test_accuracy.py
```

The other data-vector tests:

```bash
python -m pytest -s projects/des_cluster/tests/data_vector \
  --ignore projects/des_cluster/tests/data_vector/test_accuracy.py
```

#### All-settings cost diagnostic <a name="accuracy_cost"></a>

The single-control accuracy checks compare predictions with the MCMC
setting. The cost diagnostic compares every candidate with one fully
refined prediction at the same broad-prior point, mask and covariance.
It reports the prediction distance $`\Delta\chi^2`$ and both the total
CAMB-plus-CosmoLike and CosmoLike-only time. Current runs time one changing
point after one warm-up, with the timing OpenMP count and one BLAS thread.
The linked archived record used ten points at four OpenMP threads.
The 50-point bank supplies the highest clustering-amplitude
ratio (seed 208 in the current bank), and the focused bank supplies the timing point.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Choose fresh output directories for each run.

**Step :one:**: Set five OpenMP threads and one BLAS thread. The measured
runs (Steps :four: and :seven:) time the configurations and refuse
another count; on a machine with fewer than five cores, set
`OMP_NUM_THREADS` and `COCOA_TEST_OMP_THREADS` to the number of cores.

- Linux

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Save the target point and timing coordinates with their
source hashes.

```bash
python projects/des_cluster/tests/fisher_reference/prepare_native_integration_points.py
python projects/des_cluster/tests/data_vector/prepare_cost_points.py \
  --banks projects/des_cluster/chains/prepare_native_integration_points \
  --output projects/des_cluster/chains/accuracy_diagnostic/points
```

**Step :three:**: Check the fully resolved configuration and every candidate without
evaluating a model.

```bash
python projects/des_cluster/tests/data_vector/test_accuracy.py diagnose --config projects/des_cluster/EXAMPLE_EVALUATE5.yaml --point projects/des_cluster/chains/accuracy_diagnostic/points/point.yaml --timing-points projects/des_cluster/chains/accuracy_diagnostic/points/timing_points.txt --native-selection projects/des_cluster/tests/data_vector/figures/native_integration_selection.txt --dry-run
```

**Step :four:**: Measure the candidate grid against the high-controls
reference.

```bash
python projects/des_cluster/tests/data_vector/test_accuracy.py diagnose --config projects/des_cluster/EXAMPLE_EVALUATE5.yaml --point projects/des_cluster/chains/accuracy_diagnostic/points/point.yaml --timing-points projects/des_cluster/chains/accuracy_diagnostic/points/timing_points.txt --native-selection projects/des_cluster/tests/data_vector/figures/native_integration_selection.txt --output projects/des_cluster/chains/accuracy_diagnostic/base
```

**Step :five:**: At two OpenMP threads, evaluate the same reference with all
seven local integrations multiplied by four. This reference is checked
at the same thread count as the finer one.

```bash
COCOA_TEST_OMP_THREADS=2 OMP_NUM_THREADS=2 python projects/des_cluster/tests/data_vector/test_accuracy.py diagnose --config projects/des_cluster/EXAMPLE_EVALUATE5.yaml --point projects/des_cluster/chains/accuracy_diagnostic/points/point.yaml --timing-points projects/des_cluster/chains/accuracy_diagnostic/points/timing_points.txt --reference-only-local 4 --output projects/des_cluster/chains/accuracy_diagnostic/local4
```

**Step :six:**: Repeat with local multiplier five for the independent
reference-stability check.

```bash
COCOA_TEST_OMP_THREADS=2 OMP_NUM_THREADS=2 python projects/des_cluster/tests/data_vector/test_accuracy.py diagnose --config projects/des_cluster/EXAMPLE_EVALUATE5.yaml --point projects/des_cluster/chains/accuracy_diagnostic/points/point.yaml --timing-points projects/des_cluster/chains/accuracy_diagnostic/points/timing_points.txt --reference-only-local 5 --output projects/des_cluster/chains/accuracy_diagnostic/local5
```

**Step :seven:**: Rescore the saved candidate vectors against both local
references and include the setting selected by the [broad native
scan](#native_integration_accuracy).

```bash
python projects/des_cluster/tests/data_vector/test_accuracy.py diagnose --config projects/des_cluster/EXAMPLE_EVALUATE5.yaml --point projects/des_cluster/chains/accuracy_diagnostic/points/point.yaml --timing-points projects/des_cluster/chains/accuracy_diagnostic/points/timing_points.txt --refine-from projects/des_cluster/chains/accuracy_diagnostic/base --native-selection projects/des_cluster/tests/data_vector/figures/native_integration_selection.txt --accuracy-only-anchor projects/des_cluster/chains/accuracy_diagnostic/local4 --accuracy-only-finer projects/des_cluster/chains/accuracy_diagnostic/local5 --output projects/des_cluster/chains/accuracy_diagnostic/refined
```

**Step :eight:**: Redraw the measured figure from its output directory.

```bash
python projects/des_cluster/tests/data_vector/test_accuracy.py diagnose --replot projects/des_cluster/chains/accuracy_diagnostic/refined
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="DES Cluster 6×2pt+N broad point 44: prediction distance against the validated level-10 local-×4 reference and total and CosmoLike timing for each numerical setting">

The high-controls level-10 reference with all seven local factors at
×4 differs from the independently computed local-×5 vector by only
$`\Delta\chi^2=4.25\times10^{-11}`$.

At this **single broad point**, the MCMC setting is 0.463 from that
reference. The setting selected by
the [25-point native scan](#native_integration_results), level 5 with
local factors at 1, gives 0.337 when all other controls remain
ordinary. Raising the other controls with it gives 0.00126 against
both references. The measured total and CosmoLike times for that
combined setting are 25.27 and 2.60 seconds per changing point,
versus 49.20 and 26.62 seconds for the full reference.

Raising only `accuracyboost` to 1.5 gives 0.0742 at this point in
2.49 seconds of total time, but that one-point result does not cover
the other 24 broad stress points. The native scan chooses the
postprocessing integration level across those points; this diagnostic
shows why its native choice alone is not enough for postprocessing
accuracy.

Red crosses in the figure fail the 0.2 target against at least one
reference, blue circles pass, and the reference has zero distance by
definition. The linked record averages ten changing cosmology and nuisance points
after a warm-up at four OpenMP threads and one BLAS thread. The two
time panels have different denominators: the total time relative to
the total time of the reference, and the CosmoLike time relative to the
CosmoLike time of the reference. The two percentages therefore cannot
be subtracted from each other. [Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Theory vectors and precision](figures/accuracy_diagnostic/vectors.npz) ·
[Reference stability](figures/accuracy_diagnostic/reference_stability.npz)

### N-random-models accuracy check <a name="nmodels_check"></a>

**Mechanism** (the CosmoLike core README, section "The N-random-models check").

#### How the points are drawn <a name="nmodels_draw"></a>

Use optical DES Y3 3×2pt as `EXAMPLE_EVALUATE4.yaml` runs it in its
samplers (IA modeling: NLA), with its priors.
Draw 50 points over the sampled cosmological and
nuisance parameters, starting model $`m`$ at seed $`137+m`$ with $`m=0`$
for the first model. A draw that fails a joint prior cut is replaced
using the same seed's random stream. The priors enforce
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$, with each lens bin
normalized by its fiducial amplitude in the evaluation YAML.

Compare each ordinary prediction with the saved prediction at the same
point using the [combined refinements](#accuracy_checks). The two vectors
share the survey mask and covariance. The measured Δχ² values are
reported against the advisory target of 0.2.

The ordinary prediction keeps the CAMB settings of the evaluation YAML,
as its samplers run them (Table 11).

**Table 11.** The CAMB settings of the ordinary prediction of
the N-random-models check.

| Ordinary CAMB control | Value |
| --- | ---: |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| Requested `kmax` (Mpc⁻¹) | 10 |

The effective ordinary cutoff is 10 Mpc⁻¹.
The pushed model takes each numerical CAMB control as the larger of the
example's value and the pushed one, so it never lowers a control. It
requests `kmax: 50` Mpc⁻¹ in CAMB and reaches 120 Mpc⁻¹ because
CosmoLike requests power to `kmax_boltzmann × accuracyboost`.

`tests/frozen/nmodels_example4.npz` stores the accepted points, the
pushed predictions and the masked precision. Each test run evaluates
the ordinary predictions and reads that saved file.

#### Measured N-random-models results <a name="nmodels_results"></a>

All 50 broad-prior predictions exceeded the advisory target. The smallest
Δχ² was 84.53 (seed 159), the median was 1888.89, and the largest was
11427.27 (seed 165). These broad draws show that the ordinary setting is
insufficient for postprocessing over this prior. They do not decide the
MCMC setting, which must be checked on focused points.

#### The optical N-random-models figure <a name="nmodels_figure"></a>

![DES Cluster optical NLA 3×2pt prediction distance at 50 prior draws](figures/accuracy_nmodels_example4_seed137.png)

This is the separate optical 3×2pt NLA broad-prior advisory check. It
has no optical Fisher-focused bank or matching contours. The cluster
native-integration CPL stress points and their matching Fisher projection
appear in the [4×2pt+N and 6×2pt+N figures](#native_integration_accuracy)
above. A model-matched, combined CAMB+CosmoLike 75-point cluster figure
has not yet been measured; these native figures must not be read as that
result.

The plot relates Δχ² to the matter density and the clustering-amplitude
ratio above. The dashed line marks Δχ² = 0.2. All point colors saturate
at Δχ² = 1, and the vertical axes show the measured distances.
[Plotted values](figures/accuracy_nmodels_example4_seed137.txt)

The saved hybrid-emulator Fisher reference covers the cluster 4×2pt+N
likelihood. [Saved cluster contours](../fisher_reference/w0wa/contours.json)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The check
measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Compare the ordinary predictions with the saved vectors.

```bash
python -m pytest -s projects/des_cluster/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints where it wrote the figure and its plotted values.
`COCOA_ACCURACY_NMODELS_FIGURES` can set that directory.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

Mechanism (the CosmoLike core README, section "Photo-z convention checks"):
the frozen cosmic-shear fiducial under the default, each alternative
convention, and the default again. Every likelihood of this project
reads the two photo-z keys, and this check is the only test that
moves them; the round trip back to the default must reproduce the
first printed data vector (9 significant digits) entry for entry.

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with
`COCOA_PROJECT=des_cluster`. Its Step :three: draws the two figures
below into `chains/generate_photoz_convention_figure/`.

The figures compare four NLA cosmic-shear predictions at the same
frozen optical DES Y3 fiducial. Each panel shows one source-bin pair
against the default cubic-spline, bin-edge reading of $`n(z)`$. The
sample-point reading shifts the shown masked $`\xi_\pm`$ entries more
than either interpolation change. These are convention responses, not
the accuracy threshold used for MCMC settings.

![DES Cluster optical cosmic-shear response to reading redshifts at sample points instead of bin edges](figures/photoz_zmid_dxi.png)

![DES Cluster optical cosmic-shear response to linear and Steffen interpolation instead of cubic splines](figures/photoz_interp_dxi.png)

### The non-Limber galaxy-galaxy lensing check (`test_nonlimber_ggl.py`) <a name="nonlimber_ggl"></a>

Mechanism and assertions (the CosmoLike core README, section "Non-Limber checks"):
in this project galaxy-galaxy lensing defaults to Limber
(`adopt_limber_gs: 1`), because its lensing kernel is broad; galaxy
clustering has its own key, `adopt_limber_gg` (next section). Every
likelihood of this project reads the two keys, the cluster
combinations included, and these two checks are the only tests that
flip them. The test runs on the frozen 3x2pt fiducial and prints the
contribution of each lens-source pair.

> [!NOTE]
> Both non-Limber checks pin $\Delta\chi^2$ to the value recorded in the
> test file, within 5%:
> $\Delta\chi^2 = 0.012479$ for galaxy-galaxy lensing and
> $\Delta\chi^2 = 7.08798$ for galaxy clustering, at the frozen 3x2pt
> fiducial with NLA.

The scan uses a prior box ($\Omega_m$ in $[0.2, 0.5]$, $w_0 + w_a$ in
$[-3, -0.01]$; 25 drawn and 5 held models, seed base 137) with the
examples' amplitude cut, which keeps the ratio
$(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8$ over the sampled
lens bins. The Limber choice holds at every held model (maximum
$\Delta\chi^2 = 0.134$ at the production cap 150) but not at every
drawn one: 7 of 25 drawn models are at or above 0.2, with a maximum of
$\Delta\chi^2 = 1.01$.

The drawn models above 0.2 carry $A_s$ up to $5.0\times10^{-9}$ or NLA
amplitudes (`DES_A1_1`, flat in $[-5, 5]$) up to 4.8, and are accepted.
The galaxy-shear intrinsic-alignment (GI) term carries a Limber error 2
to 3 times the clustering one, because the intrinsic shear follows the
tidal field, and it grows with the IA amplitudes while the covariance
stays fiducial.

### The non-Limber galaxy clustering check (`test_nonlimber_gg.py`) <a name="nonlimber_gg"></a>

Mechanism and assertions (the CosmoLike core README, section "Non-Limber checks"):
galaxy clustering defaults to non-Limber (`adopt_limber_gg: 0`) in
this project, in the cluster combinations too. The test runs on the
frozen 3x2pt fiducial and prints the contribution of each lens bin;
the measured value is pinned in the note above.

### The cold dark matter + baryon halo field (`test_neutrino_cb.py`) <a name="neutrino_cb"></a>

All halo statistics use the cold dark matter + baryon (cb) field. The
variance integrates its linear spectrum at each scale factor, and the
Lagrangian radius and mass function use $\rho_{cb}$. The test supplies
CAMB tables from the independent Python reference (three degenerate
massive neutrinos) through the same interface as the likelihood. It checks:

1. Changing only cb inputs leaves the diagnostic total-matter variance unchanged.
2. With zero neutrino density and identical spectra, both variance fields agree exactly at a = 1, 0.8, 0.55 and 0.3.
3. Both fields agree with independent Simpson quadrature at five masses from $10^{13}$ to $10^{15} M_\odot/h$, those four scale factors, and $\Omega_\nu h^2$ = 0.00083 and 0.00644, to $10^{-4}$.
4. The cb counts increase and cluster bias decreases relative to a synthetic total-matter halo input. The galaxy clustering block stays bit-identical (4x2pt + N computes no shear blocks). The comparison feeds total power and zero neutrino density to the halo inputs; there is no production field switch.
5. Changing the neutrino density or cb spectrum invalidates the variance cache. Restoring the original inputs restores the full data vector bit for bit. The variance recomputed at 1, 8 and again 4 OpenMP threads is identical.
6. Asking for cb variance without its spectrum stops with a message naming the missing input (tested in a child process).

The independent reference integrates $P_{cb}(k,z)$ at each redshift
and uses the resulting mass-dependent cb growth,
$D_{cb}(M,z)=\sigma_{cb}(M,z)/\sigma_{cb}(M,0)$, in the concentration;
its non-halo growth factor follows the external DES convention.

### The sector-ladder cache check (`test_cache_consistency.py`) <a name="cache_ladder"></a>

The shared ladder mechanism (why only mixed update sequences expose
a partial-invalidation bug, and the bitwise contract) is described in
the shared checks (the CosmoLike core README, section "The sector-ladder cache check").

Here the cluster tables are keyed on combinations of the sector keys.
The tables are the richness-weighted mass integrals, the one-halo
lensing table, the cluster kernels and the Limber spectra of every
cluster pair. The sector keys are the cosmology, the mass-observable
relation, the cluster redshift kernels, the photo-z shifts, the
intrinsic alignment and the galaxy bias.

The joint data vector has seven blocks: `ss` (cosmic shear), `gs`
(galaxy-galaxy lensing), `gg` (galaxy clustering), `cg` (cluster x
galaxy), `N` (cluster counts), `cc` (cluster clustering), `cs`
(cluster lensing). The test walks a deterministic ladder in one
process, three steps per sector, evaluating after every step
(Table 12).

**Table 12.** The sectors of the cluster ladder, the parameters
each moves and the blocks that must move.

| sector | parameters moved | blocks that must move |
|---|---|---|
| cosmology | `omegam`, `H0`, `As_1e9` | every block |
| intrinsic alignment | `DES_A1_1`, `DES_A1_2` | `ss`, `gs`, `cs` |
| source photo-z | every `DES_DZ_S` | `ss`, `gs`, `cs` |
| lens photo-z | every `DES_DZ_L` | `gs`, `gg`, `cg` |
| shear calibration | every `DES_M` | `ss`, `gs`, `cs` |
| galaxy bias | every `DES_B1` | `gs`, `gg`, `cg` |
| point mass (6x2pt + N only) | every `DES_PM` | `gs` |
| mass-observable relation | `DES_CL_LNLAMBDA0`, `DES_CL_A_LAMBDA`, `DES_CL_SIGMA_INT`, `DES_CL_B_LAMBDA` | `cg`, `N`, `cc`, `cs` |
| selection bias | `DES_CL_BS1`, `DES_CL_BS2`, `DES_CL_R0` | `cg`, `cc`, `cs` |

The cluster blocks read the galaxy-side sectors through their second
leg: cluster lensing carries the sources, cluster x galaxy carries
the lenses. 4x2pt + N has no `ss` and no `gs` block and fixes the
point masses at zero, so its ladder has no point-mass phase.

What must hold, for each combination:

1. every step changes every unmasked entry of the blocks its sector
   enters, and leaves every other block bitwise unchanged;
2. the shear-calibration steps equal the analytic rescale to
   $10^{-12}$: cosmic shear by $(1+m_i)(1+m_j)$, galaxy-galaxy lensing
   and cluster lensing by the $(1+m_j)$ of their source bin $j$, every
   other block by nothing. Here $m_i$ is the multiplicative shear
   calibration of source bin $i$;
3. the selection-bias steps equal the rescale by the selection factor
   $B(\theta)$ of eq. (23) to $10^{-12}$: cluster lensing and cluster x
   galaxy by one factor, cluster clustering by its square, the counts
   by nothing;
4. a no-op update changes nothing;
5. after a scramble (every sector moved at once), and after moving
   each sector alone, returning to the ladder's final point
   reproduces the recorded data vector and $\chi^2$ bit for bit;
6. a second instance walking the mirrored sector order lands on the
   same vector bit for bit;
7. a fresh process that evaluates the final point as its first and
   only evaluation computes the same vector and $\chi^2$ bit for bit.

Check 7 is the one that sees a table filled at the first point and
never rebuilt: every path inside one process shares that table, so
checks 5 and 6 agree with each other and only a process that starts
at the final point disagrees.

### The TATT sector ladder (`test_cache_consistency_tatt.py`) <a name="cache_ladder_tatt"></a>

The ladder above runs NLA, the only intrinsic-alignment model of the
cluster combinations, so it never reaches the FAST-PT tables TATT
adds, nor the code that rebuilds them.
This test walks the ladder of the des_y3 project on the galaxy-only
3x2pt likelihood with TATT, evaluating after every step. The ladder
has three cosmology steps, then three steps of each of these sectors:

- the intrinsic alignment (`DES_A1_1`, `DES_A1_2`, `DES_A2_1`,
  `DES_A2_2`, `DES_BTA_1`);
- the source photo-z;
- the lens photo-z (every `DES_DZ_L` and the stretch `DES_DZ2_L5`);
- the shear calibration.

It then scrambles every
sector at once (galaxy bias and point mass included) and returns to
the ladder's final point. What must hold:

1. every step changes the data vector;
2. the shear-calibration steps equal the analytic rescale to
   $10^{-12}$: cosmic shear by $(1+m_i)(1+m_j)$, galaxy-galaxy lensing
   by the $(1+m_j)$ of its source bin $j$, galaxy clustering by nothing;
3. a no-op update changes nothing;
4. the return after the scramble reproduces the recorded data vector
   and $\chi^2$ bit for bit;
5. a second instance walking the mirrored sector order lands on the
   same vector bit for bit.

The NLA ladder of the galaxy-only likelihoods is not repeated: the
`ss`, `gs`, and `gg` blocks of 6x2pt + N already walk it.

### The non-Limber early-exit tolerance checks (`test_nonlimber.py`) <a name="nonlimber_tolerance"></a>

The non-Limber $C_\ell$ of $w(\theta)$ (and of $\gamma_t$ where
`adopt_limber_gs: 0`) are computed in blocks of 16 multipoles. A lens
bin (clustering) or lens-source pair (lensing) whose $C_\ell$ agrees
with the Limber $C_\ell$ within a tolerance at the end of a block takes
the Limber values from there: the early exit.

The switch multipole is an integer that moves with the parameters, so a
finite-difference derivative whose stencil straddles a switch sees a
step in the model, which a Fisher matrix reads as information.

The likelihood keys `nonlimber_tolerance_gg: 0.002` and
`nonlimber_tolerance_gs: 0.01` set the tolerances; `0` removes the
exit, the setting Fisher derivatives use. An `accuracyboost` above 1
divides the tolerances in use by $1 + 2\,(\mathrm{boost} - 1)$. The
Fourier data vectors never take the exit.

This project keeps the early exit at the core defaults in production:
at the fiducial it moves the vector by $\delta^T C^{-1} \delta$ =
1.3939e-4, far below the 0.2 band.

Fisher derivatives and stencil-noise measurements run with both
tolerances at 0, because the switch multipole puts steps into
finite-difference derivatives: the $w_0$ column of Table 13
drops from 2.967e-3 to 9.548e-4. The derivative helpers of
`cosmolike_notebook_utils/fisher.py` switch the exit off for each
evaluation and restore the yaml values afterwards. The production cap
stays at the cosmolike default, `lmax_nonlimber: 150`.

`test_nonlimber.py` builds the 3x2pt NLA model (`example4`) once and
runs the shared tolerance checks of the CosmoLike core
(`shared_test_units/suites.py`):

1. tests 1-2: the frozen $\chi^2$, the documented defaults and a
   bit-for-bit tolerance round trip;
2. test 3: tolerance 0 moves only $\gamma_t$ and $w(\theta)$, by a
   bounded $\delta^T C^{-1} \delta$;
3. test 4: the stencil noise of the $w_0$, $w_a$ and `DES_B1_5`
   derivative columns, with and without the early exit;
4. test 5: the FKEM hand-off at the caps `lmax_nonlimber` = 150 and 200;
5. test 6: the low-rank (SVD) engine next to FKEM at caps 150 and 200,
   with the galaxy-shear cap matched between the engines in each pair;
6. test 7: a negative or nonfinite tolerance is refused;
7. test 8: the accuracy-boost scaling of the tolerances in use;
8. test 9: the production state returns bit for bit.

In test 5, a step at the hand-off would raise the noise at the lower
cap, where the FKEM-Limber difference is largest.

The noise $\sigma$ is the stencil-noise estimate of
`cosmolike_notebook_utils/fisher.py`: the jitter one evaluation adds to
a derivative column, from the fourth difference of the five predictions
of the stencil, in $\sqrt{\chi^2}$ units. The shared test units README
of Cosmolike Core, section "Checking a Fisher figure of merit", writes
it out. Table 13 gives $\sigma$, measured with four OpenMP threads.

**Table 13.** Stencil noise σ of three derivative columns, with
the MCMC early exit and with the exit off (tolerance 0), in √χ² units.

| stencil noise σ | w₀ | wₐ | `DES_B1_5` |
|---|---|---|---|
| default tolerances, cap 150 (MCMC setting) | 2.967e-3 | 9.428e-4 | 9.871e-13 |
| tolerance 0, cap 150 | 9.548e-4 | 1.791e-4 | 9.870e-13 |
| tolerance 0, cap 200 | 9.558e-4 | 1.797e-4 | 9.621e-13 |

[Measured non-Limber check output](figures/nonlimber_tolerance_measurements.txt)

These checks run the optical 3x2pt configuration. The cluster rows
($w_{cc}$, $w_{cg}$) follow the gg tolerance in the core, but this
optical check does not measure their response. $\gamma_t$ is Limber
here (`adopt_limber_gs: 1`), so only the clustering tolerance acts.
Turning the exit off moves the fiducial vector by
$\delta^T C^{-1} \delta$ = 1.3939e-4 ($w(\theta)$ only; test 3 bound
5e-4). The largest $|C_\ell^{\rm FKEM}/C_\ell^{\rm Limber} - 1|$ over
the lens bins is 1.6e-3 / 8.8e-4 at $\ell$ = 149 / 199.

The bounds:

- test 4 bounds every tolerance-0 column by 2e-3;
- test 5 allows cap 150 at most 1.1 times cap 200;
- test 6 allows the SVD noise at most 2.4 times FKEM with the
  galaxy-shear cap matched (measured in $w_0$: 1.0000 times FKEM at cap
  150 and 1.0088 times at cap 200).

**Step :one:**: Run the tolerance checks alone.

```bash
python -m pytest projects/des_cluster/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance -s
```

The separate [50-point broad-prior optical scan](figures/nonlimber_settings_scan_optical.txt)
compares caps 150 and 200 and five early-exit tolerance pairs against
cap 200 with the exit off. At the shipped cap and tolerances, its largest
distance is $`\Delta\chi^2=0.109`$; every point passes 0.2. Its
[pointwise arrays](figures/nonlimber_settings_scan_optical.npz) retain
the measurements. This optical 3×2pt result does not measure the cluster
correlations or the 6×2pt+N postprocessing setting. Galaxy–shear is
Limber in this example, so changing its tolerance has no effect on the
vector.

**Step :one:**: From the activated `Cocoa/` directory, run the optical
scan with a fresh output directory.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python projects/des_cluster/tests/data_vector/nonlimber_settings_scan.py --output projects/des_cluster/chains/nonlimber_scan/optical_run
```


## Live radial projection accuracy <a name="radial_projection_accuracy"></a>

**Mechanism** (the CosmoLike core README, section "Accuracy checks").
At each of three points, compare the ordinary CosmoLike integration and
CAMB settings of the live joint examples with higher ones. Score the
prediction difference on the same retained data rows with
$`E=\delta d^\mathsf{T}C^{-1}\delta d`$, where $`\delta d`$ is the
difference of the two predictions and $`C`$ the covariance.

`integration_accuracy` is the global integration-accuracy control:
increasing it raises the number of integration nodes across the
calculation. Nodes are the points where an integrand is evaluated.
The setting is an accuracy level, not a literal multiplier.

On top of this global setting, each angular power spectrum C_XY has its
own `integration_accuracy_xy` key, which multiplies the number of nodes
in that spectrum's radial integration only. For example,
`integration_accuracy_gg: 2` doubles the radial nodes of galaxy
clustering C_gg without increasing those of cosmic shear C_ss. Cluster
counts have a separate key, `integration_accuracy_n`, because they are
counts rather than an angular power spectrum.

The 4×2pt+N example uses global integration level 1 and local
multipliers of 1. The 6×2pt+N example uses global level 2,
cosmic shear ×4, galaxy–shear ×2 and its other multipliers at 1.
The counts use 1,024 nodes at the ordinary setting.
The test doubles one multiplier at a time and requires that only that
probe's block of the data vector changes (Table 14).

**Table 14.** Node counts and the largest total prediction
distance of the live radial projection checks.

| Case | gg nodes per panel | Galaxy–shear nodes per panel | Largest total prediction distance in the three checks |
| --- | ---: | ---: | ---: |
| 4×2pt+N | 256 | Masked | 0.0000312456 |
| 6×2pt+N | 512 | 1,024 | 0.000556568 |

The [measurement record](figures/radial_projection_accuracy.txt) gives all
six native-order and combined native/CAMB scores from the current settings.
The largest combined score is 0.000946. The maxima cover three paired points
at $H_0=61,69,77$, with the same
cosmology, nuisances and live mask in each pair. The combined reference
uses native integration level 3 and 2,048 count nodes at the ordinary
table boost. It uses CAMB `AccuracyBoost: 1.5`, `k_per_logint: 25`,
`kmax: 20` and `Accuracy.neutrino_q_boost: 1.5`, with the native
wavenumber request raised to match the coverage. The test checks the
total $E=\delta d^\mathsf{T}C^{-1}\delta d<0.2$ and reports the signed
change in data $\chi^2$ separately. It also varies one control at a time.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export COCOA_TEST_OMP_THREADS=4 OMP_NUM_THREADS=4 \
        OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE \
        OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export COCOA_TEST_OMP_THREADS=4 OMP_NUM_THREADS=4 \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OMP_DYNAMIC=FALSE \
        OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the [live projection accuracy checks](test_projection_accuracy.py).

    python -m pytest -s projects/des_cluster/tests/data_vector/test_projection_accuracy.py

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** Compare the candidate emulator's predictions with CAMB at
the same saved cosmologies and nuisance values. Score the prediction
differences using the benchmark mask and covariance.

CAMB supplies the reference distances and matter power. EMUL2 supplies
its own distances, matter power, sound horizon and σ₈. Both routes use
the H₀ values in the saved point tables.

The synthetic DES Y6-like 4×2pt+N mask retains 889 rows. Cluster abundances use
the linear cold-matter spectrum. For CPL, the candidate rescales Eisenstein–Hu
growth by the square root of the ratio of linear power in the CPL cosmology to
its matched ΛCDM cosmology at $k=0.05\,\mathrm{Mpc}^{-1}$.

<!-- hybrid-emulator figure -->
### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
of Table 15 and the emulator support cuts. Archived points and
plots retain the ranges recorded when they were generated.

**Table 15.** The analysis limits of the EMUL2 against CAMB
comparison.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The benchmark also carries the support caps of the EMUL2 examples
(Table 16), and the test folds them into the same box.

**Table 16.** The support caps of the EMUL2 examples.

| Cap | Condition |
| --- | --- |
| `emulator_ns_cap` | $`n_s \le 1.0625`$ |
| `emulator_w_cap` | $`w_0 \ge -1.35`$ |
| `emulator_w0pwa_cap` | $`w_0 + w_a \le -0.7`$ |

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are
listed as not scored; random and focused draws outside them are drawn
again.

### Saved comparison figures <a name="emulator_figures"></a>

The saved model tables intersect these limits with the project priors.

CAMB uses one massive neutrino at 0.06 eV, `AccuracyBoost: 1.05`,
`k_per_logint: 10` and `kmax: 10`.
Both groups vary the 30 sampled cosmology and nuisance coordinates; the
remaining fixed nuisance coordinates use the benchmark fiducial.

The comparison scores the squared prediction difference with the joint data
precision, $E=(d_{\rm emul}-d_{\rm CAMB})^\mathsf{T}C^{-1}(d_{\rm emul}-d_{\rm CAMB})$.
The plot shows 50 broad draws as open symbols and 25 focused draws as filled
symbols. Solid and dashed curves enclose 68% and 95% of the saved bounded,
nuisance-marginalized Fisher distribution.

The converged-reference comparison scored all 75 points with finite
distances. All 25 Fisher-focused points meet $`\Delta\chi^2<0.2`$
(maximum 0.0741); 23 of 50 broad-prior points meet that threshold
(maximum 1472.4). Broad failures therefore describe emulator behavior
away from the focused region; they do not veto the focused MCMC setting.
The measured [broad](figures/emulator_precision_w0wa_broad_distances.txt)
and [focused](figures/emulator_precision_w0wa_focused_distances.txt)
distance tables accompany the figure. The comparison uses the
[converged CPL reference](../fisher_reference/w0wa/reference.json).

![DES cluster EMUL2 versus CAMB distances on broad and Fisher-focused 4×2pt+N points](figures/emulator_precision_w0wa.png)

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The [saved CPL inputs](../fisher_reference/w0wa/) record both tables, numerical
settings, mask, priors and ordinary CAMB Fisher geometry.

**Physics guard.** The benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse the benchmark if its
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

> [!NOTE]
> The [CPL Fisher reference](../fisher_reference/w0wa/reference.json)
> records HMCode2020 and $`N_{\rm eff}=3.046`$. The full h/h2 and accuracy
> [audit](../fisher_reference/w0wa/fom_convergence.txt) passed: its largest
> FoM change was 0.606%, below the 1% guard.
> Its 25 saved joint rows are the source of the
> [cluster focused bank](../fisher_reference/w0wa/native_focused_25.npz).

### Running the comparison <a name="emulator_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
E5 treats large prediction errors as advisory. Missing CAMB predictions
or absence of any valid candidate comparison fail the test.

**Step :one:**: Set four OpenMP threads and one BLAS thread per rank. The
comparison measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the comparison. Run one of these alternatives.

- Pytest

      python -m pytest projects/des_cluster/tests/data_vector/test_emul2.py -k e5

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/des_cluster/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_cluster/tests/compare_emulator_camb.py --mpi --advisory

Use `--plot-only /path/to/run` to redraw a completed result. The
[archived ΛCDM figure](figures/emulator_precision.png) belongs to the
ΛCDM version of this benchmark. It has no saved Fisher calibration
record here, so it is not a source of new focused draws.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --validate-fisher-steps --save-fisher-contours`
rebuilds the saved reference of the CPL benchmark. It compares full Fisher
matrices at h and h/2 on the first joint setting and its higher confirmation
setting, then draws both point tables anew (Table 17).

**Table 17.** The two point tables of a saved reference and how the
run draws each.

| Table | How the run draws it |
| --- | --- |
| `prior_50.txt` | 50 uniform draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25.txt` | 25 draws from the bounded samples of the new Fisher matrix, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
calibration measures no times; set the count per MPI rank.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Compute a candidate reference.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to none python -m mpi4py \
        projects/des_cluster/tests/check_fom_convergence.py --mpi \
        --validate-fisher-steps --save-fisher-contours \
        --configuration tests/fisher_reference/w0wa/benchmark.yaml \
        --output projects/des_cluster/chains/fisher_reference_candidate/w0wa

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_cluster/tests/check_fom_convergence.py --mpi \
        --validate-fisher-steps --save-fisher-contours \
        --configuration tests/fisher_reference/w0wa/benchmark.yaml \
        --output projects/des_cluster/chains/fisher_reference_candidate/w0wa

`--configuration` (a path inside the project folder) names the 4x2pt + N
benchmark; without it the FoM check reads `EXAMPLE_EVALUATE5.yaml`
(6x2pt + N).

The run writes the candidate to `reference/` inside the output folder
and leaves `tests/fisher_reference/` unchanged. A usable candidate has
`quality: converged` in its `reference.json` and `passed=True` in
`fom_convergence_status.txt`; the focused-bank generator refuses an
approximate reference.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Fisher matrices of this
project (figures of merit, MCMC proposal covariances) use the first
joint rung of the `--ladder` runs (Table 18).

**Table 18.** The MCMC settings of the examples and the settings
of the Fisher forecasts.

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 1 (4×2pt+N), 2 (6×2pt+N) | 1 (4×2pt+N), 2 (6×2pt+N) |
| CosmoLike `integration_accuracy_ss` | 4 | 4 |
| CosmoLike `integration_accuracy_gs` | 2 | 2 |
| CosmoLike `integration_accuracy_gg`, `integration_accuracy_cg`, `integration_accuracy_n`, `integration_accuracy_cc`, `integration_accuracy_cs` | 1 | 1 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 16 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50). It also turns the non-Limber early exit off for
every derivative, because a switch multipole that moves with the
parameters puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)). The gg tolerance
also sets the early exit of the cluster $`w_{cc}`$ and $`w_{cg}`$.

### Measured FoM changes along the ladder <a name="fom_ladder_results"></a>

The measured 6×2pt+N `--ladder radial_then_joint` run (Table 19)
gives three FoM targets from one Fisher matrix: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$ with
$`w_0,w_a`$ marginalized; and $`(10^9 A_s,\Omega_m)`$ in ΛCDM, with
$`w_0=-1`$, $`w_a=0`$ fixed. Every ladder rung, Default included, runs with the early
exit off, so the column "Examples (early exit off) → Fisher setting"
measures only the accuracy controls. The ladder raises CAMB and
CosmoLike together, so the table does not separate CAMB's own share. A
negative entry means the coarser setting overestimates the FoM. The last
step, between the two highest rungs, decides the pass (below 1%).

**Table 19.** Estimated FoM change between consecutive rungs of
the 6×2pt+N ladder; a negative entry means the coarser setting
overestimates the FoM.

| Probe | FoM pair | Examples (early exit off) → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: |
| 6×2pt+N | $`(w_0,w_a)`$ | −0.277% | −0.0372% | −0.00566% |
| 6×2pt+N | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | −0.238% | −0.0140% | −0.00321% |
| 6×2pt+N | $`(10^9 A_s,\Omega_m)`$, ΛCDM | −0.0948% | −0.00621% | −0.00190% |

All three last steps pass the 1% FoM convergence guard. The Fisher
setting-to-next-rung changes are also below 0.04%. The
[saved ladder table and numerical settings](figures/fom_accuracy_6x2pt_N/fom_accuracy.tsv)
give every rung and the HMCode2020 and neutrino settings. The local
two-rank, two-thread-per-rank run took 5,137 seconds; the 96-core cluster
runtime is not yet measured.

Fisher matrices never use the MCMC example settings as they are: the
early exit is off for every derivative and the accuracy controls, CAMB
included, are raised to the Fisher setting. For the measured 6×2pt+N
benchmark, raising those controls changes the FoM by at most 0.277%
among the three reported targets.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains a
parameter pair after the other parameters, nuisance parameters included,
are marginalized; Table 19 lists the three pairs. The shared test units
README of Cosmolike Core, section "Checking a Fisher figure of merit",
defines it and explains the estimate: why one full Fisher calculation
at the default accuracy is enough, and why the higher settings
recompute only the derivatives that carry most of the forecast. This
project computes all derivatives at the ordinary settings of the live
`EXAMPLE_EVALUATE5.yaml`, with the non-Limber early exit disabled
throughout the baseline and every refinement. The step is 2.5% for
nonzero parameter values, shortened at prior boundaries. For a
zero-centered parameter it uses the specified absolute step or one
tenth of its proposal width.

### Quick screen <a name="fom_quick_screen"></a>

The [6×2pt+N](../../EXAMPLE_EVALUATE5.yaml) run uses CAMB with HMCode2020
(`halofit_version: mead2020`) and one massive neutrino of 0.06 eV. All settings keep CAMB `kmax: 10`.

Without `--ladder`, the check runs the four settings
below and passes when the estimated FoM change between the last two
(Highest → Highest+1) is below 1%. It keeps the non-Limber radial boost
at its example value, so it cannot find the Fisher setting for probes
with galaxy clustering; it is a quick check only. The Fisher setting
comes from the `--ladder` runs above.

All Fisher derivatives run with both non-Limber early-exit tolerances
set to zero when the interface supports them. This keeps a small
parameter shift from changing where a projection stops. Ordinary
emulator and CAMB comparison vectors use the benchmark tolerances.
The screen reports the three targets of Table 19 and passes only
when every target passes. Table 20 lists its four settings.

**Table 20.** The four settings of the quick screen.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` | 2 | 2 | 3 | 3 |
| CAMB `AccuracyBoost` | 1.05 | 2 | 3 | 4 |
| CAMB `k_per_logint` | 10 | 50 | 75 | 100 |

### Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread per rank. The
FoM checks measure no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Launch two MPI ranks on one machine.

- **6×2pt+N**

  - Linux

        "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
          --mca pml ob1 --mca btl vader,tcp,self \
          --bind-to none python -m mpi4py \
          projects/des_cluster/tests/check_fom_convergence.py --mpi \
          --configuration EXAMPLE_EVALUATE5.yaml \
          --points projects/des_cluster/tests/fisher_reference/w0wa/prior_50.txt \
          --output projects/des_cluster/chains/fom_6x2ptn

  - macOS (arm)

        mpirun -n 2 --oversubscribe --bind-to none python -m mpi4py \
          projects/des_cluster/tests/check_fom_convergence.py --mpi \
          --configuration EXAMPLE_EVALUATE5.yaml \
          --points projects/des_cluster/tests/fisher_reference/w0wa/prior_50.txt \
          --output projects/des_cluster/chains/fom_6x2ptn

The run directory contains `fisher/fom_accuracy.tsv`, the effective
settings for each tier, and the measured and omitted columns.

**Step :three:**: Run the 6×2pt+N ladder behind Table 19, with a
fresh `--output` folder. The run writes its rung table to
`fisher/fom_accuracy.tsv`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to none python -m mpi4py \
        projects/des_cluster/tests/check_fom_convergence.py --mpi \
        --ladder radial_then_joint \
        --output projects/des_cluster/chains/fom_ladder/6x2ptN

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_cluster/tests/check_fom_convergence.py --mpi \
        --ladder radial_then_joint \
        --output projects/des_cluster/chains/fom_ladder/6x2ptN

## Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

### :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins: source
  bins (whose shapes are measured) and lens bins (whose positions are
  counted). The synthetic DES Y6-like data set has four source bins, six
  MagLim lens bins (the 4×2pt+N combination uses bins 1-3), and three
  cluster redshift bins split in four richness bins; the DES Y3
  placeholder has four source bins and five redMaGiC lens bins.
- **Probes**: the blocks of the data vector (the section
  [The sector-ladder cache check](#cache_ladder) lists them). Cosmic
  shear ($`\xi_\pm`$, ss) correlates the shapes of source galaxies;
  galaxy-galaxy lensing ($`\gamma_t`$, gs) is the tangential shear of
  source galaxies around lens galaxies; galaxy clustering ($`w(\theta)`$,
  gg) correlates the positions of lens galaxies. The cluster blocks are
  the cluster counts (N), cluster clustering (cc), cluster × galaxy
  clustering (cg) and cluster lensing (cs).
- **Cosmic shear, 2×2pt, 3×2pt, 4×2pt+N, 6×2pt+N**: the likelihoods
  (Table 1 lists the examples). 4×2pt+N and 6×2pt+N are the cluster
  combinations of arXiv 2503.13631.
- **IA parameters**: the NLA amplitude and redshift index are
  `DES_A1_1` and `DES_A1_2`; TATT adds the tidal-torquing amplitude
  `DES_A2_1`, its index `DES_A2_2` and the density weighting
  `DES_BTA_1`.
- **FAST-PT, CFASTPT**: the perturbation-theory calculation of the TATT
  and one-loop galaxy-bias terms; FAST-PT is the Python implementation
  and CFASTPT the C one.

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2 and EMUL2; $`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
w0waCDM and CPL; and the FoM.

### :interrobang: FAQ: What are the other folders under tests? <a name="other_folders"></a>

An unqualified pytest run collects only `data_vector/` (`testpaths` in
`pytest.ini`), and `norecursedirs` keeps pytest out of `reference/`,
`validation/` and `lighthouse_reference/`; run each on its own
(Table 21).

**Table 21.** The other folders under `tests/`.

| folder | holds |
|---|---|
| `covariance/` | the covariance sector of the tests ([guide](../covariance/README.md)); run it in its own invocation |
| `reference/` | the independent Python reference model of the cluster observables and of the joint Gaussian covariance, with its own tests (`python -m pytest ./projects/des_cluster/tests/reference`) |
| `validation/` | the C code against the Python reference (`compare_reference.py`), the accuracy-setting sweep (`knob_sweep.py`), and the timing scripts |
| `lighthouse_reference/` | data vectors of the original cluster code (lighthouse), kept for comparison |

`test_neutrino_cb.py` imports `validation/compare_reference.py` and the
`reference/` modules `reference_cluster`, `ref_cosmology` and `ref_halo`.

### :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster: one exclusive node with all available memory
for 24 hours. Each socket runs 3 MPI ranks with 15 OpenMP threads each.
Its `#SBATCH` lines pin the maintainers' partition, qos and account; pass
other values as `sbatch` options when the cluster needs them.

For a batch job, follow the shared test units README of Cosmolike Core,
FAQ "How do I run the data-vector tests on a cluster?", with
`COCOA_PROJECT=des_cluster`, and check the memory with its estimate
step first. On a laptop, even one rank may not fit the finest settings
of the tests: run those steps on a cluster. The shared FAQs "How do I
move a run to a laptop?" and "How do I resume a run or repeat a step?"
cover the rest of a cluster run. The interactive node of that FAQ uses
another layout; for this project's layout, use the steps below.

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=6 --ntasks-per-node=6 --ntasks-per-socket=3 \
  --cpus-per-task=15 --exclusive --mem=0 --time=24:00:00
```

**Step :two:**: Set six MPI ranks, 15 OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=6 OMP_NUM_THREADS=15 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/des_cluster/tests/data_vector/run_end_to_end.sh --with-fisher
```

**What you get.** Results go to
`chains/data_vector_tests/<job id>/`; the shared FAQ "How do I run the
data-vector tests on a cluster?" describes them.

## Appendices about the stored inputs <a name="appendix_inputs"></a>

### :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a><a name="refreeze"></a>

The frozen regression checks load their likelihood configurations,
fiducials and data files from `frozen/`. The
[projection accuracy tests](test_projection_accuracy.py) and
[FoM convergence runs](../check_fom_convergence.py) use the live Evaluate YAMLs
and their data and masks. `test_neutrino_cb.py` builds its state from
the live `likelihood/combo_4x2pt_N.yaml` and
`data/des_cluster_y6_4x2ptN.dataset` through
`validation/compare_reference.py`, with dummy data-vector, mask and
covariance files.

The `frozen/` snapshot contains the files of Table 22.

**Table 22.** What this project's `frozen/` holds.

| `frozen/` entry | holds |
|---|---|
| `frozen_config_<example>.py` | the fully resolved Cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the two data sets. The synthetic DES Y6-like one: the dataset descriptors, the joint data vector, the covariance, the two masks, and the n(z) of the sources, the lenses, and the clusters. The DES Y3 placeholder: the dataset descriptor, the data vector, the covariance, the baseline mask, and the n(z) of the sources and the lenses. Plus the two data vectors generated for the galaxy-only examples, with their descriptors (next FAQ) |
| `reference_chi2.json` | the default-settings χ² of each configuration |
| `nmodels_example4.npz` | the stored points and high-accuracy vectors of the [N-random-models check](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2,3,4}.yaml` | snapshots kept only so a human can diff how the live examples drifted since the freeze |

The configuration modules record the settings and parameters resolved
at freeze time, including those inherited from `params_cluster.yaml`
and the other default files.

The files of the project's `data/` folder that no example reads stay out of the copy
(the all-ones mask of the DES Y3 placeholder data set, the baryon PCA
inputs, and the table of observed redMaPPer counts).

The frozen regression checks verify the snapshot against
`manifest_sha256.json` before evaluating a model. If a file differs,
the manifest check reports its path.
Shared manifest checks (the CosmoLike core README, section "Frozen references and the race check")

### :interrobang: FAQ: Why is the reference $\chi^2$ near zero? <a name="synthetic_vectors"></a>

Every reference test evaluates against a data vector that is, or is
close to, the model at the test's own point: the galaxy-only
references sit at $\chi^2 < 10^{-12}$, and the cluster ones
(`example1`, `example2`) at $\chi^2=1.0718\times10^{-4}$ and
$0.025698$, respectively, under the current MCMC settings
([saved scores](../frozen/reference_chi2.json)).

That is what a $\chi^2$ comparison needs. Away from the minimum the
$\chi^2$ responds linearly to tiny numerical changes, and a harmless
rounding-level shift reads as an alarming difference; near the minimum
the response is quadratic, so the $\Delta\chi^2 = 0.2$ limit of the
drift checks and the accuracy numbers measure the numerics.

The cluster combinations get such a vector from the project itself:
the shipped data vector, `data/des_cluster_y6.datavector`, is the model
at the fiducial point of the examples (Table I of arXiv 2503.13631), and
the frozen copy of that file serves `example1` and `example2`. The vector
was computed with the same physical model (the halo model's cb variance
at each redshift, non-Limber $w_{cc}$ and $w_{cg}$). Its earlier numerical
settings differ slightly from the current CAMB baseline and the
6×2pt+N shear and galaxy–shear integration multipliers. The current
examples therefore sit near, rather than exactly at, its minimum.

The galaxy-only likelihoods do not: the data vector of the DES Y3
placeholder is the real measurement, and the point of their examples
is not a fit to it. Their vectors are generated when the snapshot is
created, one per intrinsic-alignment model (Table 23).

**Table 23.** The data vectors generated for the galaxy-only
examples.

| data vector | generated from | serves |
|---|---|---|
| `frozen/data/synthetic_des_y3.dataset` | the 3x2pt model (`example4`) with NLA at the frozen point | the NLA tests of `example3`, `example4`, and `example4_2x2pt` |
| `frozen/data/tatt_des_y3.dataset` | the 3x2pt model (`example4`) with TATT at the TATT point | the TATT tests of the same three examples |

The full-length 3x2pt vector serves every galaxy-only probe (the
masks select their sections). The two examples therefore share their
numerical settings: `EXAMPLE_EVALUATE3.yaml` sets the
`kmax_boltzmann` of `EXAMPLE_EVALUATE4.yaml`, not the default of the
cosmic-shear likelihood.

### :interrobang: FAQ: Why do some tests start a process of their own? <a name="own_process"></a>

The cosmolike C layer keeps the dimensions of the data vector in
global variables and aborts a process that initializes a second
configuration with other dimensions. This project's tests use two
data sets (the 2812-entry joint vector of the cluster combinations
and the 900-entry vector of the DES Y3 placeholder), while pytest
runs every test file in one process.

The frozen reference, race-condition and accuracy checks build their
models in worker subprocesses. Each live projection accuracy test uses
its own subprocess through `own_process`.

The two ladders, the two non-Limber
checks, and the photo-z convention check read the full data vector
from the compiled interface and need several model builds to share
cosmolike's caches. The cluster ladder keeps pytest's process; each
galaxy-only test of that kind (`test_cache_consistency_tatt.py`,
`test_nonlimber_ggl.py`, `test_nonlimber_gg.py`,
`test_photoz_conventions.py`) restarts itself
in a process of its own, prints its report from there, and passes when that process
exits cleanly (the decorator `own_process` of `cocoa_test_utils.py`).
`test_neutrino_cb.py` (4x2pt + N, without cobaya) also runs in a
process of its own, because it sets cosmolike's C state by hand.
