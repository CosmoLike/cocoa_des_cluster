# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Reading a run and resuming it](#records)
6. [Appendix · Running on a cluster](#cluster)

## Overview of the tests <a name="the_tests"></a>

A predicted data vector tells us the mean signal in each bin. The covariance
tells us how much the measurements fluctuate together. A small error in a
correlation between two bins can matter if their difference is measured
precisely. The [data-vector tests](../data_vector/README.md) measure errors
in the mean. This suite asks how errors in the covariance affect the
constraints on cosmological parameters.

**Start with the [three profiles](#convergence).** The run compares MCMC,
Midpoint and Postprocessing, then repeats Postprocessing twice with finer
halo integrals. All five covariances use one set of derivatives and the
same simulated noise. The original Postprocessing covariance supplies the
noise and the 96-node baseline for the halo check.
The results are advisory. No accuracy threshold selects a setting, and
the runner leaves the covariance used for inference unchanged.

## Running the tests <a name="running"></a>

From the activated `Cocoa/` directory, first follow the
[build instructions](../../covariance/README.md#command_line). The explicit runner
requires covariance support. Standalone pytest skips the optional sector
when the project was compiled without it.

**Check the installation and inputs without computing a full covariance.**

```bash
source projects/des_cluster/tests/covariance/check_end_to_end.sh
```

**Budget for the full run.** The input check skips the full derivative
calculation and all five matrices. The full run computes the derivatives
once. MPI ranks then build complete matrices concurrently. Times in
this run describe the cost under that allocation. Measure production
performance separately on a quiet machine, one profile at a time.

**Run the component tests and the complete accuracy comparison.** Set the
MPI rank and OpenMP thread counts for the machine. For example, on ten cores
use the following settings.

```bash
export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE
```

```bash
source projects/des_cluster/tests/covariance/run_end_to_end.sh
```

The runner uses one BLAS thread per process and enables the slower halo
checks. For a standalone run, add `COCOA_HALO_SLOW=1` to the pytest
command to include those checks.

**Run just the component tests and the small numerical checks.**

```bash
python -m pytest projects/des_cluster/tests/covariance
```

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 6×2pt+N derivative
matrix once. Each column gives the change of the mean data vector for a
small change in one cosmological or nuisance parameter. The run keeps the
columns, parameter names, scale-cut indices, finite-difference steps and
Gaussian prior widths in `derivatives/fisher.npz`.

The 42 columns use the [data-vector Fisher ladder](../check_fom_convergence.py)
at **Highest**. CosmoLike uses `accuracyboost=3`, `integration_accuracy=2`
and `nonlimber_accuracyboost=32`. Both non-Limber early exits are off.
CAMB uses `AccuracyBoost=3` and `k_per_logint=75`. The
[6×2pt+N benchmark](../fisher_reference/w0wa/benchmark.yaml) has a neutrino
mass of 0.06 eV and varies both dark-energy coordinates around ΛCDM.
The run uses the full five-point derivative calculation for all columns.
It does not substitute the subset used to estimate stability in the
data-vector test.

The derivative and covariance calculations keep their respective fiducials fixed. The derivatives measure the
response of the survey observables at the data-vector benchmark. The
[production covariance](../../covariance/README.md) uses its own fiducial,
massless neutrinos and zero intrinsic alignment. The same derivative matrix
and the same covariance physics enter each row. Use the **relative FoM
changes** to judge numerical accuracy. The absolute FoMs combine two
fiducials and should not be quoted as a survey forecast.

### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the
[6×2pt+N MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC5.yaml)
and reconstructs the combined raised-control case in the
[measured diagnostic](../data_vector/figures/accuracy_diagnostic/diagnostic.json).
It checks the diagnostic's named case and its actual controls against the
MCMC configuration and case overrides. Midpoint is an intermediate
numerical experiment. It has no separate data-vector accuracy measurement.

**Table 1.** The three inputs share the production joint survey, noise and
[base integration settings](../../covariance/default.yaml). Only the
Gaussian radial rule changes among the quadrature rules. The two boosts
in the first and last parts of the table act on different codes.

| Setting | MCMC | Midpoint | Postprocessing |
| --- | ---: | ---: | ---: |
| Shared core table factor `core_accuracyboost` | 1 | 2 | 3 |
| Gaussian radial level `integration_accuracy_limber` | 1 | 2 | 3 |
| Gaussian nodes per radial panel | 128 | 256 | 512 |
| Halo level `integration_accuracy_halo`, inherited | 0 | 0 | 0 |
| Signal cutoff `ell_max` | 75,000 | 137,500 | 200,000 |
| Data-vector exclusive non-Limber cap | 150 | 150 | 150 |
| Covariance last corrected multipole `nonlimber_lmax` | 149 | 149 | 149 |
| FFTLog distance factor `nonlimber_accuracyboost` | 1 | 2 | 4 |
| FFTLog distance samples | 4,097 | 8,193 | 16,385 |
| CAMB `AccuracyBoost` | 1.05 | 1.525 | 2 |
| CAMB `k_per_logint` | 10 | 30 | 50 |
| CAMB input `kmax` in inverse Mpc | 10 | 30 | 50 |
| Likelihood `kmax_boltzmann` in inverse Mpc | 10 | 25 | 40 |
| Effective CAMB range in inverse Mpc | 10 | 50 | 120 |

The covariance uses a **single radial rule for all galaxy, cluster and
shear pairs**. With common positive weights and nonnegative power, the
baseline Limber field matrix is a sum of weighted outer products. This
keeps every linear combination of fields at nonnegative variance. The
three orders cover the most demanding data-vector integral in each
profile. The covariance has no separate shear, galaxy–shear, clustering
or cluster-pair multiplier.

The global covariance `accuracy_boost` stays at 1. Increasing it would also
change the survey mask cutoff, power interpolation and response step. The
non-Gaussian grid keeps its production spacing in log multipole and gains
or loses complete cells as the signal cutoff changes. The covariance
uses its own FFTLog grid and distance limits. The non-Limber correction
runs to multipole 149 without the likelihood's early exits.

The CAMB request uses the larger of the input `kmax` and the product of
`kmax_boltzmann` and the data-vector table boost. At Midpoint this gives
`max(30, 25 × 2) = 50`. Each run checks the transfer range, sampling,
lensing scale, neutrino content and nonlinear prescription read back from
CAMB. The effective range is applied once.

The joint cluster suite is a real-space calculation. The cluster interface
does not expose covariance SVD bindings; the Fourier profile scan requires
those bindings and stops before matrix construction. The optical component
tests still exercise Fourier projection through the galaxy–shear adapter.

### How much does the halo quadrature matter?

The three profiles in Table 1 all use 96 halo nodes. Agreement between
them alone tells us little about the error from integrating over halo
mass. Two more calculations repeat Postprocessing with only
`integration_accuracy_halo` changed.

**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

This control refines the radial projections for SSC and cNG, the halo
mass integrals and the tree-level angular integral together. Gaussian
Limber integration stays at 512 nodes per panel. The observed angular
bins keep their 96-node rule. CAMB, the non-Limber grid and all survey
inputs stay fixed. The Gaussian matrices must agree entry by entry.

Read the 96-to-256 change for the effect of refining the production halo
rule, and the 128-to-256 change for whether further refinement still moves
the forecast. The 96-to-128 comparison helps identify nonmonotonic
changes. The test reports all three differences without choosing a level.

### Check the covariance before solving

The total is the sum of the Gaussian term (G), super-sample covariance
(SSC) and connected non-Gaussian term (cNG). G describes fluctuations from
pairwise field correlations and noise. SSC accounts for fluctuations of the
background density over the footprint. cNG accounts for correlations of
four fields that cannot be reduced to products of pairs.

The real-space matrix has 2,812 entries in the native `ss`, `gs`, `gg`,
`cg`, `N`, `cc`, `cs` order. Twelve of them are counts, inserted after
`cg`; the other 2,800 are two-point entries in 20 angular bins. The
[6×2pt+N mask](../../data/des_cluster_y6_6x2ptN.mask) retains 1,429
entries, including all 12 counts. The last angular bin of each of the
48 localized cluster-lensing profiles vanishes by construction. The
test checks that the mask excludes these structural null rows, verifies
the native row and bin identities, and maps the retained indices into
the 2,764 defined rows before solving.

Each component must be finite and symmetric. Their sum must reproduce the
total. The total on the defined rows and the submatrix retained after
scale cuts must admit a Cholesky factorization after scaling to unit
diagonal. A negative mode in
cNG alone can be physical. A nonpositive mode in the total stops the test.
No mode is clipped and no diagonal term is added to make the solve succeed.

### Read the FoM comparison

For the retained covariance $`C`$, the fixed derivative matrix $`J`$ and
the Gaussian prior precision $`P`$, the calculation solves $`CX=J`$ and
forms

$$
F = J^\mathsf{T} X + P, \qquad
\mathrm{FoM}(a,b) = \frac{1}{\sqrt{\det[(F^{-1})_{a,b}]}} .
$$

The two-parameter submatrix is taken **after** marginalizing over the other
parameters. Inverting only the two target rows and columns would hold the
other parameters fixed. The calculation reports the dark-energy pair
$`(w_0,w_a)`$ and the amplitude–matter pair $`(10^9 A_s,\Omega_m)`$ with
dark energy free and fixed. For the fixed ΛCDM case, remove the two
dark-energy rows and columns from $`F`$ before solving for parameter errors.

For each pair of profiles A and B the signed percentage change is
$`100(\mathrm{FoM}_B/\mathrm{FoM}_A-1)`$. A positive change means a
smaller forecast ellipse with B. The same area can describe very
different ellipse shapes. The JSON record also gives each marginalized
error and the two variance ratios along the principal directions of
change. A ratio of one means unchanged variance in that direction.

### Would the same data pass a goodness-of-fit check?

The run draws 10,000 Gaussian residuals from the retained Postprocessing
covariance with seed 137. Each profile scores exactly the same residuals.
For a residual $`r`$ and candidate covariance $`C`$, the statistic is

```math
\chi^2 = r^{\mathsf T} C^{-1} r .
```

The cosmology is known and held fixed. No parameter was fitted to the
residuals, so the reference chi-square distribution has 1,429 degrees of
freedom. The probability to exceed (PTE) is the fraction of that reference
distribution above the observed statistic. Under the generating covariance
the PTE is uniform. A covariance that understates scatter tends to give
larger chi-square values and smaller PTEs.

The report counts how often the PTE falls below 0.05 or 0.01 and how
often the same observation changes sides between two profiles. These
fractions describe the mocks. They do not determine whether the code passes.

To look for cancellation, replace just G, SSC or cNG in Postprocessing by
the corresponding term from MCMC or Midpoint. For each halo refinement,
replace SSC and cNG separately. The Gaussian term is already identical.
Each comparison reuses the saved arrays, derivatives and noise. If a
mixed total is indefinite, the record explains why that diagnostic is
unavailable. All five computed totals must still pass the matrix checks.

## Which errors can the component tests catch? <a name="checks"></a>

**Table 3.** The smaller cases make it possible to check a physical
identity, change a single option or compute an independent answer.

| If the result looks wrong | What the test compares | Test file |
| --- | --- | --- |
| Changing a Gaussian setting shifts the halo terms | Separate Limber and halo refinements, including low multipoles and thread agreement | [Shared radial rules](test_gaussian_limber.py) |
| A factor of two or a noise term appears twice | Gaussian field pairings, shape noise, integer multipole weights and white-noise limits | [Primitives](test_covariance_primitives.py) |
| A broad angular bin changes at high multipoles | Full-sky bin averages against polynomial identities and an independent antiderivative | [Projection operators](test_covariance_operators.py) |
| Changing the mask changes the noise unexpectedly | Full-sky and circular footprints, pair area and mask resolution | [Mask](test_covariance_mask.py) |
| The lowest multipoles disagree | FFTLog transforms against analytic integrals, then all-pairs non-Limber spectra against direct spherical-Bessel sums | [FFTLog](test_covariance_fftlog.py), [non-Limber](test_covariance_nonlimber.py) |
| Switching the alignment model changes an unrelated term | The TATT limit at zero tidal torquing, B-mode signs, and invariance of SSC and cNG under Gaussian-only changes | [Intrinsic alignment](test_covariance_ia.py) |
| A low-mass cutoff moves the prediction | Independently summed halo integrals and the low-mass extrapolation of the mass-weighted bias integral against a deeper finite integral | [Halo model](test_covariance_halo.py), [Wynn extrapolation](test_wynn_cosmologies.py) |
| A connected term has the wrong sign or units | Perturbative diagrams, exchanges of the two pairs and high-precision angular integrals | [Perturbation theory](test_covariance_perturbation.py) |
| Off-diagonal correlations disappear | Footprint harmonics, background-density responses, mean subtraction and correlated redshift slices | [Super-sample covariance](test_covariance_ssc.py) |
| Moving between real and Fourier space changes the row order | Dense sums, band rebinning on both axes, packed input and scale cuts applied to the same rows of each component | [Survey assembly](test_covariance_survey.py) |
| Repeating a call changes the answer | Ownership of input and returned arrays, nested interpolation nodes and results across thread counts | [Compiled wrappers](test_covariance_wrappers.py) |
| A command-line setting seems to be ignored | Explicit YAML overrides, independent grid controls, rejection of unsupported inputs and production versus notebook calculations | [Command line](test_command_line.py), [notebook tools](test_notebook_tools.py) |
| An apparently stable FoM hides a bad calculation | Permuted labels, wrong totals, indefinite covariances, incorrect marginalization and a change visible only after joint refinement | [FoM checks](test_fom_accuracy.py) |

The production and notebook comparison uses a small subset of observables.
Several kernel tests use artificial two-bin surveys defined in
[survey_inputs.py](survey_inputs.py) and [halo_inputs.py](halo_inputs.py).
Those calculations isolate individual terms. Tables 1 and 2 use the full joint
survey and its likelihood mask.

## Cluster-specific checks <a name="covariance_checks"></a>

**Table 4.** The cluster components and joint assembly have separate checks.

| Check | Purpose |
| --- | --- |
| Joint native layout | Match the likelihood's seven block starts and sizes, retain all 12 counts, exclude 48 Y null rows and map 1,429 selected entries into the defined covariance. |
| Joint Gaussian and halo rules | Refine the Gaussian radial rule independently of the halo rule and check unchanged cluster counts and field geometry on a small joint forecast. |
| Count shell volumes | Compare mean counts and count SSC with closed polynomial integrals. |
| Counts–two-point SSC | Check the cancellation of radial distance factors and shared-mode positivity. |
| Units and transforms | Change the length unit and transform the two-point observable while preserving the covariance. |
| Count component boundaries | Check odd array lengths, bitwise 1/2/4/8-thread repeatability, owned outputs and rejected invalid inputs. |
| Cluster one-halo projection | Verify that the own-halo profile contributes only to cluster lensing, without an extra halo bias. |
| Cluster biased-power projection | Compare all cluster–galaxy and cluster–cluster pairs with closed radial integrals. |
| Cluster spectrum contraction | Compare supplied tables with independent NumPy sums, including odd node and pair counts. |
| Cluster spectrum units | Change length units while preserving all angular spectra. |
| Cluster spectrum threading | Check bitwise repeatability at one, two, four and eight threads. |
| Cluster spectrum boundaries | Check owned outputs and rejection of malformed shapes, domains and richness indices. |
| Selected mass moments | Compare one-, two- and three-profile integrals with closed polynomials and independent NumPy sums. |
| Selection probabilities | Check that membership occurs once per shared halo and that a partition of categories recovers the unselected integral. |
| Mass-moment units and threading | Check distinct length dimensions, signed profiles, odd/even grids, bitwise 1/2/4/8-thread results, ownership and input guards, and Fortran-ordered, sliced and read-only notebook inputs. |
| Non-SSC count–matter terms | Compare closed radial integrals and exact Poisson-count expectations, including the two-halo factor of two and cancellation of survey volume. |
| Cluster-lensing localization | Check exact angular polynomials, every joint cross block, known last-bin null modes and bitwise 1/2/4/8-thread propagation. |
| Physical halo samples | Compare the covariance mass samples with scalar halo readers and the fixed-amplitude Tinker formula, including both HMF modes and the redshift-fit boundary; check the selected-profile response by perturbing one shell's halo abundance. |
| Joint survey preparation | Check the DES count insertion, richness ordering, absolute versus normalized windows and every field spectrum across memory-block boundaries. |
| Joint forecast | Check all six two-point families and counts, identical notebook and CLI results, one/eight-thread repeatability, Y propagation, defined null modes, positivity, saved model limits (non-Limber with RSD by default), and the rejection of intrinsic-alignment Gaussian requests and of RSD without non-Limber spectra. |
| Non-Limber cluster spectra | Compare the FFTLog correction of a cluster auto spectrum, with and without RSD, with direct spherical-Bessel sums; require the galaxy and source rows to equal the galaxy forecast's correction; check that the Gaussian model changes G only (SSC, cNG and the counts unchanged) and that the total stays positive definite. |

The joint grid and mask checks are in
[test_joint_profiles.py](test_joint_profiles.py) and
[test_fom_mask.py](test_fom_mask.py). The optical component checks in Table 3
use the DES compiled interface and a two-bin test survey; they do not
replace the joint tests.
Use the [covariance notebook](../../EXAMPLE_EVALUATE_COVARIANCE.ipynb)
for full matrices and numerical refinement. Subset positivity alone does
not establish full-matrix positivity or parameter-error convergence.

## What each test file checks <a name="test_files"></a>

`test_counts.py` checks the supplied-abundance component. It does not
validate a cluster mass–richness relation or generate the complete
cluster $`6\times2\mathrm{pt}+N`$ covariance.
`test_spectra_cluster.py` checks the all-pairs Limber projection and
selected mass integrals with explicit profiles and weights. Its finite
input tables do not certify a full cluster covariance or its survey accuracy.
`test_counts.py` checks the non-SSC count–matter cross block;
it does not cover discrete cluster partners or a full joint generator.
`test_transform_cluster.py` checks the propagation of the mean model's
angular localization through a supplied covariance. It retains the known
zero final angular bin and does not replace the physical scale selection.
`test_halo_samples_cluster.py` checks covariance-owned sampling of the
initialized halo and richness model. It shares the physical halo readers
with production and therefore tests sampling and normalization, rather
than independently calibrating those fits.
`test_survey_cluster.py` checks the shared cluster preparation helpers with
analytic catalog inputs and independent NumPy projection. The smaller
layout check verifies that excluding a measured galaxy–shear row does not
change the internal field identities.
`test_joint_forecast.py` assembles all joint blocks with five angular bins
and small integration grids. It checks the stated biased-tracer/SSC-count
approximation, not the omitted discrete-halo terms or DES accuracy.

The [data-vector tests](../data_vector/README.md) check likelihood signals
and stored reference values separately. No stored covariance or reference
value is replaced by this test.

`test_footprint_inputs.py` checks three optional footprint inputs: the
angular power spectrum of the survey mask (`mask_cl`), the measured
fraction of galaxy pairs the footprint keeps in each angular bin
(`mask_pair_correlation`), and the survey area of the cluster counts as a
function of redshift (`cluster_area_table`). The full sky gives an
analytic check of the pair-area normalization, and two antipodal caps
give a footprint in two pieces with the same area as one cap.

Small physical forecasts then compare count means, Poisson noise, SSC
(super-sample covariance) blocks, the notebook and production bindings,
and the saved input settings. The count-two-point SSC assumes that the
counts and the two-point statistics share the long-mode variance of the
two-point footprint. That is a valid covariance only when the counts'
own variance is at least as large (the Cauchy-Schwarz bound), so a case
that violates it must fail. These tests check the implementation, not
survey convergence or the accuracy of the assumed cross-window model.

## Reading a run and resuming it <a name="records"></a>

The runner prints the folder under `projects/des_cluster/chains/covariance_tests/`.
It keeps the current calculation separate from the covariance installed in
the likelihood.

| Record inside the run | What to look for |
| --- | --- |
| `summary.txt` | Project and core commits, status and elapsed seconds of each step. Status 0 means success. |
| `logs/<step>.log` | Complete output, including the failing test and assertion. |
| `plan.json` | The derivative setting, input hashes and resolved grids for all five matrices. |
| `derivatives/inputs.json` | The parameter center, native controls, retained rows and derivative archive digest. |
| `matrices/` | G, SSC, cNG, total, coordinates and controls for each trial. |
| `convergence.tsv` and `convergence.md` | FoMs, mean chi-square, PTE fractions and separate setup and construction times. |
| `convergence.json` | Signed shifts and variance ratios for six pairs, paired noise tests and ten component replacements. |

Use the printed run folder in place of `RUN_FOLDER`. A completed derivative
step is reused after verifying the input hashes, including the dataset and
mask. A changed plan requires a fresh run. The runner checks the contents
of each saved matrix before reusing it.

```bash
source projects/des_cluster/tests/covariance/run_end_to_end.sh --resume RUN_FOLDER
```

## Appendix · Running on a cluster <a name="cluster"></a>

The [UofA example](run_uofa.sbatch) uses one node for at most five hours in
the `high_priority` partition. Ten MPI ranks each use nine threads for
derivatives, five ranks per socket. A second preflight checks the matrix
layout of one rank per socket with 45 threads each. Rank 0 builds
`halo_256`. Rank 1 builds `halo_128`, Postprocessing, Midpoint and MCMC.
Submit the job in two steps, starting with the quick checks of
[Running the tests](#running). They need the covariance build and
compute no covariance, so a long job never stops on a mistake that
they catch.

**Step :one:**: Start a short interactive job on a compute node. Use the
partition and account lines of the [UofA example](run_uofa.sbatch).

```bash
salloc --nodes=1 --ntasks=1 --cpus-per-task=4 --time=00:30:00
```

**Step :two:**: In that job, from the activated `Cocoa/` directory, run
the quick checks and submit. `&&` submits the job only when every check
passes.

```bash
source projects/des_cluster/tests/covariance/check_end_to_end.sh &&
sbatch projects/des_cluster/tests/covariance/run_uofa.sbatch
```
