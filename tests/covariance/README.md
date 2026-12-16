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

**Start with the full survey result.** Look at the largest fractional change
in the figure of merit (FoM) in [the convergence table](#convergence).
Then use the [component tests](#checks) to locate a discrepancy. A comparison
of two interfaces can catch an array transposition even when both interfaces
call the same kernel. An independent sum or a known integral can also catch
an error inside that kernel.

## Running the tests <a name="running"></a>

From the activated `Cocoa/` directory, first follow the
[build instructions](../../README.md#computing_covariances). The explicit runner
requires covariance support. Standalone pytest skips the optional sector
when the project was compiled without it.

**Check the installation and inputs without computing a full covariance.**

```bash
source projects/des_cluster/tests/covariance/check_end_to_end.sh
```

**Budget for the full run.** The [production timings](https://github.com/SBU-COSMOLIKE/cocoa-cosmolike-core/blob/lowrank_fftlog/.claude/skills/cosmolike-dev/references/covariance_cli_timing.md)
put a default covariance on the scale of minutes. The refined matrices can
take substantially longer. Allow time for the full Highest derivative
calculation and four matrices. On four or more ranks the matrices can run
concurrently. The input check above skips both expensive steps.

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

The derivative calculation uses a neutrino mass of 0.06 eV. The columns use the [data-vector Fisher ladder](../check_fom_convergence.py)
at **Highest**. CosmoLike uses `accuracyboost=3`, `integration_accuracy=2`
and `nonlimber_accuracyboost=32`. Both non-Limber early exits are off.
CAMB uses `AccuracyBoost=3` and `k_per_logint=75`. The run computes the
full five-point derivative matrix, including the sampled nuisance
coordinates. The fixed fiducial and parameter list are recorded for the run.

The derivative and covariance calculations keep their respective fiducials fixed. The derivatives measure the
response of the survey observables at the data-vector benchmark. The
[production covariance](../../covariance/README.md) uses its own fiducial,
massless neutrinos and zero intrinsic alignment. The same derivative matrix
and the same covariance physics enter each row. Use the **relative FoM
changes** to judge numerical accuracy. The absolute FoMs combine two
fiducials and should not be quoted as a survey forecast.

### Vary two independent numerical controls

`accuracy_boost` refines interpolation tables, radial sampling and multipole
limits together. `integration_accuracy` changes the number of quadrature
nodes within the integration panels. The common settings come from
[default.yaml](../../covariance/default.yaml). CAMB, the binning, the scale
cuts and the physical model stay fixed across the four calculations.

**Table 1.** The two separate refinements show which control matters.
The combined refinement catches changes that appear only when both controls
increase. The same four matrices serve all FoM targets.

| Trial | `accuracy_boost` | `integration_accuracy` | Comparisons made from this row |
| --- | ---: | ---: | --- |
| Default | 1 | 0 | Quadrature, tables and both |
| Quadrature | 1 | 1 | Both |
| Tables | 2 | 0 | Both |
| Both | 2 | 1 | No stricter row is available |

### Check the covariance before solving

The total is the sum of the Gaussian term (G), super-sample covariance
(SSC) and connected non-Gaussian term (cNG). G describes fluctuations from
pairwise field correlations and noise. SSC accounts for fluctuations of the
background density over the footprint. cNG accounts for correlations of
four fields that cannot be reduced to products of pairs.

The 6×2pt+N survey has 2,812 entries including 12 counts. The last angular bin of each localized cluster-lensing profile vanishes by construction. The test verifies these 48 null rows, checks the other 2,764 rows for positivity and uses the 1,429 retained entries for inference.

Each component must be finite and symmetric. Their sum must reproduce the
total. The total on the defined rows and the submatrix retained after scale cuts must admit
a Cholesky factorization after scaling to unit diagonal. A negative mode in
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

For each candidate, divide the FoM of each stricter row in Table 1 by the
candidate's FoM and subtract one. The largest absolute change must be
**strictly below 1%** across the targets and comparisons. Only Default has a stricter
trial in both controls. If Default misses the threshold the run reports
failure. The two single-control rows help identify the source. For example,
agreement between Quadrature and Both tests the table density at level 1.
It cannot establish whether increasing the integration level again would
matter. The tests never change the production defaults.

The same FoM can describe a long narrow ellipse and a rounder one.
`convergence.json` also gives the marginalized standard deviations and
variance ratios along the principal directions of change for each pair.
A ratio of one means unchanged variance in that direction. These diagnostics
help explain the FoM result without additional covariance calculations.

## Which errors can the component tests catch? <a name="checks"></a>

**Table 2.** The tests below separate implementation mistakes from changes
in the numerical resolution of a full survey forecast.

| Possible failure | Check |
| --- | --- |
| A reordered measurement, inconsistent component sum or indefinite total gives a plausible FoM | [Small numerical examples](test_fom_accuracy.py) deliberately corrupt those inputs and require rejection. |
| Conditioning on masked rows or fixing a nuisance parameter gives constraints that are too tight | [The masked solve](test_fom_accuracy.py) has an analytic answer with correlated rows and a nuisance prior. |
| A single refinement hides a combined change | [The convergence test](test_fom_accuracy.py) compares both individual changes and the joint change against the same baseline. |
| A wrapper transposes its input, changes a band or returns different results across threads | [The survey test](test_forecast.py) checks both full layouts, then compares production and notebook matrices on a small subset at one and eight threads. |

## What the checks cover <a name="covariance_checks"></a>

| Check | Purpose |
| --- | --- |
| Project layout | Verify the full angular and Fourier vector lengths from the measured row map. |
| Accuracy refinement | At accuracy boost 2, keep the measurement bins, mass panels and 96-node quadrature fixed while the power refinement goes from 8 to 16 and the non-Gaussian multipole grid grows; integration level 1 alone selects 128 nodes. |
| Real-space components | Check finite, symmetric G, SSC, cNG and total matrices, with total = G + SSC + cNG, for a measured subset. |
| Fourier components | Check the same properties for bandpowers. |
| Notebook and CLI bindings | Require identical G, SSC, cNG, total and signal from the notebook bindings and the production bindings. |
| Thread repeatability | Compare every component bitwise with one and eight OpenMP threads. |
| Positive total | Check variance positivity for every direction of the tested subset. |
| Output archive | Read arrays and resolved survey metadata without pickle. |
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

The [shared component tests](https://github.com/CosmoLike/cocoa_lsst_y1/blob/main/tests/covariance/README.md)
contain independent algebra and projection references. This project check
covers its binding and inputs; it does not duplicate those references.
Use the [covariance notebook](../../EXAMPLE_EVALUATE_COVARIANCE.ipynb)
for full matrices and numerical refinement. Subset positivity alone does
not establish full-matrix positivity or parameter-error convergence.

## What each test file checks <a name="test_files"></a>

`test_counts.py` checks the supplied-abundance component. It does not
validate a cluster mass–richness relation or generate the complete
cluster $`6\times2\mathrm{pt}+N`$ covariance.
`test_spectra_cluster.py` checks the all-pairs Limber projection. Its
mean-spectrum model and finite input tables do not certify a full
cluster covariance or its survey accuracy.
`test_spectra_cluster.py` checks selected mass integrals with explicit
input profiles and weights. It does not choose the mass function,
selection response or angular normalization of a full cluster forecast.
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
| `plan.json` | The derivative setting and the effective grids of the four covariance trials. |
| `derivatives/inputs.json` | The parameter center, native controls, retained rows and derivative archive digest. |
| `matrices/` | G, SSC, cNG, total, coordinates and controls for each trial. |
| `convergence.tsv` and `convergence.md` | FoMs, largest relative change in percent and time in seconds. |
| `convergence.json` | All pairwise comparisons, uncertainty diagnostics and the selected setting. |

Use the printed run folder in place of `RUN_FOLDER`. A completed derivative
step is reused when the covariance calculation resumes.

```bash
source projects/des_cluster/tests/covariance/run_end_to_end.sh --resume RUN_FOLDER
```

## Appendix · Running on a cluster <a name="cluster"></a>

The [UofA example](run_uofa.sbatch) runs the same end-to-end script. Submit the job in
two steps, starting with the quick checks of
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
