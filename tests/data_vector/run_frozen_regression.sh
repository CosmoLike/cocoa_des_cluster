#!/bin/bash
# ------------------------------------------------------------------------------
# run_frozen_regression.sh: the frozen-regression and likelihood checks
# of the des_cluster end-to-end test run. It asks whether the data
# vectors still match the frozen snapshot, runs the FAST-PT sweeps and
# draws their figure, and draws the photo-z figures. It reads the
# working copies, so in a full run it comes after the numerical accuracy
# part has written its selections. Its stage:
#   3  fiducial checks: pytest, FAST-PT, photo-z
#
# Sourced by run_end_to_end.sh, which first sets up everything the steps
# need: the options, the run folder, the working copies and the helpers
# (run_step, begin_stage, ...). Its header explains the options and the
# words step, stage, setup step and test, progress.txt and run folder.
# ------------------------------------------------------------------------------
# This file holds only the steps of one part; run_end_to_end.sh sets
# RUN_DIR before it sources this part.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

if begin_stage 3 "fiducial checks"; then
  STEP_THREADS="${THREADS:?}"
  # The bank-support checks below validate the current likelihood priors.
  # Build a private pair of banks before pytest starts on multiple ranks.
  run_step native_point_banks 1 \
    "${TESTS_DIR:?}/fisher_reference/prepare_native_integration_points.py" \
    --output "${RUN_DIR:?}/prepare_native_integration_points/native_focused_25.npz" \
    || { error "STEP FAILED: native_point_banks"; return 1; }

  # -k FILTER: pytest keeps only the checks whose names match none of
  # these words: the long accuracy, N-models and E5 checks, and the
  # FAST-PT sweep, which the two steps below run
  FILTER="not TestNativeIntegrationAccuracy"
  FILTER="${FILTER:?} and not TestFocusedNativeAccuracy"
  FILTER="${FILTER:?} and not TestCfastptVsFastptSweep"
  FILTER="${FILTER:?} and not nmodels"
  FILTER="${FILTER:?} and not e5"
  # The pytest options of this part. tests/data_vector/conftest.py
  # defines --mpi-classes and --mpi-fastpt; shared_test_units/harness.py
  # of cosmolike_core defines --install-records and --high.
  #   - --mpi-classes: each MPI rank runs only its share of the selected
  #     checks; checks that share one setup go to the same rank. Rank 0
  #     prints the share of each rank ("Fiducial tests per rank: [...]").
  #   - -o addopts=: replace the addopts line of tests/pytest.ini
  #     (-v -s -p no:cacheprovider) by nothing, so only the options
  #     written here apply. For each passing check, pytest prints:
  #     without it -> the check's name, its report and PASSED (-v -s)
  #     with it    -> one dot (-q)
  #   - --install-records: the checks that save their printed values
  #     (non-Limber stencil noise, FAST-PT sweeps) write the published
  #     copy; in a run, that is the run's copy of tests/. For the record
  #     of the FAST-PT sweeps:
  #     with it    -> RUN/tests/data_vector/figures/fastpt_grid_comparison.json
  #     without it -> RUN/test_records/fastpt_grid_comparison.json
  #     plot_fastpt (below) reads the first one.
  run_step fiducial_pytest "${RANKS:?}" -m pytest \
    --mpi-classes \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}" -k "${FILTER:?}" --install-records \
    || warning "TEST FAILED: fiducial_pytest"

  # A new run copies tests/data_vector/figures/ into RUN_FIGURES_DIR, so
  # it holds the published FAST-PT record and figure. Before the first
  # sweep both are removed, so the two sweeps below write a new record
  # and plot_fastpt draws it; rm -f gives no error when a file is missing.
  if ! step_done fastpt_default && ! step_done fastpt_high; then
    rm -f "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.json" \
      "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.png" \
      || { error "REMOVE copied FAST-PT record"; return 1; }
  fi
  # Both sweeps write their part of fastpt_grid_comparison.json, and
  # plot_fastpt (below) draws fastpt_grid_comparison.png from it. When a
  # sweep runs again on resume, the figure must be drawn again too: the
  # line "plot_fastpt 0" makes run_step run plot_fastpt again.
  #
  # ! inverts a status. { A || B; } joins two tests into one command
  # (the ; before } is required), so && applies to the whole group; bash
  # would read A && B || C as (A && B) || C. The test is true when
  # plot_fastpt finished and at least one sweep did not. With the last
  # line of each step in progress.txt:
  #   plot_fastpt 1, fastpt_default 1, fastpt_high 0 -> "plot_fastpt 0"
  #   plot_fastpt 1, fastpt_default 1, fastpt_high 1 -> nothing appended
  #   no line for plot_fastpt                        -> nothing appended
  if step_done plot_fastpt &&
     { ! step_done fastpt_default || ! step_done fastpt_high; }; then
    echo "plot_fastpt 0" >> "${PROGRESS:?}" \
      || { error "WRITE ${PROGRESS}"; return 1; }
  fi

  # --mpi-fastpt: the ranks split the FAST-PT probes and points among
  # them; rank 0 reports the sweep, writes its record and runs the
  # independent kernel comparison. Only one of --mpi-classes and
  # --mpi-fastpt may be given.
  run_step fastpt_default "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_fastpt.py" --install-records \
    || warning "TEST FAILED: fastpt_default"

  # --high=1: the FAST-PT comparison again at the HIGH_ACCURACY settings
  run_step fastpt_high "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_fastpt.py" --high=1 --install-records \
    || warning "TEST FAILED: fastpt_high"

  # the FAST-PT figure, drawn from the record once both sweeps passed
  if step_done fastpt_default && step_done fastpt_high; then
    run_step plot_fastpt 1 \
      "${CORE_DIR:?}/shared_test_units/plot_accuracy_and_points.py" \
      "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.json" \
      "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.png" \
      || warning "TEST FAILED: plot_fastpt"
  fi

  run_step photoz_figures 1 \
    "${DATA_VECTOR_DIR:?}/generate_photoz_convention_figure.py" \
    --output-dir "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: photoz_figures"
fi
unset -v FILTER
