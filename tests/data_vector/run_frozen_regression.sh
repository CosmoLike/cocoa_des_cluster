#!/bin/bash
# Frozen fiducial checks; sourced after run_end_to_end.sh prepares the run.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

if begin_stage 3 "fiducial checks"; then
  STEP_THREADS="${THREADS:?}"
  FILTER="not TestNativeIntegrationAccuracy"
  FILTER="${FILTER:?} and not TestFocusedNativeAccuracy"
  FILTER="${FILTER:?} and not TestCfastptVsFastptSweep"
  FILTER="${FILTER:?} and not nmodels"
  FILTER="${FILTER:?} and not e5"
  run_step fiducial_pytest "${RANKS:?}" -m pytest \
    --mpi-classes \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}" -k "${FILTER:?}" --install-records \
    || warning "TEST FAILED: fiducial_pytest"

  # A fresh run copies published figures; start its paired sweep record empty.
  # If either sweep is repeated, its figure must be redrawn on resume.
  if ! step_done fastpt_default && ! step_done fastpt_high; then
    rm -f "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.json" \
      "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.png" \
      || { error "REMOVE copied FAST-PT record"; return 1; }
  fi
  if step_done plot_fastpt &&
     { ! step_done fastpt_default || ! step_done fastpt_high; }; then
    echo "plot_fastpt 0" >> "${PROGRESS:?}" \
      || { error "WRITE ${PROGRESS}"; return 1; }
  fi

  run_step fastpt_default "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_fastpt.py" --install-records \
    || warning "TEST FAILED: fastpt_default"

  run_step fastpt_high "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_fastpt.py" --high=1 --install-records \
    || warning "TEST FAILED: fastpt_high"

  if step_done fastpt_default && step_done fastpt_high; then
    run_step plot_fastpt 1 \
      "${CORE_DIR:?}/shared_test_units/plot_fastpt_sweep.py" \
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
