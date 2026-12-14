#!/bin/bash
# Sourced by run_end_to_end.sh after the run folder and helpers exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi
if begin_stage 8 "FoM convergence"; then
  STEP_THREADS="${THREADS:?}"
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_benchmarks.py" \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  run_step fom_6x2pt_N "${RANKS:?}" "${TESTS_DIR:?}/check_fom_convergence.py" \
    --configuration "${RUN_ABS:?}/yamls/EXAMPLE_EVALUATE5.yaml" \
    --mpi \
    --output "${RUN_ABS:?}/fom_6x2pt_N" \
    || warning "TEST FAILED: fom_6x2pt_N"
fi
unset -v RUN_ABS
