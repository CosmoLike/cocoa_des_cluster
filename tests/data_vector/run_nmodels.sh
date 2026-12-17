#!/bin/bash
# Both live cluster combinations: 25 Fisher-region and 50 broad joint rows each.
# Sourced inside stage 4 after the survey points and working YAMLs exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

for PROBE in 6x2pt_N 4x2pt_N; do
  if [ "${PROBE}" = 6x2pt_N ]; then
    PREPARE_STEP=nmodels_prepare
    MEASURE_STEP=nmodels
  else
    PREPARE_STEP=nmodels_prepare_4x2pt_N
    MEASURE_STEP=nmodels_4x2pt_N
  fi

  run_step "${PREPARE_STEP:?}" 1 \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" nmodels \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --label "${PROBE:?}" \
    --run "${RUN_DIR:?}" \
    || { error "STEP FAILED: ${PREPARE_STEP}"; return 1; }

  run_step "${MEASURE_STEP:?}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" nmodels \
    measure \
    --project "${PROJECT_DIR:?}" \
    --label "${PROBE:?}" \
    --run "${RUN_DIR:?}" \
    --mpi || warning "TEST FAILED: ${MEASURE_STEP}"
done

unset -v PROBE PREPARE_STEP MEASURE_STEP
