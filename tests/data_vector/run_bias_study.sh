#!/bin/bash
# Sourced in stage 2 after survey_draws. Joint cluster cases retain the
# cluster blocks and their cross-covariance while only gg changes engine.

if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

for LABEL in 2x2pt 3x2pt 2x2pt_tatt 3x2pt_tatt \
    4x2pt_N 6x2pt_N w0wa_6x2pt_N; do
  run_step "bias_check_${LABEL}" 1 \
    "${CORE_DIR:?}/shared_test_units/survey_bias.py" \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --check \
    || { error "STEP FAILED: bias_check_${LABEL}"; return 1; }
  run_step "bias_compare_${LABEL}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_bias.py" \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --mpi \
    || warning "TEST FAILED: bias_compare_${LABEL}"
done
unset -v LABEL
