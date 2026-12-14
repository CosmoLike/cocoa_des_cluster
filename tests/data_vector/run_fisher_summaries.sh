#!/bin/bash
# Run-local LCDM Fisher references for optical and cluster vectors.

if [ "${WITH_FISHER:?}" = 1 ]; then
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for LABEL in shear shear_tatt 3x2pt 3x2pt_tatt 4x2pt_N 6x2pt_N; do
    CONFIG="${RUN_ABS:?}/survey_fisher/${LABEL}_benchmark.yaml"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}"
    run_step "fisher_prepare_${LABEL}" 1 \
      "${CORE_DIR:?}/shared_test_units/survey_fisher.py" \
      --project "${PROJECT_DIR:?}" \
      --case "${LABEL}" \
      --output "${CONFIG}" \
      || { error "STEP FAILED: fisher_prepare_${LABEL}"; return 1; }
    if [ "${LABEL%%_*}" = shear ] || [ "${LABEL%%_*}" = 3x2pt ]; then
      DRIVER="${DATA_VECTOR_DIR:?}/survey_fisher_optical.py"
    else
      DRIVER="${TESTS_DIR:?}/check_fom_convergence.py"
    fi
    run_step "fisher_summary_lcdm_${LABEL}" "${RANKS:?}" \
      "${DRIVER}" --mpi --configuration "${CONFIG}" \
      --output "${OUTPUT}" \
      --save-fisher-contours \
      || { error "STEP FAILED: fisher_summary_lcdm_${LABEL}"; return 1; }
  done
fi
unset -v LABEL CONFIG OUTPUT DRIVER
unset -v RUN_ABS
