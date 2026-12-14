#!/bin/bash
# Sourced by run_end_to_end.sh after the run folder and helpers exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi
if begin_stage 7 "hybrid-emulator test: EMUL2 against CAMB"; then
  STEP_THREADS="${THREADS:?}"
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_benchmarks.py" \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  run_step e5_joint_points "${RANKS:?}" "${CORE_DIR:?}/shared_test_units/survey_benchmarks.py" \
    e5-points \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    --mpi \
    || { error "STEP FAILED: e5_joint_points"; return 1; }
  run_step emulator_4x2pt_N "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_4x2pt_N" \
    || warning "TEST FAILED: emulator_4x2pt_N"
  run_step emulator_6x2pt_N "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --configuration "${RUN_ABS:?}/yamls/EXAMPLE_EVALUATE5.yaml" \
    --points "${RUN_ABS:?}/tests/data_vector/e5_inputs/w0wa_6x2pt_N/broad.txt" \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_6x2pt_N" \
    || warning "TEST FAILED: emulator_6x2pt_N"
  run_step emulator_6x2pt_N_focused "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --configuration "${RUN_ABS:?}/yamls/EXAMPLE_EVALUATE5.yaml" \
    --points "${RUN_ABS:?}/tests/data_vector/e5_inputs/w0wa_6x2pt_N/focused.txt" \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_6x2pt_N_focused" \
    || warning "TEST FAILED: emulator_6x2pt_N_focused"
fi
unset -v RUN_ABS
