#!/bin/bash
# ------------------------------------------------------------------------------
# run_hybrid_emulator.sh: the hybrid-emulator test of the des_cluster
# end-to-end test run. It compares the EMUL2 emulator against CAMB at the
# hybrid-emulator-test points of 4x2pt+N and 6x2pt+N, and writes the
# records of each comparison into the run folder, RUN/e5_<probe>/. It
# copies nothing into tests/: publish_run.sh does that after the run.
# Its stage:
#   7  hybrid-emulator test: EMUL2 against CAMB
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
if begin_stage 7 "hybrid-emulator test: EMUL2 against CAMB"; then
  STEP_THREADS="${THREADS:?}"
  # the run folder as an absolute path, with symbolic links resolved
  # (pwd -P); $(...) runs the cd in a subshell, so this shell stays in
  # Cocoa/
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  # benchmark_prepare writes the settings this run selected into the
  # run's copy of the 4x2pt+N benchmark, RUN/tests/fisher_reference/
  # w0wa/benchmark.yaml, and into the working copy of the 6x2pt+N
  # example, RUN/yamls/EXAMPLE_EVALUATE5.yaml; points, masks, data and
  # prior cuts keep their bytes. The comparisons below read them.
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_reporting.py" benchmarks \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  # e5_joint_points: 6x2pt+N has no saved E5 points, so this step draws
  # 25 focused and 25 broad points of EXAMPLE_EVALUATE5 (a fixed seed)
  # that lie inside the EMUL2 training region and whose CAMB sigma_8 is
  # in (0.6, 1.0). It writes them to
  # RUN/tests/data_vector/e5_inputs/w0wa_6x2pt_N/focused.txt and broad.txt.
  run_step e5_joint_points "${RANKS:?}" "${CORE_DIR:?}/shared_test_units/survey_reporting.py" benchmarks \
    e5-points \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    --mpi \
    || { error "STEP FAILED: e5_joint_points"; return 1; }
  # EMUL2 against CAMB, one step per comparison.
  #
  # --benchmark-root DIR: the run's copy of tests/fisher_reference, which
  # benchmark_prepare wrote. The 4x2pt+N comparison reads
  # DIR/w0wa/benchmark.yaml and its saved points, prior_50.txt (50 broad
  # points) and focused_25.txt (25 focused points).
  # --configuration YAML --points TABLE: the 6x2pt+N comparisons read the
  # working copy of EXAMPLE_EVALUATE5 and one table of e5_joint_points.
  #
  # --output DIR: compare_emulator_camb.py writes its records into DIR
  # (summary.txt, status.txt, points.txt, distances.txt, and local/ and
  # fisher/ when they apply). DIR must be below the project's chains/
  # folder; here it is the run folder, for example
  #   projects/des_cluster/chains/data_vector_tests/<run>/e5_4x2pt_N/
  # No later step of the run reads these folders. publish_run.sh copies
  # them into tests/data_vector/figures/e5_<probe>/ when the user
  # publishes the run.
  #
  # --advisory: report the error of every point, but do not fail on it.
  # Without it, the script exits with status 1 when a point has
  # delta_chi2 >= --limit (1 by default). With it, the status is 1 only
  # when the calculation is incomplete, for example a setup error or a
  # point where CAMB gives no finite result. So the warning of a step
  # means "the test did not finish", not "the emulator is not accurate
  # enough"; the errors are in the step log and in RUN/e5_<probe>/:
  #   one point at delta_chi2 = 1.7, every point computed
  #     with --advisory -> status 0; without it -> status 1
  #   CAMB gives no finite result at one point
  #     with --advisory -> status 1 and "TEST FAILED: emulator_<probe>"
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
