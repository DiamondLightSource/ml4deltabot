#!/bin/bash
#SBATCH --job-name=deltabot
#SBATCH --partition=llnn
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e

# Parameters supplied via sbatch
SEGMENT=${SEGMENT:-"low high mimo positions noise moves sweep full_odd quiet_end quiet_start ref_high_end ref_high_mid ref_high_start ref_high_end ref_high_mid ref_high_start"}
HOLDOUT_SEGMENT=${HOLDOUT_SEGMENT-}  # test-only segments; HOLDOUT_SEGMENT="" to hold none out
MAX_WPS=${MAX_WPS:-75000}
MAX_VAL_WPS=${MAX_VAL_WPS:-$((MAX_WPS / 3))}  # validation is 20% of each recording vs 60% train, so a third of the train cap
MAX_TEST_WPS=${MAX_TEST_WPS:-$((MAX_WPS / 3))}  # test is 20% too
SEGMENT_WEIGHTS=${SEGMENT_WEIGHTS-"low=1 high=1 mimo=1 positions=1 noise=1 moves=1 sweep=1 full_odd=1"}  # SEGMENT=WEIGHT loss weights; SEGMENT_WEIGHTS="" for equal

# Date string used in model naming
DATE_STR=$(date +%Y%m%d)

# Hyperparameters used in filename
EPOCHS=${EPOCHS:-100}
BATCH_SIZE=${BATCH_SIZE:-512}
CONTROLLER_BATCH_SIZE=${CONTROLLER_BATCH_SIZE:-512}  # controller trains with smaller batches
CONTROLLER_EPOCHS=${CONTROLLER_EPOCHS:-${EPOCHS}}  # max controller epochs (early stopping may end sooner)
MEMORY_UNITS=${MEMORY_UNITS:-128}
LOOK_BACK=${LOOK_BACK:-200}
STRIDE=${STRIDE:-40}
VELOCITY_WEIGHT=${VELOCITY_WEIGHT:-0.5}  # loss weight vs position (= 1)
ACCEL_WEIGHT=${ACCEL_WEIGHT:-0.1}   # loss weight vs position (= 1)
JERK_WEIGHT=${JERK_WEIGHT:-0.001}
TEST_DURATION=${TEST_DURATION:-1}  # seconds of each trajectory in the final test (0 = full length)
ZOOM=${ZOOM-"300 750"}    # test windows START END for zoomed prediction plots; ZOOM="" to skip

FILENAME="global_${DATE_STR}_E${EPOCHS}_BS${BATCH_SIZE}_MU${MEMORY_UNITS}_LB${LOOK_BACK}_S${STRIDE}_${SLURM_JOB_ID:-local}"

RESULTS_DIR="/dls/science/users/twy76392/ML/DiamondML/ml4deltabot/ml4deltabot/results"
PLANT_MODEL=${PLANT_MODEL:-"${RESULTS_DIR}/${FILENAME}.keras"}

# Fixed scalers shared by every run (fitted and saved here if missing)
PLANT_SCALER=${PLANT_SCALER:-"${RESULTS_DIR}/global_plant.scaler.json"}
CONTROLLER_SCALER=${CONTROLLER_SCALER:-"${RESULTS_DIR}/global_controller.scaler.json"}

# controller.py --filename saves next to the plant as <name>.keras
CONTROLLER_FILENAME="${FILENAME}_controller"
CONTROLLER_MODEL=${CONTROLLER_MODEL:-"$(dirname "${PLANT_MODEL}")/${CONTROLLER_FILENAME}.keras"}
TEST_OUTPUT="$(dirname "${PLANT_MODEL}")/trajectory_runs/${FILENAME}"

echo "========================================"
echo "Job started on $(hostname)"
echo "Started      : $(date)"
echo "Partition    : ${SLURM_JOB_PARTITION}"
echo "Job ID       : ${SLURM_JOB_ID}"
echo "Job Name     : ${SLURM_JOB_NAME}"
echo "Node List    : ${SLURM_JOB_NODELIST}"
echo "GPUs         : ${SLURM_GPUS_ON_NODE}"
echo "CPUs/Task    : ${SLURM_CPUS_PER_TASK}"
echo "Memory       : ${SLURM_MEM_PER_NODE}"
echo
echo "Training Parameters"
echo "----------------------------------------"
echo "Segment      : ${SEGMENT}"
echo "Held out     : ${HOLDOUT_SEGMENT:-none}"
echo "Max train/seg: ${MAX_WPS}"
echo "Max val/seg  : ${MAX_VAL_WPS}"
echo "Max test/seg : ${MAX_TEST_WPS}"
echo "Epochs       : ${EPOCHS}"
echo "Batch Size   : ${BATCH_SIZE}"
echo "Ctrl batch   : ${CONTROLLER_BATCH_SIZE}"
echo "Ctrl epochs  : ${CONTROLLER_EPOCHS}"
echo "Memory Units : ${MEMORY_UNITS}"
echo "Look Back    : ${LOOK_BACK}"
echo "Stride       : ${STRIDE}"
echo "Zoom         : ${ZOOM:-off}"
echo "Vel. weight  : ${VELOCITY_WEIGHT}"
echo "Accel weight : ${ACCEL_WEIGHT}"
echo "Jerk weight  : ${JERK_WEIGHT}"
echo "Seg. weights : ${SEGMENT_WEIGHTS:-equal}"
echo "Date         : ${DATE_STR}"
echo "Filename     : ${FILENAME}"
echo "Plant Model  : ${PLANT_MODEL}"
echo "Controller   : ${CONTROLLER_MODEL}"
echo "Plant scaler : ${PLANT_SCALER}"
echo "Ctrl scaler  : ${CONTROLLER_SCALER}"
echo "Test length  : ${TEST_DURATION} s"
echo "========================================"

# Environment
module purge
module load python/3.10
module load cuda/12
conda activate /home/twy76392/miniforge3

echo "Python path: $(which python)"
echo "Conda env : $CONDA_DEFAULT_ENV"

# python ml4deltabot/lstm_plant.py \
#     --input-directory "/dls/science/users/twy76392/ML/latest" \
#     --dataset-segment "${SEGMENT}" \
#     --epochs "${EPOCHS}" \
#     --batchsize "${BATCH_SIZE}" \
#     --memoryunits "${MEMORY_UNITS}" \
#     --lookback "${LOOK_BACK}" \
#     --stride "${STRIDE}" \
#     ${ZOOM:+--zoom ${ZOOM}} \
#     --velocity-weight "${VELOCITY_WEIGHT}" \
#     --accel-weight "${ACCEL_WEIGHT}" \
#     --jerk-weight "${JERK_WEIGHT}" \
#     --filename "${FILENAME}"

# python ml4deltabot/controller.py \
#     --input-directory "/dls/science/users/twy76392/ML/campaign" \
#     --dataset-segment "${SEGMENT}" \
#     --plant-model "${PLANT_MODEL}" \
#     --stride "${STRIDE}" \
#     --epochs "${CONTROLLER_EPOCHS}" \
#     ${ZOOM:+--zoom ${ZOOM}} \
#     --velocity-weight "${VELOCITY_WEIGHT}" \
#     --accel-weight "${ACCEL_WEIGHT}" \
#     --jerk-weight "${JERK_WEIGHT}" \
#     --filename "${CONTROLLER_FILENAME}"

# if [ -f "${CONTROLLER_MODEL}" ]; then
#     echo "========================================"
#     echo "Final test started : $(date)"
#     python ml4deltabot/run_trajectories.py \
#         --controller "${CONTROLLER_MODEL}" \
#         --plant "${PLANT_MODEL}" \
#         --duration "${TEST_DURATION}" \
#         --output-directory "${TEST_OUTPUT}" \
#         --voltage-check \
#         || echo "Final test FAILED (see error above); trained models are kept."
#     echo "Final test results : ${TEST_OUTPUT}"
# else
#     echo "Final test skipped: no controller at ${CONTROLLER_MODEL}"
# fi

python ml4deltabot/lstm_global.py \
    --input-directory "/dls/science/users/twy76392/ML/latest" \
    --dataset-segments ${SEGMENT} \
    ${HOLDOUT_SEGMENT:+--holdout-segments ${HOLDOUT_SEGMENT}} \
    --max-train-windows-per-segment "${MAX_WPS}" \
    --max-validation-windows-per-segment "${MAX_VAL_WPS}" \
    --max-test-windows-per-segment "${MAX_TEST_WPS}" \
    ${SEGMENT_WEIGHTS:+--segment-weights ${SEGMENT_WEIGHTS}} \
    --epochs "${EPOCHS}" \
    --batchsize "${BATCH_SIZE}" \
    --memoryunits "${MEMORY_UNITS}" \
    --lookback "${LOOK_BACK}" \
    --stride "${STRIDE}" \
    ${ZOOM:+--zoom ${ZOOM}} \
    --velocity-weight "${VELOCITY_WEIGHT}" \
    --accel-weight "${ACCEL_WEIGHT}" \
    --jerk-weight "${JERK_WEIGHT}" \
    --scaler "${PLANT_SCALER}" \
    --filename "${FILENAME}"

python ml4deltabot/controller_global.py \
    --input-directory "/dls/science/users/twy76392/ML/campaign" \
    --dataset-segments ${SEGMENT} \
    ${HOLDOUT_SEGMENT:+--holdout-segments ${HOLDOUT_SEGMENT}} \
    --max-train-windows-per-segment "${MAX_WPS}" \
    --max-validation-windows-per-segment "${MAX_VAL_WPS}" \
    --max-test-windows-per-segment "${MAX_TEST_WPS}" \
    ${SEGMENT_WEIGHTS:+--segment-weights ${SEGMENT_WEIGHTS}} \
    --plant-model "${PLANT_MODEL}" \
    --scaler "${CONTROLLER_SCALER}" \
    --stride "${STRIDE}" \
    --batchsize "${CONTROLLER_BATCH_SIZE}" \
    --epochs "${CONTROLLER_EPOCHS}" \
    ${ZOOM:+--zoom ${ZOOM}} \
    --velocity-weight "${VELOCITY_WEIGHT}" \
    --accel-weight "${ACCEL_WEIGHT}" \
    --jerk-weight "${JERK_WEIGHT}" \
    --filename "${CONTROLLER_FILENAME}"

if [ -f "${CONTROLLER_MODEL}" ]; then
    echo "========================================"
    echo "Final test started : $(date)"
    python ml4deltabot/run_trajectories.py \
        --controller "${CONTROLLER_MODEL}" \
        --plant "${PLANT_MODEL}" \
        --duration "${TEST_DURATION}" \
        --output-directory "${TEST_OUTPUT}" \
        --voltage-check \
        || echo "Final test FAILED (see error above); trained models are kept."
    echo "Final test results : ${TEST_OUTPUT}"
else
    echo "Final test skipped: no controller at ${CONTROLLER_MODEL}"
fi
echo "Job finished at $(date)"
