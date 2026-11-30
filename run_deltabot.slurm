#!/bin/bash
#SBATCH --job-name=deltabot
#SBATCH --partition=cs05r
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e

# Parameters supplied via sbatch
SEGMENT=${SEGMENT:-mimo}

# Date string used in model naming
DATE_STR=$(date +%Y%m%d)

# Hyperparameters used in filename
EPOCHS=${EPOCHS:-55}
BATCH_SIZE=${BATCH_SIZE:-1024}
MEMORY_UNITS=${MEMORY_UNITS:-64}
LOOK_BACK=${LOOK_BACK:-50}
STRIDE=${STRIDE:-10}
ACCEL_WEIGHT=${ACCEL_WEIGHT:-0.25}   # loss weight vs position/velocity (= 1)
JERK_WEIGHT=${JERK_WEIGHT:-0.05}
TEST_DURATION=${TEST_DURATION:-1}  # seconds of each trajectory in the final test (0 = full length)
ZOOM=${ZOOM-"1 250"}    # test windows START END for zoomed prediction plots; ZOOM="" to skip

FILENAME="${SEGMENT}_${DATE_STR}_E${EPOCHS}_BS${BATCH_SIZE}_MU${MEMORY_UNITS}_LB${LOOK_BACK}_S${STRIDE}"

PLANT_MODEL=${PLANT_MODEL:-"/dls/science/users/twy76392/ML/DiamondML/ml4deltabot/ml4deltabot/results/${FILENAME}.keras"} 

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
echo "Epochs       : ${EPOCHS}"
echo "Batch Size   : ${BATCH_SIZE}"
echo "Memory Units : ${MEMORY_UNITS}"
echo "Look Back    : ${LOOK_BACK}"
echo "Stride       : ${STRIDE}"
echo "Zoom         : ${ZOOM:-off}"
echo "Accel weight : ${ACCEL_WEIGHT}"
echo "Jerk weight  : ${JERK_WEIGHT}"
echo "Date         : ${DATE_STR}"
echo "Filename     : ${FILENAME}"
echo "Plant Model  : ${PLANT_MODEL}"
echo "Controller   : ${CONTROLLER_MODEL}"
echo "Test length  : ${TEST_DURATION} s"
echo "========================================"

# Environment
module purge
module load python/3.10
module load cuda/12
conda activate /home/twy76392/miniforge3

echo "Python path: $(which python)"
echo "Conda env : $CONDA_DEFAULT_ENV"

python ml4deltabot/lstm_plant.py \
    --input-directory "/dls/science/users/twy76392/ML/latest" \
    --dataset-segment "${SEGMENT}" \
    --epochs "${EPOCHS}" \
    --batchsize "${BATCH_SIZE}" \
    --memoryunits "${MEMORY_UNITS}" \
    --lookback "${LOOK_BACK}" \
    --stride "${STRIDE}" \
    ${ZOOM:+--zoom ${ZOOM}} \
    --accel-weight "${ACCEL_WEIGHT}" \
    --jerk-weight "${JERK_WEIGHT}" \
    --filename "${FILENAME}"

python ml4deltabot/controller.py \
    --input-directory "/dls/science/users/twy76392/ML/campaign" \
    --dataset-segment "${SEGMENT}" \
    --plant-model "${PLANT_MODEL}" \
    --stride "${STRIDE}" \
    ${ZOOM:+--zoom ${ZOOM}} \
    --accel-weight "${ACCEL_WEIGHT}" \
    --jerk-weight "${JERK_WEIGHT}" \
    --filename "${CONTROLLER_FILENAME}"

# -----------------------------------------------------
# Final test: closed-loop controller + plant on the simulated trajectories,
# plus the zero/random-voltage check. The controller should clearly beat
# both; if not, the plant is ignoring voltage or the controller hasn't learned. 
# Controller should be a concatenation of different models ---> TODO
# # -----------------------------------------------------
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

echo "Job finished at $(date)"