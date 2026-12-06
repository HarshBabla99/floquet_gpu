#!/bin/bash
#SBATCH --job-name=bif_ro_flq_gpu
#SBATCH --partition=gpu_b200,gpu_h200,gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=35G
#SBATCH --time=23:59:00
#SBATCH -o out/%j-output.txt -e out/%j-errors.txt
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=harsh.babla@yale.edu
#
# Submit from the bif_ro directory: `sbatch bif_ro_batched.sh`.
# For a chunked run, submit as an array with one task per chunk, e.g.
#   sbatch --array=0-5 --export=ALL,NUM_FREQ_CHUNKS=6,... bif_ro_batched.sh
# The solve for the bare system parameters runs on the GPU (BifurcationROSystem), so
# 2 CPUs are enough.

set -euo pipefail
source bif_ro_config.sh

# Compute in node-local /tmp (private to this job, wiped when it ends); copy the
# result to the shared filesystem only at the end.
WORK_DIR=/tmp/floquet_${SLURM_JOB_ID}
SAVE_DIR=$SAVE_ROOT
# An array task (one frequency chunk) is named after its array job and task id
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  # one task per chunk: the array must cover exactly the chunks
  if [ "$NUM_FREQ_CHUNKS" -le 1 ] || [ "$SLURM_ARRAY_TASK_ID" -ge "$NUM_FREQ_CHUNKS" ]; then
    echo "array task $SLURM_ARRAY_TASK_ID does not match NUM_FREQ_CHUNKS=$NUM_FREQ_CHUNKS" >&2
    exit 1
  fi
  FREQ_CHUNK=$SLURM_ARRAY_TASK_ID
  OUTPUT_NAME=bif_ro_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.h5
else
  if [ "$NUM_FREQ_CHUNKS" -gt 1 ]; then
    echo "NUM_FREQ_CHUNKS=$NUM_FREQ_CHUNKS needs an array job (--array=0-$((NUM_FREQ_CHUNKS-1)))" >&2
    exit 1
  fi
  FREQ_CHUNK=0
  OUTPUT_NAME=bif_ro_${SLURM_JOB_ID}.h5
fi
[ "$SETUP_ONLY" = 1 ] && OUTPUT_NAME=${OUTPUT_NAME%.h5}_setup.h5
mkdir -p "$WORK_DIR" "$SAVE_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# The floquet package lives in the repo root (the parent of this directory) and is not
# installed into the environment, so make it importable from here.
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
module load uv
uv run python bif_ro_batched.py \
  ${OMEGA_R_GHZ:+--omega_r_ghz $OMEGA_R_GHZ} \
  ${PHOTON_NUMS:+--photon_nums $PHOTON_NUMS} \
  ${RESONATOR_DIM:+--resonator_dim $RESONATOR_DIM} \
  ${TRANSMON_DIM:+--transmon_dim $TRANSMON_DIM} \
  --num_freq_chunks="$NUM_FREQ_CHUNKS" \
  --freq_chunk="$FREQ_CHUNK" \
  --setup_only="$SETUP_ONLY" \
  --freqs_per_batch="$FREQS_PER_BATCH" \
  --amp_chunk="$AMP_CHUNK" \
  --fit_cutoff="$FIT_CUTOFF" \
  --diff_width="$DIFF_WIDTH" \
  --excitation_change="$EXCITATION_CHANGE" \
  --max_steps="$MAX_STEPS" \
  --fit_freq_chunk="$FIT_FREQ_CHUNK" \
  --keep_floquet_modes="$KEEP_FLOQUET_MODES" \
  --work_dir="$WORK_DIR" \
  --output_name="$OUTPUT_NAME"

# Copy under a temporary name, then rename, so a partial copy never looks complete.
cp "$WORK_DIR/$OUTPUT_NAME" "$SAVE_DIR/.$OUTPUT_NAME.partial"
mv "$SAVE_DIR/.$OUTPUT_NAME.partial" "$SAVE_DIR/$OUTPUT_NAME"
echo "saved $SAVE_DIR/$OUTPUT_NAME"
