#!/bin/bash
# ===========================
# Run settings for bif_ro_batched.sh
# The physics parameters (system, drive frequencies and photon numbers) are in params.py
# ===========================

# FREQS_PER_BATCH and AMP_CHUNK can be overridden from the environment, e.g.
#   sbatch --export=ALL,FREQS_PER_BATCH=10 bif_ro_batched.sh

# Drive frequencies solved per batch. The batch's Floquet modes stay on the GPU:
# FREQS_PER_BATCH x num_photon_nums x hilbert_dim^2 complex values, ~1.2 GB per
# frequency for hilbert_dim = 600 and 201 photon numbers, and twice that at the peak
# of the solve. The remaining frequencies are added to the last batch.
FREQS_PER_BATCH=${FREQS_PER_BATCH:-4}

# Drive amplitudes solved at once on the GPU (each call: FREQS_PER_BATCH x AMP_CHUNK points)
AMP_CHUNK=${AMP_CHUNK:-4}

# Resonator frequencies "MIN MAX NUM" in GHz, overriding params.py if set, e.g.
#   sbatch --export=ALL,OMEGA_R_GHZ="6.5 9.5 1501" bif_ro_batched.sh
OMEGA_R_GHZ=${OMEGA_R_GHZ:-}

# Photon numbers "MAX NUM" (linspace(0, MAX, NUM)), and the truncations, overriding
# params.py if set. Delta_AC = chi * photon number, so MAX = 20 reaches 0.4 GHz.
PHOTON_NUMS=${PHOTON_NUMS:-}
RESONATOR_DIM=${RESONATOR_DIM:-}
TRANSMON_DIM=${TRANSMON_DIM:-}

# Split the frequencies into NUM_FREQ_CHUNKS independent runs; submit as an array
# (--array=0-$((NUM_FREQ_CHUNKS-1))), and each task runs the chunk of its task id.
NUM_FREQ_CHUNKS=${NUM_FREQ_CHUNKS:-1}

# SETUP_ONLY=1 only solves for the system parameters (minutes on the GPU) and saves
# them, to check a new grid before the full run
SETUP_ONLY=${SETUP_ONLY:-0}

# Hyperparameters for floquet
FIT_CUTOFF=8
MAX_STEPS=30000
FIT_FREQ_CHUNK=100 # drive frequencies per chunk in the online fit over the full range

# Jump detection in the transmon excitation, for the fit mask: a rise of more than
# EXCITATION_CHANGE over DIFF_WIDTH amplitude steps
DIFF_WIDTH=3
EXCITATION_CHANGE=1.2

# Save the tracked (initial) and identified (final) Floquet modes:
# 2 x num_freqs x num_photon_nums x 4 x hilbert_dim complex values, ~7.7 GB for 501 freqs
KEEP_FLOQUET_MODES=${KEEP_FLOQUET_MODES:-0}

# Results (project NFS space; written only at the end of the job)
SAVE_ROOT=/home/hkb7/project_pi_sp979/hkb7/dust/bif_ro_gpu
