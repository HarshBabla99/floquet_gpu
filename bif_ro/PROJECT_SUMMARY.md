# Floquet GPU project: bifurcation readout (bif_ro)

## Goal
Map the **nonlinear resonances** that spoil a bifurcation readout of a transmon, across the (resonator frequency, drive strength) plane, using Floquet simulations that have been ported from QuTiP/CPU to JAX/dynamiqs on GPUs (Yale SLURM cluster).

The readout works like this:
- A transmon is coupled to a Kerr nonlinear resonator (a "Kerr cat"), which is driven by a two-photon squeezing drive at ω_d ≈ 2ω_r.
- With the transmon in |g⟩, the resonator bifurcates into a cat state. With the transmon in |e⟩, the dispersive shift χ makes the drive off-resonant, so the resonator stays close to vacuum.
- Strong drive can resonantly excite or ionize the transmon. These resonances show up as narrow features, called **scars**, in landscape plots against ω_r (x-axis) and the AC Stark shift Δ_AC = χ·n̄ (y-axis).

## Composite system (`bif_ro/params.py`, `bif_ro/bif_ro_model.py`)
- **Hamiltonian:** H(t) = H_t ⊗ I + I ⊗ (ω_r a†a − K a†a†aa) + i g n_t ⊗ (a† − a) + A cos(ω_d t) · I ⊗ (a†² + a²).
- **Transmon:** built with scqubits (EJ = 2π·20 GHz, EC = 2π·0.2 GHz, ng = 0, ncut = 41), truncated to `transmon_dim` levels. The resonator is a Fock space truncated at `resonator_dim`.
- **Basis and labels:** the product basis index is i_t · resonator_dim + j_r.
- **Units:** 2π·GHz and ns.
- **Drive:** A = 2K·n̄, so the RWA gives ε₂ = K·n̄, a cat with n̄ photons. ω_d = 2ω_r.
- **Bare-parameter solve:** at each target dressed ω_r, the code solves for the bare (ω_r, K, g) that give a dressed ω_r on target, dressed Kerr = 500 kHz and χ = 20 MHz.
  - The dressed parameters come from the energies of labelled states. Each product state is labelled with the eigenvector it overlaps most.
  - The solve now runs on the GPU as a batched Newton iteration, with the Jacobian from Hellmann–Feynman.
  - It fails near level crossings, e.g. |0_t,2_r⟩ with |4_t,0_r⟩ near 9.92 GHz. Those frequencies are flagged (`param_solve_ok`) and all their outputs are NaN.
- **Tracked states:** |0_t,0_r⟩, |1_t,0_r⟩, |0_t,1_r⟩, |1_t,1_r⟩, in that array order (g0, e0, g1, e1). Their product labels are, for example, [0, 45, 1, 46] with resonator_dim 45.

## Floquet computation (`floquet/` package)
- **Basis:** the simulation runs in the eigenbasis of the static Hamiltonian H₀ (the dressed basis). The one-period propagator is computed in the interaction picture with `dq.sepropagator` (Tsit5), so the H₀ phases are exact.
- **Diagonalization:** a Cayley transform turns the propagator into a Hermitian matrix, and `eigh` gives the Floquet modes and quasienergies, folded into the first Brillouin zone.
- **Batching:** the GPU handles batches of frequencies × chunks of consecutive amplitudes (`lax.map`). Non-finite `eigh` results are recomputed with Jacobi.

## Two analyses, combined in a two-pass method (`bif_ro/bif_ro_floquet.py`)
1. **Blais branch analysis** (arXiv:2402.06615): each Floquet mode is followed up in amplitude from its bare state, by maximum overlap with the previous amplitude (one-to-one assignment). Along each branch the code records the mean excitation of the transmon, the resonator and the whole system. A jump in the transmon excitation signals ionization or a resonance.
2. **Displaced-state analysis** (Xiao et al., arXiv:2304.13656): an "ideal displaced state" (the bare state plus a low-order polynomial in scaled ω_d and A) is fitted to the modes, leaving out the resonant points. 1 − |⟨displaced|mode⟩|² then highlights the scars (`style='jaya_xu'`, clipped at 0.2).

**Two-pass method.** The ground truth is the original CPU code in `../dust/bif_ro`, and this port reproduces it.
- **Pass 1:** solve, do the branch analysis, and phase-fix each tracked mode along its branch (parallel transport).
- **Mask:** keep the points before the first transmon-excitation jump, defined as a rise of more than 1.2 over 3 amplitude steps.
- **Fit:** one fit over all frequencies, in the product basis. It uses `fit_cutoff = 8` (36 terms, including the y⁸ term) and drops no outliers.
- **Pass 2:** solve again and identify each tracked state with the mode that best overlaps its fitted displaced state, giving `displaced_state_overlaps`.

## Code layout
- `floquet/`: the GPU package (`compute_floquet.py`, `model.py`, `floquet.py`, `displaced_state.py`, `options.py`).
- `bif_ro/`:
  - `params.py`: the physics parameters.
  - `bif_ro_model.py`: the system, the GPU parameter solve, and the model with per-subsystem excitation.
  - `bif_ro_floquet.py`: the two-pass analysis.
  - `bif_ro_batched.py/.sh` and `bif_ro_config.sh`: the driver and SLURM script, with environment overrides, frequency chunks as array tasks, and a setup-only mode.
  - `plot.py` and `plot.ipynb`: `FloquetPlot`, with `FreqConcat` to merge chunk files lazily.
- The repo root also has transmon and IST drivers.
- **GPU_PORT_NOTES.md**: detailed working notes (pitfalls numbered 1–33, performance, validation). Read this first.

**Output HDF5** (W = frequencies, A = amplitudes, n = Hilbert dimension):
- `quasienergies` (W, A, n) and `avg_excitation` (W, A, 3, n), where the 3 is [transmon, resonator, composite].
- `mask` and `displaced_state_overlaps`, each (W, A, 4).
- `floquet_modes_initial` and `floquet_modes_final`, each (W, A, 4, n) in the product basis.
- The fit results: `fit_data`, `fit_ok`, `exponent_pairs`, `bare_states`.
- Groups `drive_params`, `static_params`, `system_params` and `args`.

## Status (2026-11-30)
- **Validation:** the GPU code matches the CPU pipeline up to QuTiP's solver tolerance (CPU QuTiP rtol 1e-6, GPU dynamiqs 1e-8).
- **Earlier run:** 6.5–12.5 GHz (3001 frequencies) is complete.
- **Production run:** 6.5–34 GHz at 2 MHz spacing (13,751 frequencies), n̄ from 0 to 20 (251 points, Δ_AC up to 0.4 GHz), dimensions 20 × 45 = 900.
  - It runs as six independent chunks, array job 35111431. Chunks 0, 1, 2 and 5 are done; 3 and 4 timed out and are being rerun.
  - Output files: `/home/hkb7/project_pi_sp979/hkb7/dust/bif_ro_gpu/bif_ro_<job>_<chunk>.h5`, about 83 GB each.

## Known caveats
- **Chunk boundaries:** each chunk has its own fit, so the displaced-state overlaps jump at the boundaries. The branch-analysis excitations are per frequency and join seamlessly.
- **Bifurcation threshold:** at n̄ = 20, χ = 2K·n̄_max, so the e state sits exactly at its bifurcation threshold. You accepted this.
- **Large coupling:** at high ω_r, holding χ fixed needs g of a few GHz (g/ω_r ≈ 0.1).
- **Failed frequency windows** in chunks 0–2: 9.922–9.926, 12.984–13.016 and 14.040–14.060 GHz, plus 16.924 GHz.
- **Fragile g-state results:** the g-state fits are sensitive to small changes in their inputs, and the jump mask can flip with solver noise at near-crossings.
- **Old-code bug:** the old CPU code's composite excitation omits a complex conjugate.
- **Slow blais plots:** reading the transmon excitation of one branch requires reading the whole `avg_excitation`, about 100 s per file. The proposed fix is to cache the excitations of the tracked branches, or have the driver save them directly.
- **`blais_branch` and `qenergy`** in `plot.py` were written for a single-mode system. `blais_branch` indexes the subsystem axis instead of the branches.

## Working rules
- **Cluster:** never submit SLURM jobs or request cluster resources without asking. The user submits.
- **Memory:** interactive sessions are capped at 10 GiB of host memory, and `/tmp` is private to each job. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing JAX.
- **Commits:** most changes from this session are uncommitted, on branch `tmon`.
