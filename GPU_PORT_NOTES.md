# Floquet GPU port: working notes

Status as of 2026-11-02. These notes cover porting the `floquet` package from QuTiP/CPU to
JAX/dynamiqs on GPUs, running it on the Yale SLURM cluster (`gpu_b200`, `gpu_h200`,
`gpu_h100`, `gpu_devel`), and what we learned along the way. Job IDs are listed so that
logs in `out/` and `bif_ro/out/` can be found again.

Systems covered:

| System | Driver | Hilbert dim | Status |
|---|---|---|---|
| Transmon | `tmon_batched.py/.sh`, `tmon_config.sh` | 30 | Production; online fit validated |
| IST (fluxonium-like) | `ist_batched.py/.sh`, `ist_config.sh` | 40 | Runs; final refit still OOMs (online fit not wired in) |
| Bifurcation readout (transmon ⊗ Kerr-cat resonator) | `bif_ro/bif_ro_batched.py/.sh`, `bif_ro/bif_ro_config.sh`, `bif_ro/bif_ro_floquet.py` | 15 × 40 = 600 | Two-pass method of the original CPU code (§2b); matches the CPU reference up to solver noise (§6b); 1501 freqs in 92 min |

---

## 1. How the pipeline works now

Every driver follows the same pattern. Results are written to node-local `/tmp` during the
job and copied to project storage at the end.

```
setup (CPU)                      build H0/H1 (bif_ro: root-solve bare params per omega_r)
for each frequency batch:
    model = Model(H0, H1, omega_d[batch], amps[:, batch])   # diagonalizes H0 if not diagonal
    FloquetAnalysis(model, ...).run()
        compute_floquet_grid      GPU: vmap over freqs, lax.map over amplitude chunks
                                  (+ sequential Jacobi retry for non-finite points)
        branch_analysis           GPU: _branch_steps scan; host: clash LSA + permutation bookkeeping
        identify_floquet_modes    GPU overlaps; host LSA on (W, A, num_states, n)
        displaced-state fits      host numpy (per batch)
    write quasienergies, avg_excitation -> result file; picked modes, overlaps -> scratch file
full-range refit                  host: online QR least squares, streaming from the scratch file
cp result to project storage      (.partial name, then mv)
```

The full Floquet-mode array, `(W, A, n, n)` complex128, stays on the GPU. Only small derived
arrays reach the host.

**bif_ro is different: it runs two passes** (`BifurcationROAnalysis.run()`, §2b), as the
original CPU pipeline did, so it solves the Floquet problem twice:

```
setup (CPU)                      root-solve bare params per omega_r
initial pass, for each batch:    solve; branch analysis; parallel-transport the tracked modes;
                                 mask from the transmon-excitation jump (per frequency)
                                 -> quasienergies, avg_excitation, mask (result), tracked modes in
                                    the product basis (scratch, or result with KEEP_FLOQUET_MODES=1)
fit, once, all frequencies:      online QR, product basis, explicit mask (no overlap cutoff)
final pass, for each batch:      solve again; identify the modes by overlap with the fitted
                                 displaced states -> displaced_state_overlaps
```

---

## 2. Code changes made in this session

### Package (`floquet/`)

**`compute_floquet.py`**
- `compute_floquet` is a module-level function, `@partial(jit, static_argnames=("options", "eigh_impl"))`.
  Its signature is `(model, omega_d, amp, freq_idx=0, *, options, eigh_impl=None)`.
- It computes the interaction-picture propagator in the H0 eigenbasis, undoes the frame, then
  diagonalizes with a Cayley transform `H = i (I+W)^-1 (I-W)` followed by a Hermitian `eigh`.
  Quasienergies are folded into the first Brillouin zone and modes are phase-fixed on their
  largest component.
- `eigh_impl` selects `jax.lax.linalg.eigh(..., implementation=EighImplementation[...])`.
  `None` means the JAX default.
- `_compute_floquet_grid` (jitted, `options` static) vmaps over frequencies (with `freq_idx`,
  so H0 can depend on frequency) and uses `lax.map(..., batch_size=options.amp_chunk)` over
  amplitude rows.
- The `compute_floquet_grid` wrapper finds non-finite points, recomputes each one with
  `options.retry_eigh` (Jacobi), scatters them back, raises `FloatingPointError` if any are
  still bad, and prints a count.
- `compute_floquet_grid._cache_size` exposes the number of compiled versions, for logging.

**`model.py`** (`Model` is an `eqx.Module`)
- Array fields are pytree leaves. `hilbert_dim` is `eqx.field(static=True)`.
- **Multi-mode support:** if H0 is not diagonal, it is diagonalized and the simulation runs in
  its eigenbasis. `diagonalize` labels each eigenvector by the basis state it overlaps most,
  using `linear_sum_assignment` on `|evecs|`, and fixes the phase so that overlap is real and
  positive. The bare states are then the identity, so all fit and branch code is unchanged.
  H0/H1 may be `(n, n)` or per-frequency `(W, n, n)`; `H0_evals_at` and `H1_tilde_at` select
  the slice for one frequency.
- `hamiltonian` uses `p[:, None] * H1 * conj(p)[None, :]` instead of `diag(p) @ H1 @ diag(p)†`,
  which is O(n²) instead of O(n³).
- `mean_excitation` is written in `jax.numpy` so it can run under jit. It weights each bare
  state by its index, or by its energy rank when H0 was rotated.

**`floquet.py`** (`FloquetAnalysis`)
- **Branch analysis on the GPU** (`_branch_steps`, jitted `lax.scan`):
  - The overlaps between the modes at amplitudes a-1 and a do not depend on how the branches
    were ordered before. So all amplitude steps are independent: argmax overlaps and
    `mean_excitation` are computed on the device in one pass.
  - The host then runs scipy `linear_sum_assignment` only where the argmax is not one-to-one,
    composes the permutations (`order_a = assignment_a[order_{a-1}]`), and reorders the
    quasienergies and excitations once at the end.
- `identify_floquet_modes` takes the modes as a device array. The overlap einsum and the
  `take_along_axis` run on the GPU; only `(W, A, num_states, n)` comes back to the host.
- `_clashes(idx)` is factored out and shared with `_linear_sum_assignment` (argmax first,
  scipy fallback only on clashes).
- `run()` no longer copies the full modes to the host. It prints solve, branch and
  displaced-state times.

**`displaced_state.py`** (online fit; committed in `61d0ab2`)
- `displaced_states_fit` dispatches to `_displaced_states_fit_online` when
  `options.fit_freq_chunk` is smaller than the number of frequencies. It accepts h5py
  datasets, so only one chunk is in memory at a time.
- Shared helpers: `_points_to_fit` (mask, subtract the bare state, drop `|.| > 1` outliers)
  and `_solve_fit` (warnings, lstsq, `fit_ok`).
- **Runs on the GPU (`jnp`).** Points that are masked out or are outliers become zero rows
  instead of being removed. Zero rows leave R and the solution unchanged, and they keep
  every shape fixed, so nothing recompiles. The online QR starts from zero (p × p) and
  (p × n) arrays. `fit_ok` is now "finite result" (`jnp.linalg.lstsq` does not raise).
  The public overlap and fit methods still return numpy arrays, so the drivers are
  unchanged. CPU tests match the numpy version to ≤ 4e-15.

**`options.py`**
- New options:
  - `amp_chunk=4`
  - `fit_freq_chunk=None`
  - `default_eigh=None`
  - `retry_eigh="JACOBI"` (falls back to None on CPU)
- Sets the dynamiqs device and double precision.

### Drivers

- **`tmon_batched.py/.sh` and `ist_batched.py/.sh`:**
  - always run as SLURM arrays (`zeta_idx = id // NG_NUM`, `ng_idx = id % NG_NUM`);
  - use a contiguous linspace frequency grid in batches;
  - write HDF5 to `/tmp`, then copy to project storage;
  - store `drive_params`, `static_params` and `args` groups.
  - The transmon driver uses the online refit plus chunked overlaps (`--fit_freq_chunk`).
- **`bif_ro/bif_ro_model.py`:**
  - `BifurcationROModel(Model)` adds a static `subsystem_dims` field.
  - Its `mean_excitation` returns a per-subsystem marginal excitation (reshaping the
    product-basis probabilities) plus the composite rank, with shape `(W, n_subsys + 1, n)`.
  - `BifurcationROSystem` does the bare-parameter root solve per omega_r and builds
    `model(freq_slice)`.
  - **The model is built on the GPU.** H0 = A + ω_r·B + K·C + g·D, where A–D come once from
    `coupled_system`/`kerr_cat`. `BifurcationROModel.__init__`/`diagonalize` do a batched
    `eigh` with a Jacobi retry (`eigh_with_retry`), argmax labelling (scipy only on
    clashes), phase fixing, and the H1 rotation, all on the device.
  - Against the numpy build at dim 600, the tracked states agree to ≤ 3e-14. 12 of the 600
    eigenvectors differ by up to 1e-8: those at the truncation edge (transmon levels 13–14),
    whose level gaps are ~4e-5 and therefore sensitive to rounding in H0.
- **`bif_ro/bif_ro_batched.py/.sh/_config.sh`:**
  - mirrors the transmon driver, with memory and runtime checkpoints (`memory_report()`);
  - exports `PYTHONPATH` to the repo root;
  - names the output `bif_ro_${SLURM_JOB_ID}.h5`;
  - `FREQS_PER_BATCH` and `AMP_CHUNK` can be overridden with `sbatch --export=ALL,...`.

## 2b. Two-pass bif_ro (2026-10-31 to 11-02)

The single-pass bif_ro run identified the modes by overlap with the bare (or
previous-range) states and masked the fit with an overlap cutoff. The original CPU code
(`../dust/bif_ro/`, see its README) does something else, and that is the ground truth:
branch analysis first, a mask from the transmon excitation, one fit, then a second Floquet
pass that identifies the modes with the fitted displaced states. This is now ported.

### Package (`floquet/`); default behaviour unchanged (bit-identical to `HEAD` on the fit tests)
- **`displaced_states_fit(..., mask=None)`**: an explicit boolean mask
  `(W, A, num_states)` replaces `ovlp > overlap_cutoff`, in both the one-shot and online
  fits. Pass exactly one of `ovlp_with_bare_states` and `mask` (`ValueError` otherwise). The
  mask may be an h5py Dataset (sliced per chunk by `_fit_mask`).
- **`DisplacedState(..., bare_states=None)`**: per-frequency bare states
  `(num_omega_d, num_states, n)`, for fitting in a basis that is not the H0 eigenbasis
  of each frequency (pitfall 22). `_bare_states(omega_d_idxs)` gives either these or the
  identity rows; `displaced_state()` and `_points_to_fit` subtract them per frequency.
- **`Options(fit_include_max_amp_order=False)`**: if True, the amplitude exponents run to
  `fit_cutoff` instead of `fit_cutoff - 1`, i.e. the pure term y^fit_cutoff is included
  (36 instead of 35 terms at fit_cutoff 8, as in the old code).
- **`Options(fit_drop_outliers=True)`**: False keeps the points where some
  |mode - bare| component exceeds 1 (the old code never dropped them).
- **`FloquetAnalysis.branch_order(modes)`** returns `(order, excitation)`, and the static
  **`sort_by_branch(order, quasienergies, excitation)`** applies it. `branch_analysis` is now
  these two calls, so callers can get the branch order without solving twice.

### `bif_ro/bif_ro_floquet.py` (new)
- `transition_mask(transmon_excitation, diff_width=3, excitation_change=1.2)`: a verbatim
  port of the old mask. A jump is a rise > 1.2 over 3 amplitude steps; the start of the first
  jump and everything above it are excluded, and so are the last `diff_width` amplitudes
  (they have no difference). Reproduces the old `mask.npy` exactly from the old excitations.
- `BifurcationROAnalysis(system, state_indices, options, diff_width, excitation_change)`:
  - `initial_pass(model)`: solve, `branch_order`, gather the tracked branches on the device,
    parallel transport (trick in §4), rotate to the product basis with `H0_evecs`.
  - `fit(tracked_modes, mask, bare_states)`: `DisplacedStateFit` on a placeholder grid
    model with the product-basis bare states, `mask=`, online over h5py datasets.
  - `final_pass(model, displaced_state, coeffs, freq_slice)`: solve again, rotate the
    displaced states into the dressed basis (`evecs^dag @ psi`), overlaps with all n modes,
    one-to-one assignment (`_linear_sum_assignment`), phase so the overlap is real.
  - `run(batch_slices, result_file, modes_file, report)`: both passes and the fit; writes
    `fit_data`, `fit_ok`, `exponent_pairs`, `bare_states` to the result file.

### Driver (`bif_ro_batched.py/.sh`, `bif_ro_config.sh`)
- Uses `BifurcationROAnalysis`; sets `fit_include_max_amp_order=True`,
  `fit_drop_outliers=False`.
- Removed `--overlap_cutoff` and `--fit_range_fraction` (unused by the two-pass method).
  Added `--diff_width`, `--excitation_change`, and `--omega_r_ghz MIN MAX NUM` to override
  params.py's frequencies (`OMEGA_R_GHZ="6.5 9.5 1501"` in the config/env).
- `KEEP_FLOQUET_MODES=1` writes `floquet_modes_initial` (tracked) and
  `floquet_modes_final` (identified), both in the product basis, to the result file:
  ~23 GB at 1501 freqs. Otherwise the tracked modes go to scratch (needed by the fit).
- New result datasets: `mask`, `fit_data`, `fit_ok`, `exponent_pairs`, `bare_states`;
  `system_params/param_solve_ok` and `param_residuals` (pitfall 32).
- `--mem=50G` (was 32G; pitfall 31).

### `bif_ro/tests/compare_to_cpu.py` (new)
Compares a result file (written with `KEEP_FLOQUET_MODES=1`) with the merged outputs of the
CPU pipeline: mask, exponent pairs, coefficients, overlaps, bare/tracked/identified modes,
quasienergies and excitations. Streams in frequency chunks and reduces to per-point maps
(optional `.npz`) and log-histograms, so it stays well under the 10 GiB interactive cap.
Usage: `compare_to_cpu.py OLD_DIR NEW_H5 [MAPS_NPZ] [FREQ_CHUNK]`.

### Uncommitted at the time of writing

Everything in §2b: `floquet/displaced_state.py`, `floquet/floquet.py`, `floquet/options.py`,
`bif_ro/bif_ro_batched.py/.sh`, `bif_ro/bif_ro_config.sh`, and the new
`bif_ro/bif_ro_floquet.py` and `bif_ro/tests/`. These notes are untracked too.

---

## 3. Pitfalls we hit (and the fix)

### JAX / dynamiqs
1. **jit on a method with non-array arguments fails.** Fix: module-level function, `Options`
   as a static argument, and `Model` as an `eqx.Module`, so arrays are traced and dims are
   static.
2. **XLA preallocation kills jobs.** By default JAX reserves 75% of GPU memory, which also
   costs about 4.5 GB of host RAM. Under the 10 GiB interactive cap, or a tight `--mem`, the
   cgroup OOM-killer stops the kernel. Fix: set `XLA_PYTHON_CLIENT_PREALLOCATE=false`
   **before** importing jax; every driver does this.
3. **The GPU `eigh` can silently return NaN.** cuSOLVER's default (syevd) sometimes fails to
   converge for n > 32, and JAX turns `info != 0` into NaN with no warning. Observed rates:
   about 1 in 55k matrices at n = 40 (IST) and about 1 in 100k at n = 600 (bif_ro).
   Downstream it shows up as "invalid numeric entries" inside `linear_sum_assignment`.
   Fix: detect non-finite points and recompute only those with Jacobi.
4. **Jacobi is not a drop-in default.** The batched Jacobi kernel only handles n ≤ 32, and at
   n = 40 it was 39× slower (372 ms vs 9.5 ms per 4000-matrix chunk). Use it only for the
   retry. A retry costs about 4 s at n = 600, mostly compiling the single-point path.
5. **Mixing drive strengths in one vmapped solve costs more per step.** On the transmon,
   per-point-step cost rose from 0.59 µs (uniform amplitudes) to 3.65 µs (ξ² in [0, 3]),
   even though step counts barely changed. A 1000-freq × 201-amp batch took 398 s unchunked
   vs 27–29 s chunked by 2–4 amplitude rows (bit-identical results). `lax.map` takes
   consecutive amplitudes, which keeps each call uniform.
6. **A full-range slice of a JAX array is free; a partial slice copies.** `x[:, 0:A]` returns
   the same buffer, while `x[:, 0:A//2]` allocates a new one. This matters for
   `fit_range_fraction < 1` with modes on the device.
7. **`np.asarray(jax_array)` is read-only.** Use `np.array(...)` when the host copy will be
   written to.
8. **`_compute_floquet_grid` holds two copies of the modes at peak.** `lax.map` stacks
   `(A, W, n, n)` and `swapaxes` then copies it, about 2.33 GB per frequency at n = 600.
   Not fixed yet (see §7).
9. **An uneven last batch recompiles.** `frequency_batches` adds the remainder to the last
   batch, which costs one extra compile (10–80 s) and a higher memory peak. Choose frequency
   counts that are multiples of the batch size.

### NumPy / SciPy
10. **`np.einsum` defaults to `optimize=False`, a single-threaded C loop.** At n = 600,
    `"wih,wkh->wik"` took 616 ms vs 36 ms through BLAS. That one line was 91% of a 4.4 h run.
    `optimize=True` (or `matmul`) dispatches to batched BLAS in numpy 2.5 (`bmm_einsum`).
    Older numpy used `tensordot`, which cannot handle a batch index shared by both inputs and
    the output. For `jnp.einsum` the argument doesn't matter: every value lowers to the same
    single `dot_general` (checked via StableHLO).
11. **Normal equations square the condition number.** For the transmon fit at
    fit_cutoff = 6, cond(P) = 2.8e4 but cond(PᵀP) = 8e8. Use QR. For recursive least squares,
    the Woodbury update is for Q = (PᵀP)⁻¹ and needs a minus sign; it still squares the
    conditioning.
12. **The one-shot fit with h5py inputs** failed with `TypeError: Dataset > float`. Fix:
    `np.asarray` before masking.

### Drivers / HDF5 / SLURM
13. `Path` objects cannot be stored in HDF5 (convert to `str`). `--state_indices` was parsed
    as strings (fix: `[int(x) for x in s.split(",")]`). `vars(dict)` on scqubits init data
    failed.
14. **`floquet` is not installed in the uv environment.** Scripts run from `bif_ro/` failed
    with "No module named 'floquet'". Fix: `export PYTHONPATH=<repo root>` in the `.sh`.
15. **Fixed output names overwrite earlier runs.** Fixed: the job ID is now in the name.
16. **Interactive jobs have a 10 GiB host-RAM cap.** A synthetic n = 600 benchmark with 50
    amplitudes was OOM-killed (exit 137).

### Reading cluster metrics
17. **The portal's GPU-utilization trace samples about every 30 s.** Single 0% dips are
    sampling artifacts that land in the ~0.4 s host gap between batches (with ~6% idle,
    about 2 of ~32 samples are expected to hit a gap). Check the per-batch times in the log
    before concluding anything.
18. **"GPU utilization" means some kernel was running, not that the GPU was full.** It reads
    ~100% even when the ODE under-fills the SMs.
19. **When several of your jobs share a node, the portal's per-job GPU trace can disagree
    with the log.** Job 30180278 showed 0% for 6 minutes while its log shows a 17 s solve
    every 31 s. Trust the logs.
20. **Noisy neighbours.** Cores are dedicated (`ConstrainCores=yes`), but L3 cache and memory
    bandwidth are shared. On a1116u09n01 (AMD Turin 9575F, 8 B200s), other users' jobs
    slowed our CPU phases by 3–20×. Signs:
    - large `SystemCPU` in `sacct` (29 min vs the usual 1–3 min);
    - setup time varying from 155 s to 1,396 s for identical work;
    - recovery the moment particular co-tenant jobs ended.
    The GPU solve was unaffected (per-batch solve constant to 0.1 s). **Benchmark with the
    steady-state solve time per batch, not wall time.**

### Physics / analysis
21. **Displaced-state fits for |0t,0r⟩ and |0t,1r⟩ are not reproducible across batch sizes.**
    - Their coefficients reach about 1e4, and between runs that differ only in batch size the
      overlaps change by up to 1.0.
    - Cause: the final refit's mask comes from per-batch fits, whose polynomial basis
      (ω order capped at the number of frequencies in the batch) and ω scaling depend on the
      batch.
    - Only these states are affected because their overlaps sit near the 0.8 cutoff (the
      resonator forms a cat state).
    - The e states (|1t,·⟩) are reproducible to about 1e-6. Quasienergies agree to ≤ 4e-8.
      Fewer than 1 in 10⁶ `avg_excitation` entries change, and no tracked state does.
    - `fit_range_fraction < 1` would make even the mode identification depend on the batch
      in this batched pipeline.
    - **bif_ro no longer works this way** (§2b): its mask is computed per frequency from the
      transmon excitation, and the one fit covers all frequencies, so in principle nothing
      depends on the batch size any more. Not yet re-tested across batch sizes. The g-state
      fits are still the sensitive ones (pitfall 27). The transmon and IST drivers still
      use the single-pass method.

### Two-pass bif_ro and the CPU comparison
22. **The fit ansatz depends on the basis.** The fit is `mode - bare = sum_t c_t x^k0 y^k1`
    with constant coefficients. In the dressed basis of each frequency the basis itself
    rotates with omega_d, so fitting there is a different ansatz from fitting in the fixed
    product basis (the old code), not just a change of basis. To reproduce the old fit,
    rotate the tracked modes to the product basis (`evecs @ c`) and pass the product-basis
    bare states (`evecs[:, :, state_indices]`) to `DisplacedState(bare_states=...)`.
23. **The old code's composite excitation is wrong.** `_calculate_mean_excitation` in
    `../dust/bif_ro/floquet/floquet.py` computes `einsum("ij,kj->ik", bare_states, modes)`
    without conjugating the bare states, and the coupling `1j*g*n(a†-a)` makes them
    complex. At zero drive it gives 0.006 instead of 0 for the ground state.
    Only `avg_excitation[..., 2, :]` (composite) is affected: branch tracking, phases and the
    transmon excitation (which drives the mask) conjugate correctly, and nothing used the
    composite. The new value is correct, so the two never match.
24. **The old `assignment_idxs` is not one-to-one at n = 600** (an argmax per product
    state; one-to-one at none of the 1501 frequencies, though it was for the tiny 5 × 8
    system). Don't use it to map old (energy-ordered) branches to new (product-labelled)
    ones. Use the energy rank instead: the new composite excitation at zero drive is
    exactly each label's rank.
25. **QuTiP's defaults are less accurate than the GPU solve, especially for high states.**
    QuTiP integrates in the lab frame with rtol 1e-6 (atol 1e-8). The zero-drive quasienergies
    of the old run differ from the exact eigenvalues (mod omega_d) by ≤ 1e-9 for the lowest
    10 states, 2e-4 at energy rank 100–300, and 3e-2 at the truncation edge (~450 GHz). The
    GPU code's interaction picture makes the H0 phases exact (≤ 1.2e-8 for every state).
    Consequences: old-vs-new comparisons of high branches are meaningless, and tracked modes
    differ at the level of QuTiP's tolerance (g states median 1.3e-5). To compare logic,
    run both at atol = rtol = 1e-10 (patch `FloquetBasis` options in the old code;
    `Options(atol=, rtol=)` in the new one).
26. **The transmon-jump mask is fragile at near-crossings.** In the full comparison, 92 of
    6004 (freq, state) cutoffs moved, almost all for the g states. 67 came from the two runs
    following different branches for one or a few amplitude points at a near-exact crossing
    (e.g. a jump of 2.5 in one run and 0.01 in the other). 25 were on the same branch with the
    jump close to the 1.2 threshold (1.18 vs 1.28). Solver noise alone is enough to move a
    cutoff by tens of amplitude steps.
27. **Coefficient differences overstate fit differences.** With 36 terms up to order 8, the
    coefficients can change by several % in combinations that cancel: the e-state
    coefficients differed by 4% while the e-state overlaps agreed to 1e-10 (6 and 11 of
    301,701 points > 1e-3). Compare the overlaps or the fitted states, not the coefficients.
    The g-state fits (cat states) are the genuinely sensitive ones (see also pitfall 21).
28. **JAX rejects indexing with a Python list** (`TypeError: Using a non-tuple sequence for
    multidimensional indexing`). `jnp_array[state_indices]` needs
    `np.asarray(state_indices)`.
29. **HDF5 cannot store `None`.** An argparse default of None (`--omega_r_ghz`) broke
    writing `vars(args)`; convert it to `str` like `Path`.
30. **Each interactive SLURM job has its own private `/tmp`.** Scratch data from one
    interactive session is gone in the next one, even on the same node. Keep anything
    worth rerunning (test scripts, comparison tools) in the repo.
31. **`sacct` MaxRSS includes far more than the Python process.** Job 31564018 reported
    MaxRSS 33.5 GB against `--mem=32G`, while the in-process RSS peaked at 6.1 GB. Most likely
    page cache from writing the 29 GB result file to `/tmp` and copying it out. It finished,
    but with `KEEP_FLOQUET_MODES=1` at 1501 freqs it is close to the limit; raise `--mem` or
    drop the modes if it gets killed. Raised to 50G on 2026-11-28.
32. **The bare-parameter root solve fails at resonances, and used to abort the whole job.**
    Job 31819207 (`OMEGA_R_GHZ="6.5 12.5 3001"`, H200) died in setup after 35 min at
    omega_r/2pi = 9.922 GHz, before any Floquet solve. Near a dressed 9.92–9.93 GHz,
    |0_t,2_r> crosses |4_t,0_r> (~19.84 GHz): the induced Kerr has a pole, and the bare Kerr
    needed for a dressed 500 kHz goes 0.24 -> -0.01 MHz (9.920 GHz) and back from 0.57 MHz
    (9.928 GHz). A warm start cannot follow it, and scipy can report success with residuals
    of 1e-5 on a wrong branch (state labelled |0_t,2_r> only 74% pure).
    Fix (`optimize_system_parameters`): accept a solve only if max |residual| ≤
    `RESIDUAL_TOL = 1e-8`; try warm start, nudged guess, then the analytic estimate; if all
    fail, warn and flag (`param_solve_ok`) instead of raising. A flagged frequency keeps the
    last accepted parameters as a finite placeholder (fixed batch shapes), is masked out of
    the fit, and all its outputs (quasienergies, avg_excitation, overlaps, modes,
    bare_states, undriven_evals, dressed_parameters) are NaN; `assignment_idxs` is -1. On the
    job's 2 MHz grid, exactly 9.922–9.926 GHz are flagged; 9.90–12.50 GHz is otherwise fine.
    Tested on CPU: a tiny run with one forced failure gives NaN rows for that frequency only,
    every other output bit-identical to a run without the failure, and the same fit as
    masking that frequency out.
33. **SLURM cancels a GPU job whose GPU is idle for an hour, and the CPU setup was that
    long.** Job 35018985 (`6.5 12.5 3001`, H200, 2 CPUs) spent 3937 s in the sequential
    scipy root solve plus a second diagonalization of every H0, and was cancelled at
    66 min, just as setup finished. Fix: the setup now runs on the device
    (`BifurcationROSystem.solve_system_parameters`, default `param_solver="device"`):
    - H0 = A + omega_r B + K C + g D, so a batch of frequencies is one batched `eigh`.
    - The dressed parameters are fixed linear combinations (`DRESSED_COMBOS`) of the
      energies of six labelled states, so their Jacobian with respect to (omega_r, K, g)
      is <v|B|v>, <v|C|v>, <v|D|v> (Hellmann-Feynman) from the same diagonalization.
    - Damped Newton, batched (`solve_bare_parameters`): a step is accepted if it lowers
      max |residual| (lam doubles), else rejected (lam halves); each iteration
      diagonalizes only the frequencies still iterating, in calls of at most
      `SOLVE_CHUNK = 128` padded to powers of two (few compiled shapes).
    - Every frequency starts from the analytic estimate; failures are retried in rounds
      from the nearest accepted neighbour (lower first) and its nudged version
      (g * 0.95), until a round adds nothing. Same acceptance (`RESIDUAL_TOL = 1e-8`) and
      NaN flagging as pitfall 32.
    - The undriven evals, labels and dressed parameters come from the last accepted
      Newton step, so the second diagonalization pass is gone.
    Validated on CPU against the scipy solve (`param_solver="scipy"`, kept as a reference):
    9.90–9.96 GHz at 2 MHz (31 freqs) and 6.5–12.5 GHz at 0.1 GHz (61 freqs) give the same
    accepted/failed sets (9.922, 9.924, 9.926 GHz fail in both), bare parameters to
    ≤ 2e-9 relative (≤ 4e-8 for K at 9.920 GHz, where K ≈ -0.012 MHz), identical
    `assignment_idxs`, undriven evals ≤ 4e-8, dressed parameters ≤ 4e-10, residuals
    ≤ 2e-10. A tiny driver run matches the scipy-setup run (overlaps 3e-12,
    quasienergies 2e-9). GPU speed not yet measured. Rough estimate: ~3001 × 8
    diagonalizations at n = 600, minutes rather than an hour.

---

## 4. Tricks worth reusing

- **Interaction picture in the H0 eigenbasis + Cayley + Hermitian eigh** for the Floquet
  modes. A random phase (`cayley_phi`) avoids the singularity at eigenvalue -1.
- **Chunk the amplitude axis with `lax.map(batch_size=...)`.** Keeps each vmapped call
  uniform and bounds memory.
- **Retry wrapper.** Run the fast batched path, then recompute only the failed points
  sequentially, so there is no recompile for a variable number of bad points.
- **Online least squares by running QR.** Stack `[R; P_chunk]`, refactor, and update
  `Z = Qᵀ [Z; Y_chunk]`; the final solve is `R c = Z`. This is exact, not approximate: R after
  the last chunk is the R factor of all rows. Memory is O(p² + p n) regardless of the number
  of points. On the transmon, chunked and one-shot fits agreed to about 1e-11 (coefficients)
  and 1e-14 (overlaps). `q.T` is correct only because P is real.
- **Branch analysis without sequential dependence.** Overlaps between consecutive amplitudes
  are independent of the previous ordering, so compute every step on the device and compose
  the permutations on the host.
- **Multi-mode via the dressed basis.** Label the eigenvectors by product state with LSA and
  fix their phases. All single-mode machinery then works unchanged, and the state indices
  are `np.ravel_multi_index` of the product labels.
- **Per-subsystem excitation without partial traces.** Reshape `|c|²` to `subsystem_dims`
  and sum over the other axes.
- **Estimate GPU memory on CPU:**
  `jit_fn.lower(...).compile().memory_analysis()` (arguments + outputs + temporaries). This
  matched the GPU to within about 3 GB.
- **Count ODE steps:** `res.infos.nsteps` from `dq.sepropagator`, for checking the cost of
  heterogeneity.
- **SLURM hygiene:**
  - private node-local `/tmp`, then `cp` to `.<name>.partial` and `mv`;
  - output names with `${SLURM_JOB_ID}`;
  - env-overridable config (`VAR=${VAR:-default}`);
  - pin the partition when benchmarking;
  - short `--time` helps backfill.
- **Diagnosing contention:** compare `sacct` `UserCPU`/`SystemCPU`, and list co-tenants with
  `sacct --allusers -N <node> -S t -E t -s R`.
- **Parallel transport without a sequential loop.** The old `_step_in_amp` fixed each mode's
  phase so that its overlap with the previous (already transported) mode is real. With
  theta_a = angle(<raw_{a-1}|raw_a>) and raw_{-1} = the bare state, the transported mode is
  `raw_a * exp(-i * cumsum(theta)_a)`: one `jnp.cumsum` over the amplitude axis. The result
  is independent of the raw modes' phase convention (QuTiP's vs ours), because each step
  only uses the relative phase, so the old and new tracked modes agree directly.
- **Fit in a fixed basis by passing the bare states** (`DisplacedState(bare_states=...)`)
  and modes in that basis; the identification can stay in the dressed basis by rotating the
  displaced states with `evecs^dag` (overlaps are basis independent).
- **Attribute an old-vs-new difference by swapping inputs.** Refit with (old modes, old
  mask), (old modes, new mask), (new modes, old mask), and evaluate
  |<displaced(old coeffs)|new modes>|. The first isolates the fit code, the others the mask,
  the modes, and how much of the overlap difference is due to the coefficients vs the modes
  (§6b).
- **Stream big comparisons into per-point maps and log-histograms** (`Stats` in
  `bif_ro/tests/compare_to_cpu.py`): max, counts above thresholds and approximate quantiles
  without keeping per-entry arrays (which were ~6 GB at 1501 × 201 × 600).
- **Converge both solvers before trusting a discrepancy.** A tiny system (5 × 8, 6 freqs ×
  25 amps) runs the old QuTiP pipeline and the new one on CPU in about a minute; at
  atol = rtol = 1e-10 everything agreed to ≤ 1e-10 (overlaps), so remaining full-scale
  differences can be attributed to tolerance.

---

## 5. Performance record

### Transmon (dim 30)
- Batched solve with amplitude chunking: about 14× faster than unchunked. Throughput plateaus
  at about 4k points per call.
- Job 30003341 (ζ = 0.28, ng = 0, online fit): 32.5 min. The fit data and overlaps matched
  the original `tmon_gpu/` run; other differences came from B200 vs H200. Host memory stayed
  ≤ 2.5 GB, whereas the single-shot fit (job 29347749_25) spiked to 15 GB at the end.
- The GPU and host take turns (the GPU is busy about 50–75% of the time), so overlapping
  them would help here too.

### Bifurcation readout (dim 600, 501 frequencies × 201 photon numbers = 100,701 points)

| Job | Change | Wall time | Notes |
|---|---|---|---|
| 30039854 | first GPU port | 4 h 32 min | branch-analysis einsum 242.7 min (91%), solve 16.6 min; host RSS 7.2 GB |
| 30067903 | branch analysis on GPU, modes kept on device | 24 min 44 s | solve 15.4 min, branch 0.24 min; host RSS 2.5–2.8 GB; GPU peak 12.4 GB; ~4.4 min copying 2 GB to project storage |

All outputs were bit-identical to 30039854, except `avg_excitation` (≤ 1.4e-12, computed on
GPU instead of CPU).

**Batch-size sweep** (`amp_chunk` 4, all on B200; steady-state numbers unaffected by the
neighbour contention):

| Freqs × amp_chunk | Points in flight | Solve / frequency | Batch loop | Compile | GPU peak |
|---|---|---|---|---|---|
| 2 × 4 (30180276) | 8 | 2.75 s | 24.0 min | 9 s | 8 GB |
| 4 × 4 (30180277) | 16 | 2.08 s | 18.5 min | 8 s | 14 GB |
| 4 × 8 (30067903) | 32 | 1.77 s | 16.0 min | 22 s | 16 GB |
| 10 × 4 (30180278) | 40 | 1.69 s | ~15.4 min (clean) | 12 s | 30 GB |
| 20 × 4 (30180279) | 80 | 1.52 s | 13.8 min | 7 s | 57 GB |
| 50 × 4 (30180280) | 200 | 1.42 s | 14.2 min | 80 s | 138 GB (XLA rematerialization warnings) |

Findings:
- **Throughput depends on points in flight** (frequencies × `amp_chunk`), with diminishing
  returns beyond about 80.
- **GPU memory grows ~7× faster per point in flight when adding frequencies**: ~0.7 GB per
  point via frequencies, ~0.1 GB via `amp_chunk`. Each frequency stores all 201 amplitudes'
  modes (twice, see pitfall 8).
- **Step counts change slowly along consecutive amplitudes** (dim 600, ω_r = 6.5 GHz):
  - amplitudes 0–7 take 3, 6, 6, 7, 7, 7, 7, 8 steps;
  - every amplitude in 96–104 takes 13 and every amplitude in 192–200 takes 15;
  - every frequency tested takes 13.
  So the slowest point in a chunk costs little (mean/max ≥ 0.8 for the first chunk, 1.0
  elsewhere). The 4 × 8 run sits on the `amp_chunk`-4 curve, so there's no detectable
  heterogeneity penalty at 8. Pitfall 5 is still a reason to check 16+.
- **Rough FLOP estimate:** ~100 GFLOP of ODE work per point (8n³ per right-hand side ×
  ~6 evaluations per step × ~11 steps). At 32 in flight that's about 13 TFLOP/s, about a
  third of B200 FP64 peak, unless the per-matrix eigh at n = 600 takes a significant share.
  Not profiled yet. H100/H200 have higher FP64 tensor-core peak than B200, so they may be
  faster if the ODE dominates.

**`amp_chunk` sweep** (4 frequencies per batch, all on B200, jobs 30425285–30425291):

| Freqs × amp_chunk | Points in flight | Solve / frequency | Same points in flight via frequencies | Batch loop | GPU peak (batch 1) |
|---|---|---|---|---|---|
| 4 × 2 | 8 | 2.73 s | 2.75 s (2 × 4) | 24.1 min | 10.1 GB |
| 4 × 8 | 32 | 1.77 s | 1.77 s | 16.2 min | 12.4 GB |
| 4 × 20 | 80 | 1.55 s | 1.52 s (20 × 4, 54 GB) | 14.3 min | 16.9 GB |
| 4 × 50 | 200 | 1.50 s | 1.42 s (50 × 4, 135 GB) | 13.9 min | 35.2 GB |
| 4 × 201 | 804 | 1.62 s | — | 14.9 min | 97.6 GB |

- Up to about 80 points in flight, adding them through `amp_chunk` matches adding
  frequencies to within 2%, at about 3× less GPU memory (~0.13 GB per point vs ~0.67 GB).
- At 200 it is 6% slower than the frequency route. With all 201 amplitudes in one call it is
  slower than at 50, which shows the drive-strength mixing penalty (pitfall 5).
- Compile time stays at 5–8 s whatever the `amp_chunk`.
- The outputs reproduce the reference: the 4 × 8 run is bit-identical to job 30067903 (a
  different node and day). The g-state fits agree to about 1e-5 in every run, because the
  batch layout is unchanged. That supports the batch-dependence diagnosis in pitfall 21.

**Where wall time goes** (30067903): startup ~0.8 min, setup 2.6 min (CPU only), batch loop
16.4 min (GPU ~94% busy), refit 0.2 min. That job also spent ~5.5 min outside Python
(startup + copy-out), but every later job spent only 5–16 s there, so it was a one-off (likely
slow NFS), not a systematic cost.

### Bifurcation readout, two-pass (dim 600, 1501 frequencies × 201 = 301,701 points)

Job 31564018 (B200, a1116u05n01, 4 × 20, `OMEGA_R_GHZ="6.5 9.5 1501"`,
`KEEP_FLOQUET_MODES=1`):

| Phase | Time | Notes |
|---|---|---|
| setup | 12.3 min (736 s) | root solve for 1501 frequencies, CPU (item 3 in §7 would remove it) |
| initial pass | 40.5 min | 6.4 s per 4-frequency batch (1.6 s/freq, same as single-pass 4 × 20); batch-1 compile +9 s; last batch of 5 recompiled (pitfall 9) |
| fit | 4.8 s | online QR, 100 freqs per chunk, from the h5 file |
| final pass | 39.2 min | 6.2 s per batch |
| total | 92.1 min | GPU peak 21.4 GB; host RSS peak 6.1 GB (but see pitfall 31) |

- The second solve doubles the GPU time. Storing all modes to avoid it is not an option
  (1.7 TB at 1501 freqs).
- 10 Jacobi retries (5 per pass), about 1 in 60k matrices, consistent with pitfall 3.
- Output 29 GB with both mode arrays.

---

## 6. Validation record

- **Package refactors:**
  - transmon regression bit-identical (`avg_excitation` ≤ 1.8e-15);
  - rotated-basis and frequency-dependent-H0 tests pass;
  - tiny bif_ro end-to-end run on CPU.
- **Online vs one-shot fit:** coefficients ~1e-11, overlaps ~1e-14.
- **GPU branch analysis vs the old host version** (snapshot comparison on CPU):
  - synthetic modes with 70/75 argmax clashes: ≤ 9e-16;
  - small transmon and small bif_ro full `run()`: every output ≤ 7e-15, quasienergies
    identical;
  - dim 600 timing on 2 CPU threads: 233 s → 33 s per 201 amplitudes.
- **bif_ro GPU runs:** see §5 and pitfall 21.
- **GPU model build + GPU fits** (job 30805508 vs 30425288, both 4 × 20):
  - quasienergies ≤ 1.8e-8;
  - all fits agree to ≤ 2e-7 relative; overlaps ≤ 1.5e-6;
  - 10 of 60.4M `avg_excitation` entries differ by > 1e-3. They are pairs of modes at
    near-exact crossings (quasienergy gap ~1e-7, close to the run-to-run noise of 2e-8).
    Each pair mixes differently, but the pair's total is conserved, and each difference
    lasts a single amplitude point, with no persistent branch swap.
  - Per-batch host time 0.5 → 0.3 s, refit 10.3 → 4.7 s, batch-1 compile +3 s, solve
    unchanged (6.2 s per batch).

## 6b. Two-pass bif_ro vs the original CPU pipeline

Reference: `../dust/bif_ro/out/` (2026-08-05; 1501 freqs, 6.5–9.5 GHz). It is
self-consistent: its saved `displaced_state_overlap` equals |<displaced(coeffs)|final
mode>| to 5e-12 (16 sampled freqs).

**Package regression:** default options give bit-identical coefficients, overlaps (both
functions) and exponent pairs to `HEAD`, one-shot and online. An explicit
`mask = ovlp > cutoff` gives exactly the overlap path; an arbitrary mask matches numpy lstsq
on the masked points to 6e-16.

**Tiny system** (transmon 5 × resonator 8, 6 freqs × 25 amps; old pipeline run in-process
with the old venv, new on CPU):

| | default tolerances | atol = rtol = 1e-10 (both) |
|---|---|---|
| mask | identical | identical |
| displaced-state overlaps | 6e-7 | 1e-10 |
| tracked / identified modes (norm of difference) | 1e-3 | 6e-6 |
| quasienergies | 3e-3 | 1e-6 |
| transmon / resonator excitation | 1e-2 | 3e-6 |
| coefficients (relative) | 14% | 3e-4 (only 6 freqs: poorly determined) |

**Each step at full scale, given the old inputs:** `transition_mask(old excitations)` is
exactly the old mask; the new fit on the old modes and mask reproduces the old coefficients
to 4e-11–2e-8 relative; poly terms and the 36 exponent pairs are bit-identical; bare states
agree to 2e-10.

**Full run** (job 31564018 vs the reference; `bif_ro/tests/compare_to_cpu.py`):

| | median | points > 1e-3 |
|---|---|---|
| overlaps, e states (\|1t,0r>, \|1t,1r>) | ~1e-10 | 6 and 11 of 301,701 |
| overlaps, g states (\|0t,0r>, \|0t,1r>) | ~5e-7 | 4381 and 4978 (~1.5%), max 0.29 |
| tracked modes, e states (in the fit mask) | 2e-8 | ~0 |
| tracked modes, g states (in the fit mask) | 1.3e-5 | 99th percentile 5e-3 |
| mask | | 3528 of 1.2M entries; 92 of 6004 cutoffs moved |

Decomposition of the overlap differences (pitfall-27 caveat on coefficients applies):

| refit inputs | coefficients vs old (relative, per state g0, e0, g1, e1) |
|---|---|
| old modes + old mask | 4e-11, 2e-8, 3e-11, 2e-9 (fit code reproduces) |
| old modes + new mask | 0.5%, 2e-8, 1.1%, 0.6% |
| new modes + old mask | 0.6%, 4%, 0.2%, 12% |
| new modes + new mask | 0.2%, 4%, 0.5%, 4% (= the run's fit_data to 5e-8) |

- Overlap difference due to the modes only, |<displaced(old coeffs)|new modes>| vs old:
  ~1250 points > 1e-3 per g state, max 0.29. These are single-amplitude-point near-crossings
  where solver noise changes how two modes mix.
- Due to the coefficients only: ~3500 points > 1e-3 per g state, max 0.029; none for the
  e states.

**Conclusion:** the two-pass logic reproduces the old code; the remaining differences come
from QuTiP's looser tolerance (pitfall 25) propagating through branch choices at
near-crossings and the jump mask (pitfall 26) into the sensitive g-state fits. Not done: a
full-scale tight-tolerance CPU rerun on a few frequencies, which would close the gap (needs
cluster time).

---

## 7. Open items

Runtime first (current focus):
1. **Overlap host work with the next batch's solve.** Dispatch the next solve before
   post-processing the current batch. This needs the NaN check in `compute_floquet_grid` to
   be deferred, and costs one extra batch of modes in GPU memory.
2. ~~Build the model on the GPU.~~ Done (§2, `bif_ro_model.py`).
3. ~~Reuse setup results.~~ Mostly moot: the setup now runs on the GPU and the duplicate
   diagonalization is gone (pitfall 33). Caching (ω_r, K, g) would still save the solve.
4. **Remove the `swapaxes` copy in `_compute_floquet_grid`** (about halves GPU memory per
   frequency).
5. **Profile one batch:** ODE vs Cayley + eigh. Try 10 × 8 and 5 × 16 to confirm the memory
   saving at ~80 points in flight. Compare H200 with B200.
6. **Copy-out time:** low priority. It was ~5 min once, but 5–16 s in every later job.
7. Fully GPU displaced-state fits (masks as 0/1 weights for fixed shapes), only if host time
   still matters after items 1–3.

Two-pass bif_ro (§2b, §6b):
8. **Commit** the §2b changes (all uncommitted).
9. **Optional tight-tolerance check:** rerun the old CPU code with atol = rtol = 1e-10 for a
   few frequencies and compare the tracked modes and the per-frequency mask with the GPU
   run. This would show directly that the full-scale differences are solver noise.
   Needs cluster time.
10. **Mask robustness** (pitfall 26): the jump rule can be triggered or not by solver noise at
    near-crossings. Possible fixes: ignore single-point excursions (require the jump to
    persist), or use a threshold with hysteresis. Changes results relative to the old code.
11. **Batch-size independence of the two-pass run** (pitfall 21): expected, not yet tested.
12b. ~~Rerun 6.5–12.5 GHz (3001 freqs).~~ Done: job 35072481 (H100, 4 × 20,
    `KEEP_FLOQUET_MODES=1`), 4 h 25 min: setup 86 s on the GPU (2924 of 3001 accepted from
    the analytic estimate, 74 more in round 1; 9.922/9.924/9.926 GHz NaN), initial pass
    131.6 min, fit 43 s, final pass 129.7 min; 11 Jacobi retries per pass; GPU peak
    21.5 GB; output 58 GB (`bif_ro_35072481.h5`). NaN only at the 3 failed frequencies.
    On the 1501 frequencies shared with v2 (6.5–9.5 GHz): mask identical, quasienergies
    ≤ 7e-9, tracked modes ≤ 6e-8, avg_excitation ≤ 1.5e-6 (99.9th percentiles); the
    overlaps differ because the fit spans the wider range. `sacct` MaxRSS 52.4 GB, i.e.
    at the 50G request (pitfall 31); in-process RSS peaked at 6.6 GB.
12. **The second solve doubles the GPU time.** Alternatives need the displaced states before
    the first solve finishes (e.g. a fit from a previous run), so probably not worth it.

Deferred:
- Displaced-state reproducibility for the g states (pitfall 21). The user has ideas for a
  fix. For bif_ro the two-pass method removes the batch dependence; the g-state fits stay
  sensitive (pitfalls 26 and 27).
- Wire the online fit and chunked overlaps into `ist_batched.py` (its refit OOMs).
- `Options(device="cpu")` on a GPU node is overridden, and `FloquetAnalysis`'s default
  `Options()` is evaluated at import.
