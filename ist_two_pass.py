"""IST Floquet simulation with both passes in one job.

Eigenvector signs from the diagonalization of the static Hamiltonian are arbitrary and
can differ between runs, so displaced-state coefficients are only meaningful in the run
that fitted them. Doing every step in one process keeps one basis throughout.

1. First pass, per batch of drive frequencies: solve the Floquet problem and do the Blais
   branch analysis. The modes of states_indices are then found in one of two ways
   (--first_pass), and kept on the node-local disk:
   - batch_fit: the batch-local displaced-state fit of FloquetAnalysis.run (as
     ist_batched.py). The mask for step 2 is the batch overlap above overlap_cutoff. This
     starts from overlaps with the bare states, so it fails where the modes are strongly
     dressed already at weak drive, as for drive frequencies below the qubit frequency.
   - branch: the modes on the Blais branches of state_indices, with the phase of each
     fixed against the mode at the previous amplitude (as bif_ro/bif_ro_floquet.py). The
     mask for step 2 is every point before the first jump in the mean excitation of the
     branch (see transition_mask). No overlap with the bare states is needed.
2. Fit the displaced states over all drive frequencies to those modes, with that mask.
3. Second pass, per batch: identify the modes by their overlap with the displaced states
   of that fit. No batch fit is involved, so the batches only manage memory.
4. Refit to the second-pass modes, and overlaps with the refitted displaced states. A
   mode with overlap above 1/sqrt(2) is the only one that can have it, so its label
   cannot change. Batches with any point at or below 1/sqrt(2) are identified again with
   the refitted states.

Steps 3 and 4 need all Floquet modes, not only the identified ones. If the node-local
disk has room (about 80 GB for 22001 x 251 points at hilbert_dim 30), they are stored in
the first pass. Otherwise they are solved again, which gives the same modes.
"""

import os

# Must be set before jax is imported.
# JAX would otherwise reserve 75% of GPU memory up front, which also costs several GB
# of host RAM.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import shutil
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import floquet as ft
from floquet.compute_floquet import compute_floquet_grid
from floquet.displaced_state import DisplacedState, DisplacedStateFit
from floquet.floquet import FloquetAnalysis
from floquet.utils.file_io import open_h5_for_writing, write_datasets

from ist_batched import frequency_grid, ist_operators

# Floquet modes are orthonormal, so at most one can have an overlap above this with a given
# displaced state.
UNIQUE_OVERLAP = 1 / np.sqrt(2)

# Rise in overlap above which a point counts as relabelled in step 4 (for the log only)
RELABEL_TOLERANCE = 1e-3

# Free disk space needed to store all Floquet modes, relative to their size
DISK_HEADROOM = 1.2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IST Floquet simulation, both passes")

    # physics
    p.add_argument("--zeta", type=float, required=True,
                   help="dimensionless impedance of the IST (=sqrt{8 E_C/(E_L - E_J)} at half flux)")
    p.add_argument("--alpha_tilde", type=float, required=True,
                    help="anharmonicity of the IST normalized by the qubit frequency (=sqrt{E_C/8}* E_J * (E_L - E_J)^{-3/2} )")
    p.add_argument("--flux", type=float, required=True,
                   help="flux bias")
    p.add_argument("--omega_0", type=float, default=1.0,
                   help="qubit frequency of the IST (=sqrt{8 (E_L - E_J) E_C} at half flux)")
    p.add_argument("--cutoff", type=int, required=True,
                   help="number of bosonic states to diagonalize the static Hamiltonian")
    p.add_argument("--hilbert_dim", type=int, required=True,
                   help="number of IST eigenstates to keep after diagonalization")
    p.add_argument("--state_indices", type=lambda s: [int(x) for x in s.split(",")],
                   required=False, default=[0,1],
                   help="indices of the Floquet modes to track")

    # drive frequency grid, as ratios of omega_0
    p.add_argument("--freq_ratio_start", type=float, required=True,
                   help="start of the omega_d/omega_0 interval")
    p.add_argument("--freq_ratio_end", type=float, required=True,
                   help="end of the omega_d/omega_0 interval")
    p.add_argument("--freq_ratio_num", type=int, required=True,
                   help="total number of omega_d/omega_0 points")
    p.add_argument("--freq_ratio_num_per_batch", type=int, required=True,
                   help="number of omega_d/omega_0 points per batch")

    # drive amplitude grid
    p.add_argument("--xi_sq_start", type=float, required=True,
                   help="start of the xi^2 interval")
    p.add_argument("--xi_sq_end", type=float, required=True,
                   help="end of the xi^2 interval")
    p.add_argument("--xi_sq_num", type=int, required=True,
                   help="number of xi^2 points")

    # Floquet analysis options
    p.add_argument("--fit_range_fraction", type=float, default=1.0,
                   help="fraction of the drive amplitudes to simultaneously fit the displaced state")
    p.add_argument("--fit_cutoff", type=int, default=4,
                   help="number of terms in the displaced state fit")
    p.add_argument("--overlap_cutoff", type=float, default=0.8,
                   help="cutoff for the overlap between the Floquet modes and the displaced states, to specify the modes included within the fits")
    p.add_argument("--max_steps", type=int, default=30_000,
                   help="max steps for the sesolve")
    p.add_argument("--fit_freq_chunk", type=int, default=1000,
                   help="number of drive frequencies per chunk for the online fits over the full range")
    p.add_argument("--fit_drop_outliers", type=int, default=1,
                   help="flag to leave out of the fits the points where a component of (mode - bare "
                        "state) exceeds 1 in magnitude. Set to 0 where the component of the bare state "
                        "itself changes sign, as for strongly dressed states")
    p.add_argument("--first_pass", choices=["batch_fit", "branch"], default="batch_fit",
                   help="how the first pass identifies the modes and masks the fit (see the module docstring)")
    p.add_argument("--diff_width", type=int, default=3,
                   help="branch first pass: amplitude steps over which a jump in the mean excitation is detected")
    p.add_argument("--excitation_change", type=float, default=1.2,
                   help="branch first pass: rise in the mean excitation over diff_width steps that counts as a jump")
    p.add_argument("--store_all_modes", choices=["auto", "1", "0"], default="auto",
                   help="store all Floquet modes in the first pass (1), solve them again for "
                        "the second pass (0), or store them if the work_dir disk has room (auto)")
    p.add_argument("--keep_floquet_modes", type=int, default=0,
                   help="flag to save the identified Floquet modes in the final file")

    # files
    p.add_argument("--work_dir", type=Path, required=True,
                   help="node-local directory for the temporary and final files")
    p.add_argument("--output_name", type=str, required=True,
                   help="name of the final output file")
    return p.parse_args()


def transition_mask(
    excitation: np.ndarray, diff_width: int = 3, excitation_change: float = 1.2
) -> np.ndarray:
    """Points before the first jump in the mean excitation of each branch.

    As bif_ro/bif_ro_floquet.py. A jump is where the excitation rises by more than
    excitation_change over diff_width amplitude steps. The mask excludes the start of the
    first jump and all amplitudes above it, as well as the last diff_width amplitudes,
    which have no difference.

    Parameters:
        excitation: Mean excitation of the tracked branches.
            Shape: `(num_omega_ds, num_amps, num_states)`.

    Returns:
        Points to fit. Shape: `(num_omega_ds, num_amps, num_states)`.
    """
    excitation_diff = excitation[:, diff_width:] - excitation[:, :-diff_width]
    above = excitation_diff > excitation_change
    any_transition = above.any(axis=1)
    first_transition = np.argmax(above, axis=1)
    amp_idx = np.arange(excitation_diff.shape[1])[None, :, None]
    before = ~(any_transition[:, None, :] & (amp_idx >= first_transition[:, None, :]))

    padding = np.zeros((before.shape[0], diff_width, before.shape[2]), dtype=bool)
    return np.concatenate([before, padding], axis=1)


def branch_first_pass(
    model: ft.Model,
    solution: tuple,
    state_indices: list,
    options: ft.Options,
    diff_width: int,
    excitation_change: float,
) -> dict:
    """Blais branch analysis of one batch, and the modes on the branches of state_indices.

    As BifurcationROAnalysis.initial_pass in bif_ro/bif_ro_floquet.py, in the H0 eigenbasis.

    Returns:
        quasienergies, avg_excitation: Ordered by branch, as FloquetAnalysis.run.
        tracked_modes: Modes on the branches of state_indices, with the phase of each fixed
            such that its overlap with the mode at the previous amplitude (the bare state at
            amplitude 0) is real and positive. Shape `(num_omega_ds, num_amps, num_states, n)`.
        mask: Points to fit, see transition_mask. Shape `(num_omega_ds, num_amps, num_states)`.
    """
    f_modes, f_energies = solution
    analysis = FloquetAnalysis(model, state_indices=state_indices, options=options)
    order, excitation = analysis.branch_order(f_modes)
    avg_excitation, quasienergies = analysis.sort_by_branch(order, f_energies, excitation)

    tracked = jnp.asarray(order[..., state_indices])
    modes = jnp.take_along_axis(f_modes, tracked[..., None], axis=2)

    # Parallel transport: the phases add up along the branch
    bare = jnp.eye(model.hilbert_dim, dtype=modes.dtype)[np.asarray(state_indices)]
    prev = jnp.concatenate(
        [jnp.broadcast_to(bare, (modes.shape[0], 1, *bare.shape)), modes[:, :-1]], axis=1
    )
    step_phases = jnp.angle(jnp.sum(prev.conj() * modes, axis=-1))
    modes = modes * jnp.exp(-1j * jnp.cumsum(step_phases, axis=1))[..., None]

    return {
        "quasienergies": quasienergies,
        "avg_excitation": avg_excitation,
        "tracked_modes": np.asarray(modes),
        "mask": transition_mask(
            avg_excitation[..., state_indices], diff_width, excitation_change
        ),
    }


def identify(
    f_modes: jnp.ndarray,
    displaced_state: DisplacedState,
    coefficients: np.ndarray,
    freq_slice: slice,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify the modes of one batch by their overlap with the displaced states.

    Parameters:
        f_modes: All Floquet modes of the batch, as from compute_floquet_grid.
            Shape `(num_omega_ds, num_amps, hilbert_dim, hilbert_dim)`.

    Returns:
        displaced_state_overlaps: Shape `(num_omega_ds, num_amps, num_states)`.
        floquet_modes: The identified modes, with phase such that the overlap is real and
            positive. Shape `(num_omega_ds, num_amps, num_states, hilbert_dim)`.
    """
    displaced = displaced_state.displaced_state(
        coefficients, omega_d_idxs=(freq_slice.start, freq_slice.stop)
    )

    # Assign each displaced state to a different mode, by the overlaps
    overlaps = np.asarray(jnp.einsum("wash,wath->wast", displaced.conj(), f_modes))
    f_idxs = FloquetAnalysis._linear_sum_assignment(np.abs(overlaps))
    assigned = np.take_along_axis(overlaps, f_idxs[..., None], axis=-1)[..., 0]

    picked = jnp.take_along_axis(f_modes, jnp.asarray(f_idxs)[..., None], axis=2)
    picked = picked * jnp.exp(-1j * jnp.angle(jnp.asarray(assigned)))[..., None]
    return np.abs(assigned), np.asarray(picked)


def main() -> None:
    args = parse_args()
    t_start = time.time()

    # split freq grid into batches
    freq_ratios, batch_slices = frequency_grid(args)
    num_batches = len(batch_slices)
    omega_d = freq_ratios * args.omega_0

    # get the xi^2 values, IST operators, and drive amplitudes
    xi_sq = np.linspace(args.xi_sq_start, args.xi_sq_end, args.xi_sq_num)
    H0, H1, ist_initdata = ist_operators(args)
    amps = ft.XiSqToAmp(H0, H1, args.state_indices, omega_d).amplitudes_for_omega_d(xi_sq)

    # size of the axes
    n_freq, n_amp = len(omega_d), len(xi_sq)
    n_states, hilbert_dim = len(args.state_indices), args.hilbert_dim
    n_freq_per_batch = args.freq_ratio_num_per_batch

    # Store all Floquet modes for the second pass, if there is room on the node
    args.work_dir.mkdir(parents=True, exist_ok=True)
    all_modes_bytes = n_freq * n_amp * hilbert_dim**2 * 16
    free_bytes = shutil.disk_usage(args.work_dir).free
    if args.store_all_modes == "auto":
        store_all_modes = free_bytes > DISK_HEADROOM * all_modes_bytes
    else:
        store_all_modes = args.store_all_modes == "1"

    print(
        f"IST: "
        f"zeta = {args.zeta} alpha_tilde={args.alpha_tilde}, flux={args.flux} \n"
        f"\t freq_ratios = {freq_ratios[0]:.3f}:{freq_ratios[-1]:.3f}:{n_freq} \n"
        f"\t   {num_batches} batches "
        f"(sizes: {sorted({sl.stop - sl.start for sl in batch_slices})}) \n"
        f"\t xi^2 values = {xi_sq[0]:.3f}:{xi_sq[-1]:.3f}:{n_amp} \n"
        f"\t overall {n_freq * n_amp:,} points\n"
        f"\t all Floquet modes: {all_modes_bytes / 1e9:.0f} GB, {free_bytes / 1e9:.0f} GB free "
        f"in {args.work_dir} -> "
        f"{'stored in the first pass' if store_all_modes else 'solved again in the second pass'}\n",
        flush=True,
    )

    # Floquet options. fit_freq_chunk makes the fits over all frequencies run online.
    options = ft.Options(
        fit_range_fraction=args.fit_range_fraction,
        fit_cutoff=args.fit_cutoff,
        overlap_cutoff=args.overlap_cutoff,
        max_steps=args.max_steps,
        save_floquet_modes=True,
        fit_freq_chunk=args.fit_freq_chunk,
        fit_drop_outliers=bool(args.fit_drop_outliers),
    )
    print(
        f"first pass: {args.first_pass}"
        + (f" (jump: excitation rise > {args.excitation_change} over {args.diff_width} "
           f"amplitude steps)" if args.first_pass == "branch" else "")
        + f", fit_drop_outliers = {bool(args.fit_drop_outliers)}\n",
        flush=True,
    )

    result_path = args.work_dir / args.output_name
    scratch_path = args.work_dir / "scratch.h5"

    # H5 datasets
    def new_dataset(format: str, dtype: str = "f8") -> dict:
        match format:
            case "overlaps" : shape = (n_freq, n_amp, n_states)
            case "scalars"  : shape = (n_freq, n_amp, hilbert_dim)
            case "states"   : shape = (n_freq, n_amp, n_states, hilbert_dim)
        return {"shape": shape, "dtype": dtype, "chunks": (n_freq_per_batch, *shape[1:])}

    result_datasets = {
        "quasienergies": new_dataset("scalars"),
        "avg_excitation": new_dataset("scalars"),
    }
    scratch_datasets = {
        # the points to fit in step 2: batch overlaps (batch_fit) or a mask (branch)
        "first_pass_overlaps" if args.first_pass == "batch_fit" else "first_pass_mask":
            new_dataset("overlaps", "f8" if args.first_pass == "batch_fit" else "bool"),
        "first_pass_modes": new_dataset("states", "c16"),
    }
    # the identified modes of the second pass, needed for the refit
    modes_datasets = result_datasets if args.keep_floquet_modes else scratch_datasets
    modes_datasets["floquet_modes"] = new_dataset("states", "c16")
    if store_all_modes:
        # one drive frequency per chunk: the chunk of a full batch would be too large
        scratch_datasets["all_floquet_modes"] = {
            "shape": (n_freq, n_amp, hilbert_dim, hilbert_dim),
            "dtype": "c16",
            "chunks": (1, n_amp, hilbert_dim, hilbert_dim),
        }

    # save the parameters
    static_params = {
        "zeta": args.zeta,
        "alpha_tilde": args.alpha_tilde,
        "flux": args.flux,
        "state_indices": args.state_indices,
        "num_batches": num_batches,
        "freqs_per_batch": n_freq_per_batch
    } | ist_initdata
    drive_params = {
        "freq_ratios": freq_ratios,
        "omega_d": omega_d,
        "xi_sq": xi_sq,
        "drive_amplitudes": amps,
    }

    with (
        open_h5_for_writing(result_path, empty_datasets=result_datasets) as result_file,
        open_h5_for_writing(scratch_path, empty_datasets=scratch_datasets) as scratch_file,
    ):
        modes = (result_file if args.keep_floquet_modes else scratch_file)["floquet_modes"]
        all_modes = scratch_file["all_floquet_modes"] if store_all_modes else None

        # save the params to the final results file
        write_datasets(result_file.create_group("drive_params"), drive_params)
        write_datasets(result_file.create_group("static_params"), static_params)
        write_datasets(
            result_file.create_group("args"),
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )

        def batch_model(sl: slice) -> ft.Model:
            return ft.Model(H0, H1, omega_d_values=omega_d[sl], drive_amplitudes=amps[:, sl])

        def all_batch_modes(sl: slice) -> jnp.ndarray:
            """All Floquet modes of a batch: stored, or solved again."""
            if store_all_modes:
                return jnp.asarray(all_modes[sl])
            return compute_floquet_grid(batch_model(sl), options=options)[0]

        # 1. First pass: solve, Blais branch analysis, and the modes of state_indices
        t_pass = time.time()
        for b, sl in enumerate(batch_slices):
            t_b = time.time()
            model = batch_model(sl)
            solution = compute_floquet_grid(model, options=options)
            if store_all_modes:
                all_modes[sl] = np.asarray(solution[0])
            if args.first_pass == "batch_fit":
                data = FloquetAnalysis(
                    model, state_indices=args.state_indices, options=options
                ).run(filepath=None, floquet_solution=solution)
                scratch_file["first_pass_overlaps"][sl] = data["displaced_state_overlaps"]
                scratch_file["first_pass_modes"][sl] = data["floquet_modes"]
            else:
                data = branch_first_pass(
                    model, solution, args.state_indices, options,
                    args.diff_width, args.excitation_change,
                )
                scratch_file["first_pass_mask"][sl] = data["mask"]
                scratch_file["first_pass_modes"][sl] = data["tracked_modes"]

            # quasienergies and avg_excitation go directly to the final result
            result_file["quasienergies"][sl] = data["quasienergies"]
            result_file["avg_excitation"][sl] = data["avg_excitation"]
            del data, model, solution

            print(
                f"first pass: batch {b + 1}/{num_batches} done in {time.time() - t_b:.1f} s "
                f"(compiled grid versions: {compute_floquet_grid._cache_size()})",
                flush=True,
            )
        print(f"first pass done in {(time.time() - t_pass) / 60:.1f} min\n", flush=True)

        # 2. Fit over all frequencies to the first-pass modes, with the first-pass mask
        t_fit = time.time()
        full_model = ft.Model(H0, H1, omega_d_values=omega_d, drive_amplitudes=amps)
        displaced_state = DisplacedStateFit(
            hilbert_dim=hilbert_dim, model=full_model,
            state_indices=args.state_indices, options=options,
        )
        if args.first_pass == "batch_fit":
            first_pass_coefficients = displaced_state.displaced_states_fit(
                scratch_file["first_pass_overlaps"], scratch_file["first_pass_modes"]
            )
        else:
            first_pass_mask = scratch_file["first_pass_mask"][()]
            print(
                "first-pass mask: fraction of points fitted per state "
                f"{np.round(first_pass_mask.mean(axis=(0, 1)), 3)}",
                flush=True,
            )
            first_pass_coefficients = displaced_state.displaced_states_fit(
                None, scratch_file["first_pass_modes"], mask=first_pass_mask
            )
            del first_pass_mask
        if not displaced_state.fit_ok.all():
            raise RuntimeError(f"full-range fit failed: fit_ok = {displaced_state.fit_ok}")
        print(f"full-range fit done in {time.time() - t_fit:.1f} s\n", flush=True)

        # 3. Second pass: identify the modes with that fit
        t_pass = time.time()
        overlaps = np.empty((n_freq, n_amp, n_states))
        for b, sl in enumerate(batch_slices):
            t_b = time.time()
            overlaps[sl], modes[sl] = identify(
                all_batch_modes(sl), displaced_state, first_pass_coefficients, sl
            )
            print(
                f"second pass: batch {b + 1}/{num_batches} done in {time.time() - t_b:.1f} s",
                flush=True,
            )
        print(f"second pass done in {(time.time() - t_pass) / 60:.1f} min\n", flush=True)

        # 4. Refit to the second-pass modes, and overlaps with the refitted states
        t_fit = time.time()
        mask = overlaps > args.overlap_cutoff
        coefficients = displaced_state.displaced_states_fit(None, modes, mask=mask)
        if not displaced_state.fit_ok.all():
            raise RuntimeError(f"refit failed: fit_ok = {displaced_state.fit_ok}")
        refit_overlaps = np.empty_like(overlaps)
        for sl in batch_slices:
            refit_overlaps[sl] = displaced_state.overlap_with_displaced_states(
                coefficients, modes, omega_d_idxs=(sl.start, sl.stop)
            )
        overlap_change = np.abs(refit_overlaps - overlaps)
        print(
            f"refit done in {time.time() - t_fit:.1f} s: change in overlaps rms "
            f"{np.sqrt(np.mean(overlap_change**2)):.1e}, max {overlap_change.max():.1e}",
            flush=True,
        )
        del overlaps, overlap_change, mask

        # ... and identify again with the refitted states, wherever a label could change
        recheck = [sl for sl in batch_slices if (refit_overlaps[sl] <= UNIQUE_OVERLAP).any()]
        num_relabelled = 0
        for b, sl in enumerate(recheck):
            t_b = time.time()
            new_overlaps, modes[sl] = identify(
                all_batch_modes(sl), displaced_state, coefficients, sl
            )
            relabelled = new_overlaps > refit_overlaps[sl] + RELABEL_TOLERANCE
            num_relabelled += int(relabelled.sum())
            refit_overlaps[sl] = new_overlaps
            print(
                f"recheck {b + 1}/{len(recheck)} (frequencies {sl.start}:{sl.stop}) done in "
                f"{time.time() - t_b:.1f} s: {int(relabelled.sum())} points relabelled",
                flush=True,
            )
        print(f"{num_relabelled} points relabelled in {len(recheck)} batches\n", flush=True)

        write_datasets(result_file, {
            "displaced_state_overlaps": refit_overlaps,
            "fit_data": coefficients,
            "fit_ok": displaced_state.fit_ok,
            "first_pass_fit_data": first_pass_coefficients,
        })
        write_datasets(result_file["args"], {
            "stored_all_modes": store_all_modes,
            "num_recheck_batches": len(recheck),
            "num_relabelled": num_relabelled,
        })

    scratch_path.unlink()
    print(f"finished in {(time.time() - t_start) / 60:.1f} min -> {result_path}", flush=True)


if __name__ == "__main__":
    main()
