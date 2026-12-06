"""Two-pass Floquet analysis for the bifurcation readout, as in the original (CPU) bif_ro
pipeline.

1. Initial pass (per batch of drive frequencies): solve the Floquet problem and follow
   the branches up in amplitude (Blais branch analysis). The tracked modes are parallel
   transported along their branch, so their phase is smooth in amplitude.
2. Fit (all drive frequencies): mask out every point at and above a jump in the transmon
   mean excitation of the tracked branch, and fit the displaced states to the remaining
   tracked modes.
3. Final pass (per batch): solve the Floquet problem again, and identify the modes by
   their overlap with the fitted displaced states.

The fit is done in the product basis |i_t, j_r>, not in the dressed basis of each drive
frequency that the simulation runs in. The dressed basis changes with omega_d, so a
polynomial in omega_d is a different ansatz in the two bases.
"""

from __future__ import annotations

import time
from typing import Callable

import h5py
import jax.numpy as jnp
import numpy as np

from floquet.compute_floquet import compute_floquet_grid
from floquet.displaced_state import DisplacedStateFit
from floquet.floquet import FloquetAnalysis
from floquet.model import Model
from floquet.options import Options

from bif_ro_model import BifurcationROModel, BifurcationROSystem


def transition_mask(
    transmon_excitation: np.ndarray, diff_width: int = 3, excitation_change: float = 1.2
) -> np.ndarray:
    """Points before the first jump in the transmon mean excitation of each branch.

    A jump is where the excitation rises by more than excitation_change over diff_width
    amplitude steps. The mask excludes the start of the first jump and all amplitudes
    above it, as well as the last diff_width amplitudes, which have no difference.

    Parameters:
        transmon_excitation: Transmon mean excitation of the tracked branches.
            Shape: `(num_omega_ds, num_amps, num_states)`.

    Returns:
        Points to fit. Shape: `(num_omega_ds, num_amps, num_states)`.
    """
    excitation_diff = (
        transmon_excitation[:, diff_width:] - transmon_excitation[:, :-diff_width]
    )
    above = excitation_diff > excitation_change
    any_transition = above.any(axis=1)
    first_transition = np.argmax(above, axis=1)
    amp_idx = np.arange(excitation_diff.shape[1])[None, :, None]
    before = ~(any_transition[:, None, :] & (amp_idx >= first_transition[:, None, :]))

    padding = np.zeros((before.shape[0], diff_width, before.shape[2]), dtype=bool)
    return np.concatenate([before, padding], axis=1)


class BifurcationROAnalysis:
    """Two-pass Floquet analysis of a BifurcationROSystem, in batches of drive frequencies.

    Parameters:
        system: The system, for all drive frequencies.
        state_indices: Product-state indices of the tracked states.
        options: Options. fit_include_max_amp_order=True and fit_drop_outliers=False
            reproduce the original fit.
        diff_width, excitation_change: Jump detection, see transition_mask.
    """

    def __init__(
        self,
        system: BifurcationROSystem,
        state_indices: list,
        options: Options,
        diff_width: int = 3,
        excitation_change: float = 1.2,
    ):
        self.system = system
        self.state_indices = list(state_indices)
        self.options = options
        self.diff_width = diff_width
        self.excitation_change = excitation_change
        self.hilbert_dim = system.hilbert_dim[-1]

    def initial_pass(self, model: BifurcationROModel) -> dict:
        """Floquet solve and branch analysis for one batch of drive frequencies.

        Returns:
            quasienergies, avg_excitation: Ordered by branch, as FloquetAnalysis.run.
            tracked_modes: Modes on the branches of state_indices, parallel transported
                and in the product basis. Shape `(num_omega_ds, num_amps, num_states, n)`.
            bare_states: The undriven states of state_indices in the product basis.
                Shape `(num_omega_ds, num_states, n)`.
            mask: Points to fit, see transition_mask.
                Shape `(num_omega_ds, num_amps, num_states)`.
        """
        f_modes, f_energies = compute_floquet_grid(model, options=self.options)
        analysis = FloquetAnalysis(model, state_indices=self.state_indices, options=self.options)
        order, excitation = analysis.branch_order(f_modes)
        avg_excitation, quasienergies = analysis.sort_by_branch(order, f_energies, excitation)

        # Modes on the tracked branches, in the dressed basis
        tracked = jnp.asarray(order[..., self.state_indices])
        modes = jnp.take_along_axis(f_modes, tracked[..., None], axis=2)

        # Parallel transport: fix the phase of each mode such that its overlap with the
        # mode at the previous amplitude (the bare state for amplitude 0) is real and
        # positive. The phases add up along the branch.
        state_idxs = np.asarray(self.state_indices)
        bare = jnp.eye(self.hilbert_dim, dtype=modes.dtype)[state_idxs]
        prev = jnp.concatenate(
            [jnp.broadcast_to(bare, (modes.shape[0], 1, *bare.shape)), modes[:, :-1]], axis=1
        )
        step_phases = jnp.angle(jnp.sum(prev.conj() * modes, axis=-1))
        modes = modes * jnp.exp(-1j * jnp.cumsum(step_phases, axis=1))[..., None]

        # To the product basis: psi = evecs @ c
        evecs = model.H0_evecs
        tracked_modes = jnp.einsum("whk,wask->wash", evecs, modes)
        bare_states = jnp.swapaxes(evecs[:, :, state_idxs], -1, -2)

        transmon_excitation = avg_excitation[:, :, 0, self.state_indices]
        return {
            "quasienergies": quasienergies,
            "avg_excitation": avg_excitation,
            "tracked_modes": np.asarray(tracked_modes),
            "bare_states": np.asarray(bare_states),
            "mask": transition_mask(
                transmon_excitation, self.diff_width, self.excitation_change
            ),
        }

    def fit(
        self, tracked_modes: np.ndarray, mask: np.ndarray, bare_states: np.ndarray
    ) -> tuple[DisplacedStateFit, np.ndarray]:
        """Fit the displaced states over all drive frequencies, in the product basis.

        tracked_modes and mask can be h5py Datasets: with options.fit_freq_chunk, the fit
        reads one chunk of drive frequencies at a time.
        """
        # The fit only needs the drive grid; the bare states are given explicitly
        n = self.hilbert_dim
        grid = Model(
            np.zeros((n, n)), np.zeros((n, n)),
            omega_d_values=self.system.omega_d_values,
            drive_amplitudes=self.system.drive_amplitudes,
        )
        displaced_state = DisplacedStateFit(
            hilbert_dim=n, model=grid, state_indices=self.state_indices,
            options=self.options, bare_states=bare_states,
        )
        coeffs = displaced_state.displaced_states_fit(None, tracked_modes, mask=mask)
        return displaced_state, coeffs

    def final_pass(
        self,
        model: BifurcationROModel,
        displaced_state: DisplacedStateFit,
        coeffs: np.ndarray,
        freq_slice: slice,
    ) -> dict:
        """Floquet solve for one batch, identifying the modes by the displaced states.

        Returns:
            displaced_state_overlaps: Shape `(num_omega_ds, num_amps, num_states)`.
            floquet_modes: The identified modes in the product basis, with phase such
                that the overlap is real and positive.
                Shape `(num_omega_ds, num_amps, num_states, n)`.
        """
        f_modes, _ = compute_floquet_grid(model, options=self.options)

        # Displaced states in the product basis, then in the dressed basis: c = evecs^dag @ psi
        evecs = model.H0_evecs
        displaced = displaced_state.displaced_state(
            coeffs, omega_d_idxs=(freq_slice.start, freq_slice.stop)
        )
        displaced = jnp.einsum("whk,wash->wask", evecs.conj(), displaced)

        # Assign each displaced state to a different mode, by the overlaps
        overlaps = np.asarray(jnp.einsum("wask,watk->wast", displaced.conj(), f_modes))
        f_idxs = FloquetAnalysis._linear_sum_assignment(np.abs(overlaps))
        assigned = np.take_along_axis(overlaps, f_idxs[..., None], axis=-1)[..., 0]

        picked = jnp.take_along_axis(f_modes, jnp.asarray(f_idxs)[..., None], axis=2)
        picked = picked * jnp.exp(-1j * jnp.angle(jnp.asarray(assigned)))[..., None]
        return {
            "displaced_state_overlaps": np.abs(assigned),
            "floquet_modes": np.asarray(jnp.einsum("whk,wask->wash", evecs, picked)),
        }

    def run(
        self,
        batch_slices: list[slice],
        result_file: h5py.File,
        modes_file: h5py.File,
        report: Callable[[], str] = lambda: "",
    ) -> None:
        """Run both passes and the fit over all batches.

        result_file needs the datasets quasienergies, avg_excitation, mask and
        displaced_state_overlaps; modes_file needs floquet_modes_initial and, optionally,
        floquet_modes_final. Both cover all drive frequencies. The fit results
        (fit_data, fit_ok, exponent_pairs, bare_states) are added to result_file.

        Frequencies where the bare-parameter solve failed (system.param_solve_ok) are
        run with placeholder parameters, so every batch keeps its shape, but they are
        left out of the fit (mask False), and at the end all their outputs are set to
        NaN (the HDF5 equivalent of None).
        """
        num_batches = len(batch_slices)
        failed = ~np.asarray(self.system.param_solve_ok)
        bare_states = np.empty(
            (len(self.system.omega_d_values), len(self.state_indices), self.hilbert_dim),
            dtype=complex,
        )

        t_pass = time.time()
        for b, sl in enumerate(batch_slices):
            t_b = time.time()
            data = self.initial_pass(self.system.model(sl))
            result_file["quasienergies"][sl] = data["quasienergies"]
            result_file["avg_excitation"][sl] = data["avg_excitation"]
            result_file["mask"][sl] = data["mask"] & ~failed[sl, None, None]
            modes_file["floquet_modes_initial"][sl] = data["tracked_modes"]
            bare_states[sl] = data["bare_states"]
            del data
            print(
                f"initial pass: batch {b + 1}/{num_batches} done in {time.time() - t_b:.1f} s "
                f"(compiled grid versions: {compute_floquet_grid._cache_size()}) | {report()}",
                flush=True,
            )
        print(f"initial pass done in {(time.time() - t_pass) / 60:.1f} min\n", flush=True)

        # pass the h5py datasets, so the online fit only reads one chunk at a time
        t_fit = time.time()
        displaced_state, coeffs = self.fit(
            modes_file["floquet_modes_initial"], result_file["mask"], bare_states
        )
        for key, val in {
            "fit_data": coeffs,
            "fit_ok": displaced_state.fit_ok,
            "exponent_pairs": displaced_state.exponent_pairs,
            "bare_states": np.where(failed[:, None, None], np.nan, bare_states),
        }.items():
            result_file.create_dataset(key, data=val)
        print(
            f"fit done in {time.time() - t_fit:.1f} s (fit_ok = {displaced_state.fit_ok}) "
            f"| {report()}\n", flush=True,
        )

        t_pass = time.time()
        keep_final = "floquet_modes_final" in modes_file
        for b, sl in enumerate(batch_slices):
            t_b = time.time()
            data = self.final_pass(self.system.model(sl), displaced_state, coeffs, sl)
            result_file["displaced_state_overlaps"][sl] = data["displaced_state_overlaps"]
            if keep_final:
                modes_file["floquet_modes_final"][sl] = data["floquet_modes"]
            del data
            print(
                f"final pass: batch {b + 1}/{num_batches} done in {time.time() - t_b:.1f} s "
                f"| {report()}",
                flush=True,
            )
        print(f"final pass done in {(time.time() - t_pass) / 60:.1f} min\n", flush=True)

        # The placeholder results of failed frequencies are meaningless
        if failed.any():
            for name in ["quasienergies", "avg_excitation", "displaced_state_overlaps"]:
                for w in np.nonzero(failed)[0]:
                    result_file[name][w] = np.nan
            for name in ["floquet_modes_initial", "floquet_modes_final"]:
                if name in modes_file:
                    for w in np.nonzero(failed)[0]:
                        modes_file[name][w] = np.nan
            print(f"set the outputs of {np.count_nonzero(failed)} frequencies with a failed "
                  f"parameter solve to NaN", flush=True)
