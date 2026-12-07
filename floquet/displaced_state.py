from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator

import numpy as np

from .model import Model
from .options import Options


class DisplacedState:
    """Class providing methods for computing displaced states.

    Parameters:
        hilbert_dim: Hilbert space dimension
        model: Model including the Hamiltonian, drive amplitudes, frequencies,
            state indices
        state_indices: States of interest
        options: Options used
    """

    def __init__(
        self, hilbert_dim: int, model: Model, state_indices: list, options: Options
    ):
        self.hilbert_dim = hilbert_dim
        self.model = model
        self.state_indices = state_indices
        self.options = options
        self.exponent_pairs = self._create_exponent_pairs()

        omega_ds = model.omega_d_values
        omega_d_mid = 0.5 * (omega_ds.max() + omega_ds.min())
        omega_d_half_range = 0.5 * (omega_ds.max() - omega_ds.min())
        amp_scale = np.abs(model.drive_amplitudes).max()

        self.omega_d_scaled = (omega_ds - omega_d_mid) / omega_d_half_range
        self.amp_scaled = self.model.drive_amplitudes.T / amp_scale
        self.poly_terms = self._create_poly_terms()

    def overlap_with_bare_states(
        self,
        coefficients: np.ndarray,
        floquet_modes: np.ndarray,
        omega_d_idxs: tuple[int, int] = (0, None),
        amp_idx_0: int = 0,
    ) -> np.ndarray:
        """Calculate overlap of floquet modes with 'bare' states.

        'Bare' here is defined loosely. For the first range of amplitudes, the bare
        states are truly the bare states (all zero coefficients). For later ranges, we
        define the bare state as the state obtained from the fit from previous range,
        with amplitude evaluated at the lower edge of amplitudes for the new region.
        This is, in a sense, the most natural choice, since it is most analogous to what
        is done in the first window when the overlap is computed against bare
        eigenstates (that obviously don't have amplitude dependence). Moreover, the fit
        coefficients for the previous window by definition were obtained in a window
        that does not include the one we are currently investigating. Asking for the
        state with amplitude values outside of the fit window should be done at your
        own peril.

        Parameters:
            coefficients: coefficients that specify the bare state that we calculate
                overlaps of Floquet modes against.
                Shape: `(num_states, hilbert_dim, num_fit_terms)`.
            floquet_modes: Floquet modes to be compared to the bare states given by
                coefficients. The -2 dimension here indexes the modes and the
                -1 dimension indexes the hilbert space.
                Shape: `(num_omega_d, num_amps, hilbert_dim, hilbert_dim)`.
            omega_d_idxs: Indices specifying the lower and upper bound of the drive
                frequency range. Selects all `self.model.omega_d_values` by default.
            amp_idx_0: Index specifying the lower bound of the amplitude range.
                0 by default, i.e. selects the undriven states.

        Returns:
            Overlaps between the floquet modes and the bare states for the
                corresponding drive frequencies and the amplitude value at the lower
                edge of the amplitude range, specified by amp_idx_0.
                Shape: `(num_omega_d, num_amps, num_states)`.
        """
        floquet_modes = floquet_modes[omega_d_idxs[0] : omega_d_idxs[1], ...]
        displaced_states = self.displaced_state(
            coefficients, omega_d_idxs, [amp_idx_0, amp_idx_0 + 1]
        )[:, 0, ...]

        return np.abs(
            np.einsum("wsh,wash->was", np.conj(displaced_states), floquet_modes)
        )

    def overlap_with_displaced_states(
        self,
        coefficients: np.ndarray,
        floquet_modes: np.ndarray,
        omega_d_idxs: tuple[int, int] = (0, None),
        amp_idxs: tuple[int, int] = (0, None),
    ) -> np.ndarray:
        """Calculate overlap of floquet modes with 'ideal' displaced states.

        This is done here for a specific amplitude range.

        Parameters:
            coefficients: coefficients that specify the displaced state that we
                calculate overlaps of Floquet modes against.
                Shape: `(num_states, hilbert_dim, num_fit_terms)`.
            floquet_modes: Floquet modes to be compared to the bare states given by
                coefficients.
                Shape: `(num_omega_ds, num_amps, num_states, hilbert_dim)`.
            omega_d_idxs: Indices specifying the lower and upper bound of the drive
                frequency range. Selects all `self.model.omega_d_values` by default.
            amp_idxs: Indices specifying the lower and upper bound of the amplitude
                range. Selects all self.model.drive_amplitudes by default.

        Returns:
            Overlaps between the floquet mode and the corresponding displaced state,
                for each drive frequency and drive amplitude.
                Shape: `(num_omega_ds, num_amps, num_states)`.
        """
        floquet_modes = floquet_modes[
            omega_d_idxs[0] : omega_d_idxs[1], amp_idxs[0] : amp_idxs[1], :, :
        ]
        displaced_states = self.displaced_state(coefficients, omega_d_idxs, amp_idxs)
        return np.abs(
            np.einsum("wash,wash->was", np.conj(displaced_states), floquet_modes)
        )

    def displaced_state(
        self,
        coefficients: np.ndarray,
        omega_d_idxs: tuple[int, int] = (0, None),
        amp_idxs: tuple[int, int] = (0, None),
    ) -> np.ndarray:
        r"""Construct the ideal displaced state.

        The displaced state is given by a low-order expansion around the corresponding
        bare state. For a drive frequency $\omega_d$ and drive amplitude $\Omega_d$,
        the displaced state is given by,
        $$
        \left| \tilde{n} (\omega_d, \Omega_d) \right> = \left| n \right>
        + \sum_l \sum_{k_0, k_1} c_{n, l, k_0, k_1}
        \omega_d^{k_0} \Omega_d^{k_1} \left| l \right>
        $$
        where the coefficients $c_{n, l, k_0, k_1}$ are provided in the `coefficients`
        argument. The constant term (i.e. $k_0 = k_1 = 0$) is excluded from the fit.
        Note, that the $(k_0, k_1)$ pairs are stacked, and provided by
        `self.exponent_pairs`.

        Parameters:
            coefficients: Coefficients to expand the displaced state in terms of the
                undriven states. Shape: `(num_states, hilbert_dim, num_fit_terms)`.
            omega_d_idxs: Indices specifying the lower and upper bound of the drive
                frequency range. Selects all `self.model.omega_d_values` by default.
            amp_idxs: Indices specifying the lower and upper bound of the amplitude
                range. Selects all self.model.drive_amplitudes by default. Selects
                all self.model.drive_amplitudes by default.

        Returns:
            The displaced state(s) for the specified range of drive frequencies and
                drive amplitudes. Shape: `(num_omega_ds, num_amps, num_states,
                hilbert_dim)`.
                Careful, that the num_states index is the array index, not the state
                index! For example, if state_indices = [0, 2], then result[0, ...] is
                the displaced state for state index 0, and result[1, ...] is the
                displaced state for state index 2.
        """
        # Tensor of polynomial terms omega^{k_0} * amp^{k_1}.
        # Shape: (num_omega_ds, num_amps, num_fit_terms)
        _poly_terms = self.poly_terms[
            omega_d_idxs[0] : omega_d_idxs[1], amp_idxs[0] : amp_idxs[1], :
        ]

        # Compute the perturbation, based on the given coefficients.
        result = np.einsum("wat,sht->wash", _poly_terms, coefficients)

        # Add the perturbation to the bare state. Bare states are defined by the model.
        # Get only the states corresponding to state_indices, and tile them for all
        # omega_ds and amps.
        result += np.tile(
            self.model.bare_state_array()[None, None, self.state_indices, :],
            (*result.shape[:2], 1, 1),
        )

        # Normalize
        result /= np.linalg.norm(result, axis=-1, keepdims=True)

        return result

    def _create_poly_terms(self) -> np.ndarray:
        r"""Compute a tensor of polynomial terms $\omega_d^{k_0} * \Omega_d^{k_1}$.
        Importantly the omega_d and amplitude values are scaled to the range [-1, 1].
        """
        omega_power = self.omega_d_scaled[:, None, None] ** self.exponent_pairs[0][None, None, :]
        amp_power   = self.amp_scaled[:, :, None] ** self.exponent_pairs[1][None, None, :]
        return omega_power * amp_power

    def _create_exponent_pairs(self) -> np.ndarray:
        """Create dictionary of terms in polynomial that we fit.

        We truncate the fit if e.g. there is only a single frequency value to scan over
        but the fit is nominally set to order four. We additionally eliminate the
        constant term that should always be either zero or one.
        """
        cutoff_omega_d = min(len(self.model.omega_d_values), self.options.fit_cutoff)
        cutoff_amp = min(len(self.model.drive_amplitudes), self.options.fit_cutoff)
        # Generate all combinations of indices.
        # Remove amplitude-independent terms (i.e. when the exponent for the amp == 0).
        # This is enforced by the fact the states have to agree at zero drive strength.
        idx_exp_map = np.stack(
            np.meshgrid(
                np.arange(cutoff_omega_d), np.arange(1, cutoff_amp), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 2)

        # Only keep terms where the sum of the exponents is less than the cutoff
        idx_exp_map = idx_exp_map[
            np.sum(idx_exp_map, axis=-1) <= self.options.fit_cutoff
        ]

        # Sort. Introduce a fudge factor to ensure that the sorting is stable
        # Only keep terms where the sum of the exponents is less than the cutoff
        weighted_vals = 1.01 * idx_exp_map[:, 0] + idx_exp_map[:, 1]
        sorted_idxs = np.argsort(weighted_vals)
        return idx_exp_map[sorted_idxs].T


class DisplacedStateFit(DisplacedState):
    """Methods for fitting an ideal displaced state to calculated Floquet modes."""

    def displaced_states_fit(
        self,
        ovlp_with_bare_states: np.ndarray,
        floquet_modes: np.ndarray,
        omega_d_idxs: tuple[int, int] = (0, None),
        amp_idxs: tuple[int, int] = (0, None),
    ) -> np.ndarray:
        """Perform a fit for the indicated range, ignoring specified modes.

        We loop over all states in state_indices and perform the fit for a given
        amplitude range. We ignore floquet modes (not included in the fit) where
        the corresponding value in ovlp_with_bare_states is below the threshold
        specified in options.

        Allows the coefficients to be fit in chunks of drive frequencies, to avoid
        holding all floquet modes in memory at once. The chunk size is given by 
        options.fit_omega_d_chunk_size. If it is None, all frequencies are fit at 
        once.

        Parameters:
            ovlp_with_bare_states: Overlap with bare states.
                Shape: `(num_omega_ds, num_amps, num_states)`.
            floquet_modes: Floquet modes.
                Shape: `(num_omega_ds, num_amps, num_states, hilbert_dim)`.
                Both arrays can also be h5py Datasets, in which case only one chunk
                is held in memory at a time.
            omega_d_idxs: Indices specifying the lower and upper bound of the drive
                frequency range. Selects all `self.model.omega_d_values` by default.
            amp_idxs: Indices specifying the lower and upper bound of the amplitude
                range. Selects all self.model.drive_amplitudes by default.

        Returns:
            Optimized fit coefficients.
                Shape: `(num_states, hilbert_dim, num_fit_terms)`.
        """

        coeffs = np.zeros(
            (len(self.state_indices), self.hilbert_dim, self.exponent_pairs.shape[-1]),
            dtype=complex,
        )

        # fit_ok indicates if the fits were successful
        self.fit_ok = np.ones(len(self.state_indices), dtype=bool)

        # Fit each state separately, since their masks may differ
        for arr_idx, state_idx in enumerate(self.state_indices):
            coeffs[arr_idx], self.fit_ok[arr_idx] = self._fit_for_state_idx(
                chunks=self._read_chunks(
                    ovlp_with_bare_states, floquet_modes, arr_idx, omega_d_idxs, amp_idxs
                ),
                state_index=state_idx,
            )

        # TODO: return mask, other fit data
        return coeffs

    def _read_chunks(
        self,
        ovlp_with_bare_states: np.ndarray,
        floquet_modes: np.ndarray,
        arr_idx: int,
        omega_d_idxs: tuple[int, int],
        amp_idxs: tuple[int, int],
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield the poly terms, floquet modes and overlaps of one state, one chunk of
        options.fit_omega_d_chunk_size drive frequencies at a time (all at once if
        None). If the arrays are h5py Datasets, only the current chunk is read.
        """
        start, stop, _ = slice(*omega_d_idxs).indices(len(self.model.omega_d_values))
        chunk_size = self.options.fit_omega_d_chunk_size or stop - start
        amps = slice(*amp_idxs)
        for chunk_start in range(start, stop, chunk_size):
            omega_ds = slice(chunk_start, min(chunk_start + chunk_size, stop))
            yield (
                self.poly_terms[omega_ds, amps],
                np.asarray(floquet_modes[omega_ds, amps, arr_idx]),
                np.asarray(ovlp_with_bare_states[omega_ds, amps, arr_idx]),
            )

    def _fit_for_state_idx(
        self,
        chunks: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
        state_index: int,
    ) -> tuple[np.ndarray, bool]:
        """The displaced state fit is a least-squares problem, which can be solved 
        using QR decomposition of poly_terms. Here, we keep a running QR 
        factorization, and solve the least-squares problem at the end."""

        num_fit_terms = self.exponent_pairs.shape[-1]

        # Bare state for the given state index (so we can fit the deviation)
        bare_state = self.model.bare_state_array()[state_index, :]

        # Accumulated R factor and Q^dagger @ states of the running QR factorization
        r_matrix = np.zeros((0, num_fit_terms))
        q_dagger_times_states = np.zeros((0, self.hilbert_dim), dtype=complex)
        num_unmasked, num_outliers = 0, 0

        for poly, states, ovlps in chunks:
            # Only fit modes that we think haven't run into a transition.
            # Also flatten the frequency and amplitude dimensions
            unmasked = (ovlps > self.options.overlap_cutoff).ravel()
            poly = poly.reshape(-1, num_fit_terms)[unmasked]
            states = states.reshape(-1, self.hilbert_dim)[unmasked]

            # Fit the deviation from the bare state, ignoring any that are too large
            states -= bare_state[None, :]
            outliers = np.any(np.abs(states) > 1, axis=-1)
            poly, states = poly[~outliers], states[~outliers]
            num_unmasked += unmasked.sum()
            num_outliers += outliers.sum()

            # Update the running QR factorization
            q, r_matrix = np.linalg.qr(np.vstack([r_matrix, poly]))
            q_dagger_times_states = q.conj().T @ np.vstack(
                [q_dagger_times_states, states]
            )

        if num_outliers:
            warnings.warn(
                f"Discarding {num_outliers} of {num_unmasked} outlier points "
                f"from the fit for state {state_index}.", stacklevel=3,
            )
        if num_unmasked - num_outliers < num_fit_terms:
            warnings.warn(
                "Not enough data points to fit. Returning zeros for the fit",
                stacklevel=3,
            )
            return np.zeros((self.hilbert_dim, num_fit_terms), dtype=complex), False

        # Simple linear fit: q_dagger_times_states = r_matrix @ coefficients.T
        try:
            popt = np.linalg.lstsq(r_matrix, q_dagger_times_states)[0].T
            fit_ok = True

        except np.linalg.LinAlgError:
            warnings.warn("Fit failed. Returning zeros for the fit", stacklevel=3)
            popt = np.zeros((self.hilbert_dim, num_fit_terms), dtype=complex)
            fit_ok = False

        return popt, fit_ok
