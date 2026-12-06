from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np

from .model import Model
from .options import Options


class DisplacedState:
    """Class providing methods for computing displaced states.

    The computations run on the device (jax.numpy). The inputs can be numpy arrays, jax
    arrays or h5py Datasets; the overlaps and fit coefficients are returned as numpy arrays.

    Parameters:
        hilbert_dim: Hilbert space dimension
        model: Model including the Hamiltonian, drive amplitudes, frequencies,
            state indices
        state_indices: States of interest
        options: Options used
        bare_states: Bare states of state_indices for each drive frequency, if they are
            not the basis states model.bare_state_array()[state_indices]. For instance
            to fit in a basis that does not depend on the drive frequency. The Floquet
            modes passed to the methods below must then be in the same basis.
            Shape: `(num_omega_d, num_states, hilbert_dim)`.
    """

    def __init__(
        self,
        hilbert_dim: int,
        model: Model,
        state_indices: list,
        options: Options,
        bare_states: np.ndarray | None = None,
    ):
        self.hilbert_dim = hilbert_dim
        self.model = model
        self.state_indices = state_indices
        self.options = options
        if bare_states is not None:
            assert bare_states.shape == (
                len(model.omega_d_values), len(state_indices), hilbert_dim
            )
            bare_states = jnp.asarray(bare_states)
        self.bare_states = bare_states
        self.exponent_pairs = self._create_exponent_pairs()

        omega_ds = model.omega_d_values
        omega_d_mid = 0.5 * (omega_ds.max() + omega_ds.min())
        omega_d_half_range = 0.5 * (omega_ds.max() - omega_ds.min())
        amp_scale = np.abs(model.drive_amplitudes).max()

        self.omega_d_scaled = (omega_ds - omega_d_mid) / omega_d_half_range
        self.amp_scaled = self.model.drive_amplitudes.T / amp_scale
        self.poly_terms = jnp.asarray(self._create_poly_terms())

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
        floquet_modes = jnp.asarray(floquet_modes[omega_d_idxs[0] : omega_d_idxs[1], ...])
        displaced_states = self.displaced_state(
            coefficients, omega_d_idxs, [amp_idx_0, amp_idx_0 + 1]
        )[:, 0, ...]

        return np.asarray(jnp.abs(
            jnp.einsum("wsh,wash->was", jnp.conj(displaced_states), floquet_modes)
        ))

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
        floquet_modes = jnp.asarray(floquet_modes[
            omega_d_idxs[0] : omega_d_idxs[1], amp_idxs[0] : amp_idxs[1], :, :
        ])
        displaced_states = self.displaced_state(coefficients, omega_d_idxs, amp_idxs)
        return np.asarray(jnp.abs(
            jnp.einsum("wash,wash->was", jnp.conj(displaced_states), floquet_modes)
        ))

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
        result = jnp.einsum("wat,sht->wash", _poly_terms, jnp.asarray(coefficients))

        # Add the perturbation to the bare state, broadcast over all amps (and omega_ds,
        # if the bare states do not depend on omega_d).
        result = result + self._bare_states(omega_d_idxs)[..., None, :, :]

        # Normalize
        return result / jnp.linalg.norm(result, axis=-1, keepdims=True)

    def _bare_states(self, omega_d_idxs: tuple[int, int] = (0, None)) -> jnp.ndarray:
        """Bare states of state_indices in the drive frequency range omega_d_idxs.

        Shape: `(num_omega_ds, num_states, hilbert_dim)`, or `(num_states, hilbert_dim)`
        if they are the basis states for all drive frequencies.
        """
        if self.bare_states is None:
            return jnp.asarray(self.model.bare_state_array()[self.state_indices, :])
        return self.bare_states[omega_d_idxs[0] : omega_d_idxs[1]]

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

        The amplitude exponents run from 1 to cutoff_amp - 1, or to cutoff_amp if
        options.fit_include_max_amp_order.
        """
        cutoff_omega_d = min(len(self.model.omega_d_values), self.options.fit_cutoff)
        cutoff_amp = min(len(self.model.drive_amplitudes), self.options.fit_cutoff)
        max_amp_exponent = cutoff_amp if self.options.fit_include_max_amp_order else cutoff_amp - 1
        # Generate all combinations of indices.
        # Remove amplitude-independent terms (i.e. when the exponent for the amp == 0).
        # This is enforced by the fact the states have to agree at zero drive strength.
        idx_exp_map = np.stack(
            np.meshgrid(
                np.arange(cutoff_omega_d), np.arange(1, max_amp_exponent + 1), indexing="ij"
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
        ovlp_with_bare_states: np.ndarray | None,
        floquet_modes: np.ndarray,
        omega_d_idxs: tuple[int, int] = (0, None),
        amp_idxs: tuple[int, int] = (0, None),
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Perform a fit for the indicated range, ignoring specified modes.

        We loop over all states in state_indices and perform the fit for a given
        amplitude range. We ignore floquet modes (not included in the fit) where
        the corresponding value in ovlp_with_bare_states is below the threshold
        specified in options, or, if given, where mask is False.

        If options.fit_freq_chunk is smaller than the number of drive frequencies, the
        fit is performed online, reading fit_freq_chunk drive frequencies at a time
        (see _displaced_states_fit_online). Otherwise all points are fitted at once.

        Parameters:
            ovlp_with_bare_states: Overlap with bare states. Already trimmed to the
                relevant range of frequencies and amplitudes.
                Shape: `(num_omega_d_in_range, num_amps_in_range, num_states)`.
            floquet_modes: Floquet modes.
                Shape: `(num_omega_ds, num_amps, num_states, hilbert_dim)`.
                Both arrays can also be h5py Datasets. The online fit then only
                holds one chunk in memory at a time.
            omega_d_idxs: Indices specifying the lower and upper bound of the drive
                frequency range. Selects all `self.model.omega_d_values` by default.
            amp_idxs: Indices specifying the lower and upper bound of the amplitude
                range. Selects all self.model.drive_amplitudes by default.
            mask: Points to include in the fit. If given, it is used instead of
                thresholding ovlp_with_bare_states, which may then be None. Can also be
                an h5py Dataset.
                Shape: `(num_omega_d_in_range, num_amps_in_range, num_states)`.

        Returns:
            Optimized fit coefficients.
                Shape: `(num_states, hilbert_dim, num_fit_terms)`.
        """
        if (ovlp_with_bare_states is None) == (mask is None):
            raise ValueError("Pass exactly one of ovlp_with_bare_states and mask")

        # Required poly_terms
        poly_terms = self.poly_terms[
            omega_d_idxs[0] : omega_d_idxs[1], amp_idxs[0] : amp_idxs[1], :
        ]

        freq_chunk = self.options.fit_freq_chunk
        if freq_chunk is not None and freq_chunk < floquet_modes.shape[0]:
            return self._displaced_states_fit_online(
                ovlp_with_bare_states, floquet_modes, poly_terms, freq_chunk, mask,
                self._bare_states(omega_d_idxs),
            )

        # read h5py Datasets into (device) memory for the fit over all points
        floquet_modes = jnp.asarray(floquet_modes)

        # Only fit states that we think haven't run into a transition,
        # and those within the specified bounds
        # mask.shape = (num_omega_ds, num_amps, num_state_indices).
        mask = self._fit_mask(ovlp_with_bare_states, mask, slice(None))

        bare_states = self._bare_states(omega_d_idxs)
        coeffs = np.zeros(
            (len(self.state_indices), self.hilbert_dim, self.exponent_pairs.shape[-1]),
            dtype=complex,
        )

        # Fit each state separately, since their masks may differ
        # fit_ok indicates if the fits were successful
        self.fit_ok = np.ones(len(self.state_indices), dtype=bool)
        for arr_idx, state_idx in enumerate(self.state_indices):
            coeffs[arr_idx], self.fit_ok[arr_idx] = self._fit_for_state_idx(
                target_states=floquet_modes[..., arr_idx, :],
                mask=mask[..., arr_idx],
                state_index=state_idx,
                poly_terms=poly_terms,
                bare_state=bare_states[..., arr_idx, :],
            )

        # TODO: return mask, other fit data
        return coeffs

    def _displaced_states_fit_online(
        self,
        ovlp_with_bare_states: np.ndarray,
        floquet_modes: np.ndarray,
        poly_terms: np.ndarray,
        freq_chunk: int,
        mask: np.ndarray | None = None,
        bare_states: jnp.ndarray | None = None,
    ) -> np.ndarray:
        """Fit chunks of freq_chunk drive frequencies one after the other.

        For each state, the least-squares problem poly_terms @ coeffs.T =
        states_to_fit is accumulated with a running QR factorization. After each
        chunk, the triangular factor R and Q^T @ states_to_fit summarize all points
        seen so far, since |poly_terms @ c - states| = |R @ c - Q^T @ states| up to a
        constant. Stacking them on the next chunk's points and refactorizing therefore
        gives the same coefficients as fitting all points at once, while only one
        chunk is held in memory.

        R starts as zeros and the points not fitted are zero rows (see _points_to_fit).
        Zero rows do not change R or the solution, but keep every shape fixed, so the
        device does not recompile for each chunk.
        """
        num_states = len(self.state_indices)
        num_fit_terms = self.exponent_pairs.shape[-1]

        # running QR factors, transformed states and point counts for each state
        r_factors = [jnp.zeros((num_fit_terms, num_fit_terms)) for _ in range(num_states)]
        q_states = [
            jnp.zeros((num_fit_terms, self.hilbert_dim), dtype=complex)
            for _ in range(num_states)
        ]
        num_points, num_outliers = np.zeros((2, num_states), dtype=int)

        num_omega_ds = floquet_modes.shape[0]
        for start in range(0, num_omega_ds, freq_chunk):
            chunk = slice(start, min(start + freq_chunk, num_omega_ds))
            chunk_mask = self._fit_mask(ovlp_with_bare_states, mask, chunk)
            modes = jnp.asarray(floquet_modes[chunk])
            # per-frequency bare states (num_omega_ds, num_states, hilbert_dim) are
            # chunked like the modes
            chunk_bare = bare_states[chunk] if bare_states.ndim == 3 else bare_states
            for arr_idx, state_idx in enumerate(self.state_indices):
                chunk_poly_terms, chunk_states, fitted, too_big = self._points_to_fit(
                    target_states=modes[..., arr_idx, :],
                    mask=chunk_mask[..., arr_idx],
                    state_index=state_idx,
                    poly_terms=poly_terms[chunk],
                    bare_state=chunk_bare[..., arr_idx, :],
                )
                num_points[arr_idx] += fitted.sum()
                num_outliers[arr_idx] += too_big.sum()
                q, r_factors[arr_idx] = jnp.linalg.qr(
                    jnp.vstack([r_factors[arr_idx], chunk_poly_terms])
                )
                q_states[arr_idx] = q.T @ jnp.vstack([q_states[arr_idx], chunk_states])

        coeffs = np.zeros((num_states, self.hilbert_dim, num_fit_terms), dtype=complex)
        self.fit_ok = np.ones(num_states, dtype=bool)
        for arr_idx, state_idx in enumerate(self.state_indices):
            coeffs[arr_idx], self.fit_ok[arr_idx] = self._solve_fit(
                r_factors[arr_idx],
                q_states[arr_idx],
                state_index=state_idx,
                num_points=num_points[arr_idx],
                num_outliers=num_outliers[arr_idx],
                num_masked=num_points[arr_idx] + num_outliers[arr_idx],
            )
        return coeffs

    def _fit_mask(
        self,
        ovlp_with_bare_states: np.ndarray | None,
        mask: np.ndarray | None,
        chunk: slice,
    ) -> jnp.ndarray:
        """Points to fit for the drive frequencies in chunk: the given mask, or else the
        overlaps above options.overlap_cutoff."""
        if mask is not None:
            return jnp.asarray(mask[chunk], dtype=bool)
        return jnp.asarray(ovlp_with_bare_states[chunk]) > self.options.overlap_cutoff

    def _fit_for_state_idx(
        self,
        target_states: np.ndarray,
        mask: np.ndarray,
        state_index: int,
        poly_terms: np.ndarray,
        bare_state: jnp.ndarray,
    ) -> tuple[np.ndarray, bool]:
        masked_poly_terms, masked_states_to_fit, fitted, too_big = self._points_to_fit(
            target_states, mask, state_index, poly_terms, bare_state
        )
        num_points, num_outliers = int(fitted.sum()), int(too_big.sum())
        return self._solve_fit(
            masked_poly_terms,
            masked_states_to_fit,
            state_index=state_index,
            num_points=num_points,
            num_outliers=num_outliers,
            num_masked=num_points + num_outliers,
        )

    def _points_to_fit(
        self,
        target_states: jnp.ndarray,
        mask: jnp.ndarray,
        state_index: int,
        poly_terms: jnp.ndarray,
        bare_state: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Polynomial terms and deviations from the bare state of the points to fit.

        Points that are not fitted (masked out, or outliers if options.fit_drop_outliers)
        are kept as zero rows rather than removed. Zero rows do not change the
        least-squares solution, and keep the shapes fixed, so the device does not
        recompile for every mask.

        bare_state has shape `(num_omega_ds, hilbert_dim)`, or `(hilbert_dim,)` if it
        does not depend on the drive frequency.

        Returns:
            masked_poly_terms: Shape `(num_amp_freq_pairs, num_fit_terms)`.
            masked_states_to_fit: Shape `(num_amp_freq_pairs, hilbert_dim)`.
            fitted: Which amp-freq pairs are fitted.
            too_big: Which masked amp-freq pairs were discarded as outliers.
        """
        num_fit_terms = self.exponent_pairs.shape[-1]
        mask_flat = mask.ravel()

        # Flatten arrays. Rows index amp-freq pairs.
        # For the poly_terms matrix, the cols index the fit terms.
        # For states, the cols index the hilbert_dim
        poly_terms = poly_terms.reshape(-1, num_fit_terms)

        # Fit the difference between the target states and the bare states
        if bare_state.ndim == 2:
            bare_state = bare_state[:, None, :]
        states_to_fit = (jnp.asarray(target_states) - bare_state).reshape(-1, self.hilbert_dim)

        # ignore any values that are too large
        too_big = mask_flat & jnp.any(jnp.abs(states_to_fit) > 1, axis=-1)
        if not self.options.fit_drop_outliers:
            too_big = jnp.zeros_like(too_big)
        fitted = mask_flat & ~too_big

        return (
            poly_terms * fitted[:, None],
            states_to_fit * fitted[:, None],
            fitted,
            too_big,
        )

    def _solve_fit(
        self,
        poly_terms: np.ndarray,
        states_to_fit: np.ndarray,
        state_index: int,
        num_points: int,
        num_outliers: int,
        num_masked: int,
    ) -> tuple[np.ndarray, bool]:
        """Least-squares fit poly_terms @ coefficients.T = states_to_fit.

        For the online fit, poly_terms and states_to_fit are the accumulated R and
        Q^T @ states, while num_points counts all the points that went into them.
        """
        num_fit_terms = self.exponent_pairs.shape[-1]
        if num_outliers:
            warnings.warn(
                f"Discarding {int(num_outliers)} of {num_masked} outlier points "
                f"from the fit for state {state_index}.", stacklevel=4,
            )

        # Warn if not enough data points to fit
        if num_points < num_fit_terms:
            warnings.warn(
                "Not enough data points to fit. Returning zeros for the fit",
                stacklevel=4,
            )
            return np.zeros((self.hilbert_dim, num_fit_terms), dtype=complex), False

        # Simple linear fit: states_to_fit = poly_terms @ coefficients.T
        # jnp.linalg.lstsq does not raise if it fails, but returns non-finite values
        popt = np.asarray(jnp.linalg.lstsq(poly_terms, states_to_fit)[0].T)
        fit_ok = bool(np.all(np.isfinite(popt)))
        if not fit_ok:
            warnings.warn("Fit failed. Returning zeros for the fit", stacklevel=4)
            popt = np.zeros((self.hilbert_dim, num_fit_terms), dtype=complex)

        return popt, fit_ok
