import time
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import qutip as qt
import scqubits as scq
from floquet.floquet import FloquetAnalysis
from floquet.model import Model
from jax.lax.linalg import eigh as lax_eigh, EighImplementation
from scipy.optimize import linear_sum_assignment, root

####################################################################################################
# Transmon
def tmon(EJ, EC, ng, ncut, transmon_dim, **_):
    """
    Returns:
        H0 = transmon Hamiltonian
        n = transmon charge operator
        eye = transmon identity operator
    """
    tmon = scq.Transmon(EJ = EJ, EC = EC,
                        ng = ng, ncut = ncut,
                        truncated_dim = transmon_dim)

    # Get operators in the eigenbasis
    H0 = qt.Qobj(tmon.hamiltonian(energy_esys=True))
    n = qt.Qobj(tmon.n_operator(energy_esys=True))
    eye = qt.qeye(transmon_dim)

    # Convention: EJ and EC are in 2pi*GHz, so the Hamiltonian is also in 2pi*GHz
    return (H0 - H0[0,0]), n, eye

# Kerr oscillator
def kerr_cat(omega_r, K, resonator_dim, **_):
    """
    Returns:
        H0 = resonator Hamiltonian
        H1 = resonator drive operator (squeezing)
        a = resonator annihilation operator
        adag = resonator creation operator
        eye = resonator identity operator
    """
    a = qt.destroy(resonator_dim)
    adag = a.dag()
    eye = qt.qeye(resonator_dim)

    # Static Hamiltonian
    H0 = omega_r * adag * a
    H0 += (-K) * adag * adag * a * a

    # Charge drive; time in 1/GHz = ns
    # Will be multiplied by the drive amplitude and an oscillating factor
    H1 = (adag * adag) + (a * a)

    # Convention: omega_r and K are in 2pi*GHz, so units are:
    # H0 => 2pi*GHz, H1 => dimensionless
    return H0, H1, a, adag, eye

# coupled system
def coupled_system(H0_t, n_t, eye_t, H0_r, H1_r, a_r, adag_r, eye_r, g):

    # static Hamiltonian
    H0 = qt.tensor(H0_t, eye_r) + qt.tensor(eye_t, H0_r)
    H0 += 1j * g * qt.tensor(n_t, adag_r - a_r)

    # Drive term
    # Units: dimensionless (will get multiplied by 2pi * amp)
    H1 = qt.tensor(eye_t, H1_r)

    return H0, H1

def eigh_with_retry(H: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Batched eigh on the device.

    On GPU, the default eigensolver very rarely fails without warning and returns NaNs
    (see floquet.compute_floquet_grid). The failed matrices are recomputed with Jacobi.
    """
    evals, evecs = jnp.linalg.eigh(H)
    ok = jnp.all(jnp.isfinite(evecs), axis=(-2, -1)) & jnp.all(jnp.isfinite(evals), axis=-1)
    for idx in np.argwhere(~np.asarray(ok)):
        idx = tuple(idx)
        # lax.linalg.eigh returns (evecs, evals)
        v, e = lax_eigh(H[idx], implementation=EighImplementation.JACOBI)
        evals, evecs = evals.at[idx].set(e), evecs.at[idx].set(v)
    if not (jnp.all(jnp.isfinite(evals)) and jnp.all(jnp.isfinite(evecs))):
        raise FloatingPointError("eigh still non-finite after the Jacobi retry")
    return evals, evecs

####################################################################################################
# Bare-parameter solve on the device
#
# The dressed parameters are linear combinations of the undriven energies of six labelled
# states, in this order:
DRESSED_LABELS = ((0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 1))  # (i_t, j_r)
# Rows: omega_q, omega_r, alpha_q, Kerr, chi (see BifurcationROSystem.get_dressed_parameters)
DRESSED_COMBOS = np.array([
    [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0],    # omega_q = E10 - E00
    [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0],    # omega_r = E01 - E00
    [-1.0, 2.0, -1.0, 0.0, 0.0, 0.0],   # alpha_q = -(E20 - 2 E10 + E00)
    [-0.5, 0.0, 0.0, 1.0, -0.5, 0.0],   # Kerr = -(E02 - 2 E01 + E00) / 2
    [-1.0, 1.0, 0.0, 1.0, 0.0, -1.0],   # chi = -(E11 - E10 - E01 + E00)
])
# The solve targets omega_r, Kerr and chi (rows 1, 3, 4)
TARGET_ROWS = np.array([1, 3, 4])


@jax.jit
def _static_hamiltonians(x: jax.Array, terms: tuple) -> jax.Array:
    """H0 = A + omega_r * B + K * C + g * D for each row (omega_r, K, g) of x."""
    A, B, C, D = terms
    return (A + x[:, 0, None, None] * B + x[:, 1, None, None] * C
            + x[:, 2, None, None] * D)


@jax.jit
def _dressed_parameters(
    evals: jax.Array, evecs: jax.Array, terms: tuple, label_idx: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Dressed parameters, their derivatives with respect to (omega_r, K, g), and the labels.

    Each product state is assigned the eigenvector it overlaps most (as
    BifurcationROSystem.get_assignment_idxs). By Hellmann-Feynman, the derivative of the
    energy of eigenvector v with respect to the coefficient of a term T of H0 is
    <v|T|v>, so the Jacobian comes from the same diagonalization.

    Returns:
        dressed: omega_q, omega_r, alpha_q, Kerr, chi. Shape (W, 5).
        jacobian: d dressed / d (omega_r, K, g). Shape (W, 5, 3).
        assign: assign[w, p] is the eigenvector assigned to product state p. Shape (W, n).
    """
    _, B, C, D = terms
    assign = jnp.argmax(jnp.abs(evecs), axis=-1)  # evecs[w, p, k]: over eigenvectors k
    k = assign[:, label_idx]
    energies = jnp.take_along_axis(evals, k, axis=-1)
    v = jnp.take_along_axis(evecs, k[:, None, :], axis=-1)  # (W, n, 6)
    denergies = jnp.stack(
        [jnp.real(jnp.einsum("wns,nm,wms->ws", v.conj(), T, v)) for T in (B, C, D)], axis=-1
    )
    combos = jnp.asarray(DRESSED_COMBOS)
    return energies @ combos.T, jnp.einsum("ps,wsj->wpj", combos, denergies), assign


def solve_bare_parameters(
    terms: tuple,
    label_idx: np.ndarray,
    targets: np.ndarray,
    guesses: np.ndarray,
    chunk: int,
    max_iter: int = 40,
    stop_tol: float = 1e-12,
    lam_min: float = 1e-3,
) -> dict:
    """Damped Newton solve for the bare (omega_r, K, g) of many frequencies at once.

    The residuals are 1 - dressed / target for (omega_r, Kerr, chi), as in the scipy
    solve. Each iteration takes the Newton step scaled by a per-frequency factor lam:
    if the step lowers max |residual| it is accepted and lam doubles (up to 1), otherwise
    it is rejected and lam halves. A frequency stops at max |residual| <= stop_tol, or
    when lam < lam_min (stagnated).

    Every iteration diagonalizes only the frequencies still iterating, in device calls of
    at most `chunk` frequencies, each padded to a power of two (at least 8), so only a few
    shapes are ever compiled.

    Parameters:
        terms: (A, B, C, D) of H0 on the device, see BifurcationROSystem.
        label_idx: Product-state indices of DRESSED_LABELS.
        targets: Target (omega_r, Kerr, chi). Shape (W, 3).
        guesses: Initial (omega_r, K, g). Shape (W, 3).
        chunk: Maximum frequencies per device call (a power of two).

    Returns a dict of numpy arrays: x (W, 3), residuals (W, 3), dressed (W, 5),
    undriven_evals (W, n), assign (W, n).
    """
    label_idx = jnp.asarray(label_idx)

    def evaluate(freqs, x):
        """Residuals, their Jacobian, dressed parameters, evals and labels at x[i] for
        target freqs[i]."""
        parts = []
        for start in range(0, len(freqs), chunk):
            sub = np.arange(start, min(start + chunk, len(freqs)))
            size = max(8, 1 << int(np.ceil(np.log2(len(sub)))))
            pad = np.concatenate([sub, np.full(size - len(sub), sub[-1])])
            evals, evecs = eigh_with_retry(_static_hamiltonians(jnp.asarray(x[pad]), terms))
            dressed, jac, assign = _dressed_parameters(evals, evecs, terms, label_idx)
            n = len(sub)
            parts.append([np.array(a)[:n] for a in (dressed, jac, evals, assign)])
        dressed, jac, evals, assign = (np.concatenate(a) for a in zip(*parts))
        target = targets[freqs]
        res = 1.0 - dressed[:, TARGET_ROWS] / target
        res_jac = -jac[:, TARGET_ROWS] / target[:, :, None]
        return res, res_jac, dressed, evals, assign

    W = len(targets)
    every = np.arange(W)
    x = np.array(guesses, dtype=float)
    res, res_jac, dressed, evals, assign = evaluate(every, x)
    best = np.max(np.abs(res), axis=-1)
    best[~np.isfinite(best)] = np.inf
    lam = np.ones(W)
    for _ in range(max_iter):
        active = np.nonzero((best > stop_tol) & (lam >= lam_min))[0]
        if len(active) == 0:
            break
        with np.errstate(all="ignore"):
            step = np.linalg.solve(res_jac[active], -res[active][..., None])[..., 0]
        step[~np.isfinite(step)] = 0.0
        x_try = x[active] + lam[active, None] * step
        res_t, res_jac_t, dressed_t, evals_t, assign_t = evaluate(active, x_try)
        best_t = np.max(np.abs(res_t), axis=-1)
        better = np.isfinite(best_t) & (best_t < best[active])
        acc, rej = active[better], active[~better]
        x[acc], res[acc], res_jac[acc] = x_try[better], res_t[better], res_jac_t[better]
        dressed[acc], evals[acc], assign[acc] = dressed_t[better], evals_t[better], assign_t[better]
        best[acc] = best_t[better]
        lam[acc] = np.minimum(1.0, 2 * lam[acc])
        lam[rej] *= 0.5
    return {"x": x, "residuals": res, "dressed": dressed, "undriven_evals": evals,
            "assign": assign}


####################################################################################################
class BifurcationROModel(Model):
    """Floquet model of a transmon coupled to a Kerr-cat resonator, for a range of drive
    frequencies. Built by BifurcationROSystem.model().

    The operators are in the product state basis |i_t, j_r>, with basis index
    i * resonator_dim + j. The frequency-dependent H0 is diagonalized and the dressed
    states are labelled by these product states, so the state indices are product-state
    indices.
    """

    # (transmon_dim, resonator_dim)
    subsystem_dims: tuple = eqx.field(static=True)

    def __init__(self, H0, H1, omega_d_values, drive_amplitudes, subsystem_dims):
        """Same as Model.__init__, but diagonalizes H0 on the device.

        Parameters:
            H0: Static Hamiltonians in the product basis. Shape (num_omega_ds, n, n).
            H1: Drive operator in the product basis. Shape (n, n).
            omega_d_values: Drive frequencies. Shape (num_omega_ds,).
            drive_amplitudes: Shape (num_amps, num_omega_ds).
            subsystem_dims: (transmon_dim, resonator_dim).
        """
        self.omega_d_values = np.asarray(omega_d_values)
        self.drive_amplitudes = np.asarray(drive_amplitudes)
        assert self.drive_amplitudes.shape[1] == len(self.omega_d_values)

        # The simulation is performed in the eigenbasis of the drift Hamiltonian
        self.H0_evals, self.H0_evecs = self.diagonalize(jnp.asarray(H0))
        self.H1_tilde = (
            jnp.conj(jnp.swapaxes(self.H0_evecs, -1, -2)) @ jnp.asarray(H1) @ self.H0_evecs
        )
        self.hilbert_dim = H0.shape[-1]
        self.subsystem_dims = tuple(subsystem_dims)

    @staticmethod
    def diagonalize(H0: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Model.diagonalize on the device.

        The eigenvectors are labelled by the basis state they overlap most, which is the
        argmax unless two basis states pick the same eigenvector. Only then is scipy's
        assignment used, on the host. The phase is fixed such that this overlap is real
        and positive.
        """
        evals, evecs = eigh_with_retry(H0)

        # perm[..., k] is the eigenvector assigned to basis state k
        perm = np.array(jnp.argmax(jnp.abs(evecs), axis=-1))
        for idx in zip(*np.nonzero(FloquetAnalysis._clashes(perm))):
            perm[idx] = linear_sum_assignment(-np.abs(np.asarray(evecs[idx])))[1]
        perm = jnp.asarray(perm)
        evals = jnp.take_along_axis(evals, perm, axis=-1)
        evecs = jnp.take_along_axis(evecs, perm[..., None, :], axis=-1)

        overlaps = jnp.einsum("...kk->...k", evecs)
        evecs = evecs * jnp.conj(overlaps / jnp.abs(overlaps))[..., None, :]
        return evals, evecs

    def mean_excitation(self, floquet_modes: jax.Array) -> jax.Array:
        r"""Mean excitation number of each subsystem, and of the composite system.

        For a state $|\psi> = \sum_{ij} c_{ij} |i_t, j_r>$, the transmon's mean
        excitation is $\sum_i i * \sum_j |c_{ij}|^2$, which is just a tensor contraction,
        i.e. the excitation of the reduced density matrix without building it.
        Written in jax.numpy, since the branch analysis calls it under jit.

        Parameters:
            floquet_modes: In the dressed basis. Shape: (num_omega_ds, num_modes, hilbert_dim).

        Returns:
            Mean excitation of the transmon, resonator, and composite system (the
            dressed level, as in Model.mean_excitation).
                Shape: (num_omega_ds, len(subsystem_dims) + 1, num_modes).
        """
        # Floquet modes as kets in the product basis: psi = evecs @ c
        states = floquet_modes @ jnp.swapaxes(self.H0_evecs, -1, -2)

        # Split the product-basis axis into one axis per subsystem
        probs = jnp.abs(states.reshape(*states.shape[:-1], *self.subsystem_dims)) ** 2
        subsys_axes = tuple(range(states.ndim - 1, probs.ndim))
        probs = probs / probs.sum(axis=subsys_axes, keepdims=True)

        mean_excitation = []
        for subsys_axis, subsys_dim in zip(subsys_axes, self.subsystem_dims):
            # Marginalize over every subsystem except this one
            traced_out = tuple(axis for axis in subsys_axes if axis != subsys_axis)
            mean_excitation.append(probs.sum(axis=traced_out) @ jnp.arange(subsys_dim))

        mean_excitation.append(super().mean_excitation(floquet_modes))
        return jnp.stack(mean_excitation, axis=-2)


class BifurcationROSystem:
    r"""Specify the system, including the Hamiltonian, drive strengths and frequencies.

    The Hamiltonian is specified as
    $$
    H = H0a + omega_r*H0b + amp*H1*cos(omega_d*t)
    $$
    Therefore:
    - H0a should have units of $2 \pi$ GHz
    - H0b and H1 should be unitless
    - omega_r, omega_d, and amp should have units of $2 \pi$ GHz

    Importantly:
    All operators (H0a, H0b, H1) should be in the product state basis!

    The Floquet simulation itself runs on the models returned by model().

    Parameters:
        see params.py
    """

    def __init__(
        self,
        param_solver: str = "device",
        **params: dict,
    ):

        # Validate
        for k in ['EJ', 'EC', 'ng', 'ncut', 'transmon_dim', 'K', 'delta_const', 'resonator_dim', 'omega_r_values', 'photon_nums', 'chi']:
            assert k in params.keys(), f"Parameter '{k}' is required"

            if k in ['omega_r_values', 'photon_nums']:
                assert isinstance(params[k], (list, np.ndarray)), f"Parameter '{k}' must be a list or numpy array"
                params[k] = np.array(params[k])

            elif k in ['transmon_dim', 'resonator_dim']:
                assert isinstance(params[k], int), f"Parameter '{k}' must be an integer"

            else:
                assert isinstance(params[k], (int, float)), f"Parameter '{k}' must be a number"

        # Store parameters
        # Note: omega_d = 2 * omega_r always, because we optimize the params s.t.
        # dressed resonator freq is omega_r
        self.omega_r_values = params['omega_r_values']
        self.omega_d_values = 2. * np.array(self.omega_r_values) + params['delta_const']

        # Hamiltonian term: drive_amp * (adag^2 + a^2) * cos(omega_d t)
        # cosine contributes 1/2 in the RWA, so eps_2 = amp/2 = K*nbar forms a cat with nbar photons
        # Corresponding transmon AC Stark shift is stark_shifts = chi*nbar
        self.drive_amplitudes = np.tile(2. * params['K'] * params['photon_nums'][:, None],
                                        (1, len(self.omega_r_values)))
        self.stark_shifts = params['chi'] * params['photon_nums']
        self.params = params

        # Hilbert dims
        self.hilbert_dim = [
                self.params['transmon_dim'],
                self.params['resonator_dim'],
                self.params['transmon_dim'] * self.params['resonator_dim']
            ]

        # Cache the transmon operators. They depend on neither the resonator
        # frequency nor the drive, so rebuilding them (a scqubits diagonalization)
        # for every resonator frequency would repeat the same work.
        self.tmon_ops = tmon(**self.params)

        # The static Hamiltonian is affine in (omega_r, K, g):
        # H0 = A + omega_r * B + K * C + g * D, see static_hamiltonian().
        # Store A, B, C, D on the device, so the parameter solve and model() build H0 for a
        # batch of frequencies there.
        dim_r = self.params['resonator_dim']
        H0_t, n_t, eye_t = self.tmon_ops
        no_tmon = (0 * H0_t, n_t, eye_t)
        self.H0_terms = [
            jnp.asarray(coupled_system(*ops, *kerr_cat(omega_r, kerr, dim_r), g)[0].full())
            for ops, (omega_r, kerr, g) in zip(
                (self.tmon_ops, no_tmon, no_tmon, no_tmon),
                ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
            )
        ]

        # The drive operator eye_t (x) (adag^2 + a^2) does not depend on
        # (omega_r, K, g), so it is the same for every resonator frequency.
        _, self.H1_drive = coupled_system(*self.tmon_ops, *kerr_cat(0., 0., dim_r), 0.)

        # Solve for the bare system parameters, and get the undriven spectrum
        # (undriven_evals, assignment_idxs, dressed_parameters) at the solution.
        # Frequencies where the solve fails are flagged in param_solve_ok and hold
        # placeholder parameters; their outputs are set to NaN.
        # "device" (default): batched Newton on the GPU, see solve_system_parameters.
        # "scipy": the original sequential CPU solve, kept as a reference.
        if param_solver == "device":
            self.solve_system_parameters()
        elif param_solver == "scipy":
            (
                self.omega_r_optimized,
                self.kerr_optimized,
                self.g_optimized,
                self.param_solve_ok,
                self.param_residuals,
            ) = self.optimize_system_parameters()
            self._undriven_spectrum_cpu()
        else:
            raise ValueError(f"param_solver must be 'device' or 'scipy', got {param_solver!r}")

        # The placeholder parameters of failed frequencies do not describe the system
        failed = ~self.param_solve_ok
        self.undriven_evals[failed] = np.nan
        self.dressed_parameters[failed] = np.nan
        self.assignment_idxs[failed] = -1


    ################
    # Construct the system
    ################
    # Frequencies per device call in solve_system_parameters
    SOLVE_CHUNK = 128

    def solve_system_parameters(self) -> None:
        """Solve for the bare (omega_r, Kerr, g) at every omega_r on the device.

        Same equations and acceptance (RESIDUAL_TOL) as optimize_system_parameters, but
        batched over frequencies: a damped Newton iteration with the Jacobian from
        Hellmann-Feynman (solve_bare_parameters), one batched diagonalization per
        iteration. The scipy solve warm-starts each frequency from the previous one,
        which is sequential. Here every frequency starts from the analytic estimate;
        frequencies that fail are retried in rounds, from their nearest accepted
        neighbour (the lower one first, like the warm start) and from a nudged
        version of it (g * 0.95), until a round adds no new solutions. This gets past
        resonances such as the |0_t,2_r> - |4_t,0_r> crossing near 9.93 GHz. Frequencies
        that still fail are flagged as in optimize_system_parameters.

        Sets omega_r/kerr/g_optimized, param_solve_ok, param_residuals,
        undriven_evals, assignment_idxs and dressed_parameters.
        """
        assert jnp.zeros(1).dtype == jnp.float64, "the parameter solve needs double precision"
        H0_t, _, _ = self.tmon_ops
        omega_q = np.real(H0_t[1, 1] - H0_t[0, 0])
        alpha_q = -np.real(H0_t[2, 2] - H0_t[1, 1] - omega_q)

        W = len(self.omega_r_values)
        targets = np.stack([
            self.omega_r_values,
            np.full(W, self.params['K']),
            np.full(W, self.params['chi']),
        ], axis=-1)

        # analytic estimate, as in optimize_system_parameters
        delta_qr = np.real(omega_q - self.omega_r_values)
        g_values = np.sqrt(self.params['chi'] * delta_qr * (delta_qr - alpha_q) / (2 * alpha_q))
        K_additional = self.params['K'] - self.params['chi'] ** 2 / (4 * alpha_q)
        analytic = np.stack([self.omega_r_values, np.full(W, K_additional), g_values], axis=-1)

        dim_r = self.params['resonator_dim']
        label_idx = np.array([i * dim_r + j for i, j in DRESSED_LABELS])
        terms = tuple(self.H0_terms)
        chunk = self.SOLVE_CHUNK

        def solve(freqs, guesses):
            return solve_bare_parameters(
                terms, label_idx, targets[freqs], guesses, chunk=chunk
            )

        def store(freqs, result, which):
            for key in result:
                sol[key][freqs[which]] = result[key][which]
            ok[freqs[which]] = True

        t0 = time.time()
        n = self.hilbert_dim[-1]
        sol = {"x": np.empty((W, 3)), "residuals": np.empty((W, 3)),
               "dressed": np.empty((W, 5)), "undriven_evals": np.empty((W, n)),
               "assign": np.empty((W, n), dtype=int)}
        ok = np.zeros(W, dtype=bool)
        best_res = np.full((W, 3), np.inf)

        def attempt(freqs, guesses, label):
            result = solve(freqs, guesses)
            max_res = np.max(np.abs(result["residuals"]), axis=-1)
            accepted = np.isfinite(max_res) & (max_res <= self.RESIDUAL_TOL)
            store(freqs, result, accepted)
            better = ~accepted & (max_res < np.max(np.abs(best_res[freqs]), axis=-1))
            best_res[freqs[better]] = result["residuals"][better]
            print(f"  parameter solve ({label}): {np.count_nonzero(accepted)} of {len(freqs)} "
                  f"accepted, {np.count_nonzero(~ok)} left ({time.time() - t0:.0f} s)", flush=True)

        attempt(np.arange(W), analytic, "analytic estimate")
        for round_idx in range(1, 21):
            failed = np.nonzero(~ok)[0]
            if len(failed) == 0 or not ok.any():
                break
            num_ok = np.count_nonzero(ok)
            accepted_idx = np.nonzero(ok)[0]
            below = np.searchsorted(accepted_idx, failed) - 1
            neighbour = np.where(below >= 0, accepted_idx[np.maximum(below, 0)],
                                 accepted_idx[np.minimum(below + 1, len(accepted_idx) - 1)])
            guesses = sol["x"][neighbour]
            attempt(failed, guesses, f"round {round_idx}, neighbour")
            failed = np.nonzero(~ok)[0]
            if len(failed):
                accepted_idx = np.nonzero(ok)[0]
                below = np.searchsorted(accepted_idx, failed) - 1
                neighbour = np.where(below >= 0, accepted_idx[np.maximum(below, 0)],
                                     accepted_idx[np.minimum(below + 1, len(accepted_idx) - 1)])
                nudged = sol["x"][neighbour] * np.array([1.0, 1.0, 0.95])
                attempt(failed, nudged, f"round {round_idx}, nudged neighbour")
            if np.count_nonzero(ok) == num_ok:
                break

        # Failed frequencies: the nearest accepted solution below (else above) as a
        # finite placeholder, so that the batches keep their shapes
        failed = np.nonzero(~ok)[0]
        if ok.any() and len(failed):
            accepted_idx = np.nonzero(ok)[0]
            below = np.searchsorted(accepted_idx, failed) - 1
            neighbour = np.where(below >= 0, accepted_idx[np.maximum(below, 0)],
                                 accepted_idx[np.minimum(below + 1, len(accepted_idx) - 1)])
            sol["x"][failed] = sol["x"][neighbour]
            sol["residuals"][failed] = best_res[failed]
            for w in failed:
                warnings.warn(
                    f"Parameter solve failed at omega_r/2pi = "
                    f"{self.omega_r_values[w]/(2*np.pi):.4f} GHz (best residuals = "
                    f"{best_res[w]}). Its outputs will be NaN.", stacklevel=2,
                )
            print(f"Parameter solve failed at {len(failed)} of {W} frequencies: omega_r/2pi = "
                  f"{np.round(self.omega_r_values[failed] / (2 * np.pi), 4).tolist()} GHz",
                  flush=True)
        elif not ok.any():
            raise RuntimeError("Parameter solve failed at every frequency")

        self.omega_r_optimized, self.kerr_optimized, self.g_optimized = sol["x"].T.copy()
        self.param_solve_ok = ok
        self.param_residuals = sol["residuals"]
        self.undriven_evals = sol["undriven_evals"]
        self.assignment_idxs = sol["assign"].reshape(W, *self.hilbert_dim[:-1]).astype(int)
        self.dressed_parameters = sol["dressed"]
        print(f"Parameter solve done in {time.time() - t0:.1f} s", flush=True)

    def _undriven_spectrum_cpu(self) -> None:
        """undriven_evals, assignment_idxs and dressed_parameters for the scipy solve."""
        self.undriven_evals = np.zeros((len(self.omega_r_values), self.hilbert_dim[-1]))
        self.assignment_idxs = np.zeros(
            (len(self.omega_r_values), *self.hilbert_dim[:-1]), dtype=int
        )
        # dressed parameters: omega_q, omega_r, alpha_q, Kerr, chi
        self.dressed_parameters = np.zeros((len(self.omega_r_values), 5))
        for omega_r_idx, _ in enumerate(self.omega_r_values):
            evals, evecs = self.diagonalize(self.static_hamiltonian(omega_r_idx))
            self.undriven_evals[omega_r_idx, :] = evals
            self.assignment_idxs[omega_r_idx] = self.get_assignment_idxs(evecs)
            self.dressed_parameters[omega_r_idx] = self.get_dressed_parameters(
                evals, self.assignment_idxs[omega_r_idx]
            )

    # A solve is accepted only if every relative residual is at most this. scipy's
    # success flag alone is not enough: near a resonance it reports success with
    # residuals of 1e-5.
    RESIDUAL_TOL = 1e-8

    def optimize_system_parameters(self):
        """Solve for the bare (omega_r, Kerr, g) reproducing the target dressed
        parameters at every omega_r. Three unknowns and three targets, so this is an exact root-finding problem.

        Each frequency starts from the previous accepted solution, then from a nudged
        guess, then from the analytic estimate. The last is needed to get past
        resonances: near omega_r/2pi ~ 9.93 GHz, |0_t,2_r> crosses |4_t,0_r>, the
        induced Kerr has a pole, and the bare Kerr jumps (0.24 -> ~0 -> 0.27 MHz),
        which a warm start cannot follow.

        A frequency where all three fail is flagged, not raised, so the other
        frequencies still run. It holds the last accepted solution as a placeholder
        (finite, so the batches keep their shapes), and its outputs are set to NaN.

        Returns:
            omega_r, kerr, g: Bare parameters. Shape (num_omega_r,) each.
            ok: Whether the solve was accepted. Shape (num_omega_r,).
            residuals: Relative residuals of the returned parameters (of the best
                attempt, for failed frequencies). Shape (num_omega_r, 3).
        """
        # The transmon, built in __init__, fixes ω_t and α_t via EJ and EC
        H0_t, n_t, eye_t = self.tmon_ops
        omega_q = np.real(H0_t[1, 1] - H0_t[0, 0])
        alpha_q = -np.real(H0_t[2, 2] - H0_t[1, 1] - omega_q)

        # Find a omega_r_bare, coupling strength and Kerr for each drive frequency.
        # Note: chi and Kerr are both positive here; get_dressed_parameters() returns
        # them as positive shifts (H = -K adag^2 a^2, omega_r^e = omega_r^g - chi).
        # Start with the following guesses
        omega_r_bare = self.omega_r_values
        delta_qr = np.real(omega_q - omega_r_bare)
        g_values = np.sqrt(self.params['chi'] * delta_qr * (delta_qr - alpha_q)/(2 * alpha_q))
        # Induced resonator self-Kerr = 2*sqrt(K_q * K_r), i.e. K_induced = chi^2/(4*alpha_q)
        K_induced = self.params['chi']**2 / (4 * alpha_q)
        K_additional = self.params['K'] - K_induced

        # Residuals are relative, so all three are O(1) regardless of whether the
        # target is a GHz frequency or a kHz nonlinearity
        def residuals(x, target_omega_r, target_Kerr, target_chi):
            omega_r, kerr, g = x
            H0, _ = coupled_system(
                H0_t, n_t, eye_t,
                *kerr_cat(omega_r, kerr, self.params['resonator_dim']),
                g
            )
            evals, evecs = self.diagonalize(H0)
            assgn_idxs = self.get_assignment_idxs(evecs)
            _, derived_omega_r,_, derived_Kerr, derived_chi = self.get_dressed_parameters(
                                                                                evals, assgn_idxs
                                                                            )
            return [
                1. - derived_omega_r / target_omega_r,
                1. - derived_Kerr / target_Kerr,
                1. - derived_chi / target_chi,
            ]

        # For each drive frequency, solve for the device parameters
        omega_r_optimized = np.zeros_like(self.omega_r_values)
        kerr_optimized = np.zeros_like(self.omega_r_values)
        g_optimized = np.zeros_like(self.omega_r_values)
        solve_ok = np.zeros(len(self.omega_r_values), dtype=bool)
        solve_residuals = np.zeros((len(self.omega_r_values), 3))

        # Initial guess is the analytical estimate above
        _guess_params = [omega_r_bare[0], K_additional, g_values[0]]

        def accepted(result):
            return result.success and np.max(np.abs(result.fun)) <= self.RESIDUAL_TOL

        for idx, target_omega_r in enumerate(self.omega_r_values):
            if idx % 20 == 0:
                print(f"Optimizing for freq_r (idx = {idx}): {target_omega_r/(2*np.pi):.3f} GHz", flush=True)

            _residuals = lambda x : residuals(x,
                                              target_omega_r,
                                              self.params['K'],
                                              self.params['chi']
                                             )

            # Try the previous solution, a nudged guess, then the analytic estimate
            guesses = [
                _guess_params,
                [*_guess_params[:-1], 0.95 * _guess_params[-1]],
                [omega_r_bare[idx], K_additional, g_values[idx]],
            ]
            attempts = []
            for guess in guesses:
                attempts.append(root(_residuals, guess))
                if accepted(attempts[-1]):
                    break

            opt_result = attempts[-1]
            if accepted(opt_result):
                solve_ok[idx] = True
                # set the guess params to the solution for the next iteration
                _guess_params = opt_result.x
                omega_r_optimized[idx], kerr_optimized[idx], g_optimized[idx] = opt_result.x
                solve_residuals[idx] = opt_result.fun
            else:
                best = min(attempts, key=lambda r: np.max(np.abs(r.fun)))
                solve_residuals[idx] = best.fun
                # placeholder: the last accepted solution (the guess is not updated)
                omega_r_optimized[idx], kerr_optimized[idx], g_optimized[idx] = _guess_params
                warnings.warn(
                    f"Parameter solve failed at omega_r/2pi = "
                    f"{target_omega_r/(2*np.pi):.4f} GHz: {best.message} "
                    f"(best residuals = {best.fun}). Its outputs will be NaN.",
                    stacklevel=2,
                )

        num_failed = int(np.count_nonzero(~solve_ok))
        if num_failed:
            failed = self.omega_r_values[~solve_ok] / (2 * np.pi)
            print(f"Parameter solve failed at {num_failed} of {len(solve_ok)} frequencies: "
                  f"omega_r/2pi = {np.round(failed, 4).tolist()} GHz", flush=True)
        return omega_r_optimized, kerr_optimized, g_optimized, solve_ok, solve_residuals

    def static_hamiltonian(self, omega_r_idx: int) -> qt.Qobj:
        """The undriven coupled Hamiltonian (product state basis) at one resonator frequency."""
        H0, _ = coupled_system(
            *self.tmon_ops,
            *kerr_cat(
                self.omega_r_optimized[omega_r_idx],
                self.kerr_optimized[omega_r_idx],
                self.params['resonator_dim'],
            ),
            self.g_optimized[omega_r_idx],
        )
        return H0

    def model(self, freq_slice: slice = slice(None)) -> BifurcationROModel:
        """Floquet model for a range of the drive frequencies (one batch), built on the device."""
        A, B, C, D = self.H0_terms
        omega_r, kerr, g = (
            jnp.asarray(x[freq_slice])[:, None, None]
            for x in (self.omega_r_optimized, self.kerr_optimized, self.g_optimized)
        )
        H0 = A + omega_r * B + kerr * C + g * D
        return BifurcationROModel(
            H0,
            self.H1_drive.full(),
            omega_d_values=self.omega_d_values[freq_slice],
            drive_amplitudes=self.drive_amplitudes[:, freq_slice],
            subsystem_dims=self.hilbert_dim[:-1],
        )

    def diagonalize(self, H0: qt.Qobj) -> tuple[np.ndarray, np.ndarray]:
        # Diagonalize the static Hamiltonian
        # evecs.shape = (num_states, hilbert_dim)
        evals, evecs = np.linalg.eigh(H0.full())
        evecs = evecs.T

        # eigh results in a random global phase for each eigvec.
        # it jumps around for adjacent omega_r, which is bad for the displaced-state fit.
        dominant = np.argmax(np.abs(evecs), axis=-1)
        phases = np.angle(evecs[np.arange(len(dominant)), dominant])
        evecs *= np.exp(-1j * phases)[:, None]

        return evals, evecs

    def get_dressed_parameters(self, evals : np.ndarray, assgn_idxs : np.ndarray
                          ) -> tuple[float, float, float]:
        """Diagonalize a static coupled Hamiltonian and extract the dressed
        resonator frequency, Kerr, and chi.
        """
        # Get the dressed parameters
        omega_q = evals[assgn_idxs[1,0]] - evals[assgn_idxs[0,0]]
        omega_r = evals[assgn_idxs[0,1]] - evals[assgn_idxs[0,0]]

        alpha_q = -(
              (evals[assgn_idxs[2,0]] - evals[assgn_idxs[1,0]])
            - (evals[assgn_idxs[1,0]] - evals[assgn_idxs[0,0]])
        )
        # The ladder anharmonicity -(E02 - 2*E01 + E00) equals 2K for
        # H = -K adag^2 a^2, hence the factor of 1/2
        Kerr = -(
              (evals[assgn_idxs[0,2]] - evals[assgn_idxs[0,1]])
            - (evals[assgn_idxs[0,1]] - evals[assgn_idxs[0,0]])
        ) / 2.

        chi = -(
              (evals[assgn_idxs[1,1]] - evals[assgn_idxs[0,0]])
            - (evals[assgn_idxs[1,0]] - evals[assgn_idxs[0,0]])
            - (evals[assgn_idxs[0,1]] - evals[assgn_idxs[0,0]])
        )

        return omega_q, omega_r, alpha_q, Kerr, chi

    def get_assignment_idxs(self, evecs) -> np.ndarray:
        r"""Generate the assignment indices for the bare states.

        This is done by calculating the overlap of the bare states with the product
        states, and assigning each product state to the bare state with which it has
        the largest overlap.
        """
        # Since we're working in the product state basis, the list of product states is just
        # the identity reshaped.
        # So, overlap of evec[k] with $|i_t, j_r>$ is just |evecs[k, i*resonator_dim + j]|
        # Simply split the basis axis into (i, j).
        ovlps = np.moveaxis(np.abs(evecs), -1, -2)
        ovlps = ovlps.reshape(*evecs.shape[:-2], *self.hilbert_dim[:-1], -1)
        return np.argmax(ovlps, axis=-1).astype(int)
