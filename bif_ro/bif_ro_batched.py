import os

# Must be set before jax is imported.
# JAX would otherwise reserve 75% of GPU memory up front, which also costs several GB
# of host RAM.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import resource
import time
from pathlib import Path

import jax
import numpy as np

import floquet as ft
from floquet.utils.file_io import open_h5_for_writing, write_datasets

from bif_ro_floquet import BifurcationROAnalysis
from bif_ro_model import BifurcationROSystem
from params import params, tpi

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bifurcation readout Floquet simulation")

    # The physics parameters are in params.py
    p.add_argument("--omega_r_ghz", type=float, nargs=3, default=None,
                   metavar=("MIN", "MAX", "NUM"),
                   help="override params.py's resonator frequencies with linspace(MIN, MAX, NUM) GHz")
    p.add_argument("--photon_nums", type=float, nargs=2, default=None, metavar=("MAX", "NUM"),
                   help="override params.py's photon numbers with linspace(0, MAX, NUM)")
    p.add_argument("--resonator_dim", type=int, default=None,
                   help="override params.py's resonator truncation")
    p.add_argument("--transmon_dim", type=int, default=None,
                   help="override params.py's transmon truncation")

    # run one of several independent chunks of the resonator frequencies
    p.add_argument("--num_freq_chunks", type=int, default=1,
                   help="split the resonator frequencies into this many contiguous chunks")
    p.add_argument("--freq_chunk", type=int, default=0,
                   help="index of the chunk to run (0-based), e.g. the SLURM array task id")
    p.add_argument("--setup_only", type=int, default=0,
                   help="flag to only solve for the system parameters, save them and stop")

    # drive frequency batches
    p.add_argument("--freqs_per_batch", type=int, required=True,
                   help="number of drive frequencies per batch")

    # Floquet analysis options
    p.add_argument("--amp_chunk", type=int, default=4,
                   help="number of drive amplitudes solved at once on the GPU")
    p.add_argument("--fit_cutoff", type=int, default=8,
                   help="maximum total order of the displaced state fit polynomial")
    p.add_argument("--diff_width", type=int, default=3,
                   help="amplitude steps over which a jump in the transmon excitation is detected")
    p.add_argument("--excitation_change", type=float, default=1.2,
                   help="rise in the transmon excitation over diff_width steps that counts as a jump")
    p.add_argument("--max_steps", type=int, default=30_000,
                   help="max steps for the sesolve")
    p.add_argument("--fit_freq_chunk", type=int, default=100,
                   help="number of drive frequencies per chunk for the online fit over the full range")
    p.add_argument("--keep_floquet_modes", type=int, default=0,
                   help="flag to save the tracked (initial) and identified (final) Floquet modes in the final file")

    # files
    p.add_argument("--work_dir", type=Path, required=True,
                   help="node-local directory for the temporary and final files")
    p.add_argument("--output_name", type=str, required=True,
                   help="name of the final output file")
    return p.parse_args()


def memory_report() -> str:
    """Host RSS (now and peak) and GPU memory (in use and peak), for the log."""
    rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # kB on Linux
    report = f"host RSS {rss:.1f} GB (peak {rss_peak:.1f} GB)"
    stats = jax.devices()[0].memory_stats()
    if stats:
        report += (f", GPU {stats['bytes_in_use'] / 1e9:.1f} GB "
                   f"(peak {stats.get('peak_bytes_in_use', 0) / 1e9:.1f} GB)")
    return report


def frequency_batches(num_freqs: int, freqs_per_batch: int) -> list[slice]:
    """Split the frequency indices into batches. The last batch has any remaining
    unequally split points. This will cost at most one extra JAX compile.
    """
    # Validate that we have fewer freqs per batch than the total number of freqs
    if not 0 < freqs_per_batch <= num_freqs:
        raise ValueError("need 0 < freqs_per_batch <= num_freqs")

    num_batches = num_freqs // freqs_per_batch
    edges = [b * freqs_per_batch for b in range(num_batches)] + [num_freqs]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def main() -> None:
    args = parse_args()
    t_start = time.time()
    if args.omega_r_ghz is not None:
        lo, hi, num = args.omega_r_ghz
        params["omega_r_values"] = tpi * np.linspace(lo, hi, int(num))
    if args.photon_nums is not None:
        nbar_max, num = args.photon_nums
        params["photon_nums"] = np.linspace(0, nbar_max, int(num))
    if args.resonator_dim is not None:
        params["resonator_dim"] = args.resonator_dim
    if args.transmon_dim is not None:
        params["transmon_dim"] = args.transmon_dim

    # Contiguous chunk of the frequency grid. Each chunk is an independent run: its own
    # parameter solve, fit and output file. The chunks of one grid together cover it.
    if not 0 <= args.freq_chunk < args.num_freq_chunks:
        raise ValueError("need 0 <= freq_chunk < num_freq_chunks")
    all_omega_r = params["omega_r_values"]
    params["omega_r_values"] = np.array_split(all_omega_r, args.num_freq_chunks)[args.freq_chunk]
    if args.num_freq_chunks > 1:
        print(f"frequency chunk {args.freq_chunk + 1} of {args.num_freq_chunks}: "
              f"{len(params['omega_r_values'])} of {len(all_omega_r)} frequencies", flush=True)

    # Build the system: solve for the bare parameters at every resonator frequency
    system = BifurcationROSystem(**params)
    subsystem_dims = system.hilbert_dim[:-1]
    print(f"system set up in {time.time() - t_start:.1f} s | {memory_report()}", flush=True)
    ok = system.param_solve_ok
    print(f"\t parameter solve accepted at {np.count_nonzero(ok)} of {len(ok)} frequencies; "
          f"g/2pi = {system.g_optimized[ok].min() / tpi:.3f} to {system.g_optimized[ok].max() / tpi:.3f} GHz, "
          f"bare K/2pi = {system.kerr_optimized[ok].min() / tpi * 1e3:.4f} to "
          f"{system.kerr_optimized[ok].max() / tpi * 1e3:.4f} MHz", flush=True)

    # Compare the dressed parameters to the targets (first resonator frequency)
    omega_q, omega_r, alpha_q, kerr, chi = system.dressed_parameters[0] / tpi
    print(
        f"Dressed parameters at omega_r/2pi = {system.omega_r_values[0] / tpi:.3f} GHz \n"
        f"\t omega_q = {omega_q:.6f} GHz, alpha_q = {alpha_q:.6f} GHz \n"
        f"\t omega_r = {omega_r:.6f} GHz (target {system.omega_r_values[0] / tpi:.6f}) \n"
        f"\t Kerr    = {kerr:.6f} GHz (target {params['K'] / tpi:.6f}) \n"
        f"\t chi     = {chi:.6f} GHz (target {params['chi'] / tpi:.6f}) \n",
        flush=True,
    )

    # Track |0_t, 0_r>, |1_t, 0_r>, |0_t, 1_r>, |1_t, 1_r>. The model labels the dressed
    # states by product states, with index i * resonator_dim + j.
    state_indices = np.ravel_multi_index(([0, 1, 0, 1], [0, 0, 1, 1]), subsystem_dims).tolist()

    # split freq grid into batches
    batch_slices = frequency_batches(len(system.omega_d_values), args.freqs_per_batch)
    num_batches = len(batch_slices)

    # size of the axes
    n_freq, n_amp = system.drive_amplitudes.shape[1], system.drive_amplitudes.shape[0]
    n_states, hilbert_dim = len(state_indices), system.hilbert_dim[-1]
    n_excitations = len(subsystem_dims) + 1  # transmon, resonator, composite
    n_freq_per_batch = args.freqs_per_batch
    print(
        f"Bifurcation readout: hilbert_dim = {subsystem_dims} -> {hilbert_dim} \n"
        f"\t omega_r/2pi = {system.omega_r_values[0] / tpi:.3f}:{system.omega_r_values[-1] / tpi:.3f}:{n_freq} GHz \n"
        f"\t   {num_batches} batches "
        f"(sizes: {sorted({sl.stop - sl.start for sl in batch_slices})}) \n"
        f"\t photon numbers = {params['photon_nums'][0]:.3f}:{params['photon_nums'][-1]:.3f}:{n_amp} \n"
        f"\t state indices = {state_indices} \n"
        f"\t overall {n_freq * n_amp:,} points\n",
        flush=True,
    )

    # Floquet options. The last two reproduce the fit of the original (CPU) bif_ro code.
    options = ft.Options(
        fit_cutoff=args.fit_cutoff,
        max_steps=args.max_steps,
        amp_chunk=args.amp_chunk,
        fit_freq_chunk=args.fit_freq_chunk,
        fit_include_max_amp_order=True,
        fit_drop_outliers=False,
    )

    # Creating working directory, path to store final results and to store the temp ones
    args.work_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.work_dir / args.output_name
    scratch_path = args.work_dir / "scratch.h5"

    # H5 datasets
    def new_dataset(format: str, dtype: str = "f8") -> dict:
        match format:
            case "overlaps"    : shape = (n_freq, n_amp, n_states)
            case "scalars"     : shape = (n_freq, n_amp, hilbert_dim)
            case "excitations" : shape = (n_freq, n_amp, n_excitations, hilbert_dim)
            case "states"      : shape = (n_freq, n_amp, n_states, hilbert_dim)
        return {"shape": shape, "dtype": dtype, "chunks": (n_freq_per_batch, *shape[1:])}

    result_datasets = {
        "quasienergies": new_dataset("scalars"),
        "avg_excitation": new_dataset("excitations"),
        "mask": new_dataset("overlaps", "bool"),
        "displaced_state_overlaps": new_dataset("overlaps"),
    }
    scratch_datasets = {}

    # The fit needs the tracked modes, so they are kept in scratch, or written to the
    # final file directly (with the identified modes of the final pass), if specified
    if args.keep_floquet_modes:
        result_datasets["floquet_modes_initial"] = new_dataset("states", "c16")
        result_datasets["floquet_modes_final"] = new_dataset("states", "c16")
    else:
        scratch_datasets["floquet_modes_initial"] = new_dataset("states", "c16")

    # A setup-only run saves just the parameters below
    if args.setup_only:
        result_datasets, scratch_datasets = {}, {}

    # save the parameters
    static_params = {
        "state_indices": state_indices,
        "subsystem_dims": subsystem_dims,
        "num_batches": num_batches,
        "freqs_per_batch": n_freq_per_batch,
        "freq_chunk": args.freq_chunk,
        "num_freq_chunks": args.num_freq_chunks,
    } | {k: v for k, v in params.items() if k not in ("omega_r_values", "photon_nums")}
    drive_params = {
        "omega_r_values": system.omega_r_values,
        "omega_d_values": system.omega_d_values,
        "photon_nums": params["photon_nums"],
        "stark_shifts": system.stark_shifts,
        "drive_amplitudes": system.drive_amplitudes,
    }
    system_params = {
        "omega_r_optimized": system.omega_r_optimized,
        "kerr_optimized": system.kerr_optimized,
        "g_optimized": system.g_optimized,
        "undriven_evals": system.undriven_evals,
        "assignment_idxs": system.assignment_idxs,
        "dressed_parameters": system.dressed_parameters,
        "param_solve_ok": system.param_solve_ok,
        "param_residuals": system.param_residuals,
    }

    # Open two files, one for the results and another as scratch
    with (
        open_h5_for_writing(result_path, empty_datasets=result_datasets) as result_file,
        open_h5_for_writing(scratch_path, empty_datasets=scratch_datasets) as scratch_file,
    ):
        # get the file to save the modes
        modes_file = result_file if args.keep_floquet_modes else scratch_file

        # save the params to the final results file
        write_datasets(result_file.create_group("drive_params"), drive_params)
        write_datasets(result_file.create_group("static_params"), static_params)
        write_datasets(result_file.create_group("system_params"), system_params)
        write_datasets(
            result_file.create_group("args"),
            {k: str(v) if isinstance(v, Path) or v is None else v for k, v in vars(args).items()},
        )

        if not args.setup_only:
            analysis = BifurcationROAnalysis(
                system, state_indices, options,
                diff_width=args.diff_width, excitation_change=args.excitation_change,
            )
            analysis.run(batch_slices, result_file, modes_file, report=memory_report)

    scratch_path.unlink()
    print(f"finished in {(time.time() - t_start) / 60:.1f} min -> {result_path} "
          f"| {memory_report()}", flush=True)


if __name__ == "__main__":
    main()
