from __future__ import annotations

from functools import wraps
from io import BytesIO

from collections.abc import Callable, Sequence
from typing import Concatenate, ParamSpec, TypeVar, cast

from IPython.display import Image


import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image as PILImage

import numpy as np
from cycler import cycler
import h5py
from tqdm import tqdm

########################
# Helper functions
########################

def optional_figax(func: callable) -> callable:
    @wraps(func)
    def wrapper(*args, fig = None, ax = None, 
                w: float = 8.0, h: float | None = None, **kwargs):

        h = 0.4*w if h is None else h
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(w, h))
        return func(*args, fig=fig, ax=ax, **kwargs)
    return wrapper

def grid(n: int, nrows: int = 1, *, w: float = 3.0, h: float | None = None,
         sharexy: bool = False,**kwargs):

    h = w if h is None else h
    ncols = np.ceil(n / nrows)
    figsize = (w * ncols, h * nrows)
    if sharexy:
        kwargs['sharex'] = True
        kwargs['sharey'] = True

    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
    return fig, axs.flatten()

def read_from_file(filepath: str):
    """Read a class and associated data from file, without loading it into RAM.

    Contiguous numeric datasets are returned as read-only np.memmap arrays. Chunked
    datasets cannot be memory mapped (their chunks are scattered through the file), so
    they are returned as lazy h5py.Dataset handles that only read the slices you index.
    Small/scalar/non-numeric datasets are read eagerly.

    Parameters:
        filepath: Path to the file containing both raw data and the information needed
            to reinitialize our class

    Returns:
        data_dict: Dictionary of data that was passed to *merged* write_to_file at the time
    """

    def load_dataset(item):
        offset = item.id.get_offset()  # None unless contiguous and allocated
        if item.size == 0 or item.ndim == 0 or item.dtype.kind not in "biufc":
            return item[()]
        if offset is not None:
            return np.memmap(filepath, mode="r", dtype=item.dtype, shape=item.shape,
                             offset=offset, order="C")
        return item

    def load_hdf5_dict(group):
        """Recursively load HDF5 group/dataset structure back into a dict"""
        data_dict = {}

        for key in group.keys():
            item = group[key]
            if isinstance(item, h5py.Group):
                # It's a nested dict, recurse into it
                data_dict[key] = load_hdf5_dict(item)
            elif isinstance(item, h5py.Dataset):
                data_dict[key] = load_dataset(item)

        return data_dict

    # Not using a context manager: the file must stay open for the lazy h5py.Dataset
    # handles. It is closed once they are garbage collected.
    f = h5py.File(filepath, "r")
    return load_hdf5_dict(f)

class FreqConcat:
    """Several arrays joined along axis 0 (drive frequency), without reading them.

    The parts are np.memmap arrays or h5py.Datasets, e.g. one per frequency chunk of a
    run. Indexing reads only the frequencies it needs, in blocks of whole frequencies
    (`block` at a time), and applies the other indices in numpy. That is much faster
    than letting h5py select e.g. avg_excitation[:, :, 0, k]: its chunks hold all
    subsystems and branches of 4 frequencies, and the per-element selection ran at
    ~20 MB/s, against ~500 MB/s for whole blocks. Memory stays at about one block.

    The first index may be an integer or a slice (any step); the other indices are
    applied to each block.
    """

    def __init__(self, parts, block: int = 64):
        self.parts = list(parts)
        self.block = block
        self.edges = np.cumsum([0] + [part.shape[0] for part in self.parts])
        self.shape = (int(self.edges[-1]), *self.parts[0].shape[1:])
        self.ndim = len(self.shape)
        self.dtype = self.parts[0].dtype
        if any(part.shape[1:] != self.parts[0].shape[1:] for part in self.parts):
            raise ValueError("the parts differ in shape beyond the first axis")

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        first, rest = key[0], key[1:]
        if isinstance(first, (int, np.integer)):
            idx = int(first) % self.shape[0]
            part = np.searchsorted(self.edges, idx, side="right") - 1
            return np.asarray(self.parts[part][idx - self.edges[part]])[rest]
        if not isinstance(first, slice):
            raise TypeError("the first index must be an integer or a slice")
        idx = np.arange(self.shape[0])[first]
        pieces = []
        # read each needed block of each part once, in increasing order
        order = np.argsort(idx, kind="stable")
        sorted_idx = idx[order]
        for part, (lo, hi) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            local = sorted_idx[(sorted_idx >= lo) & (sorted_idx < hi)] - lo
            for b in range(0, len(local) and local.max() + 1, self.block):
                rows = local[(local >= b) & (local < b + self.block)]
                if len(rows) == 0:
                    continue
                stop = min(b + self.block, self.parts[part].shape[0])
                block = np.asarray(self.parts[part][b:stop])
                # index the block first (a view), then pick the rows (a copy of just the
                # result): the other order keeps a view into a copy of the whole block,
                # i.e. every block stays in memory
                pieces.append(block[(slice(None), *rest)][rows - b])
        out = np.concatenate(pieces, axis=0)
        # back to the requested order (e.g. a negative step)
        return out[np.argsort(order, kind="stable")]

    def __array__(self, dtype=None, copy=None):
        out = self[:]
        return out if dtype is None else out.astype(dtype)

########################
# gifit from Dynamiqs
########################
def gif_indices(nitems: int, nframes: int) -> np.ndarray:
    # generate indices for GIF frames
    if nframes < nitems:
        return np.linspace(0, nitems - 1, nframes, dtype=int)
    else:
        return np.arange(nitems)


T = TypeVar('T')
P = ParamSpec('P')

def gifit(
    plot_function: Callable[Concatenate[T, P], None],
) -> Callable[Concatenate[Sequence[T], P], Image]:
    """Adapted from Dynamiqs. 
    
    Transform a plot function into a new function that returns an animated GIF.

    This function takes a plot function that normally operates on a single input and
    returns a new function that creates a GIF from a sequence of inputs. The new
    function accepts two extra keyword arguments:

    - **gif_duration** _(float)_ -- GIF duration in seconds.
    - **fps** _(int)_ -- GIF frames per seconds.

    The new function returns an object of type `IPython.core.display.Image`,
    which automatically displays the GIF in Jupyter notebook environments (when the
    `Image` object is the last expression in a cell).

    ??? "Save GIF to a file"
        The returned GIF can be saved to a file with:

        ```
        with open('/path/to/file.gif').open('wb') as f:
            f.write(gif.data)
        ```

    Args:
        plot_function: Plot function which must take as first positional argument the
            input that will be sequenced over by the new function. It must create a
            matplotlib `Figure` object and not close it.

    Returns:
        A new function with the same signature as `plot_function` which accepts a
            sequence of inputs and returns a GIF by applying the original
            `plot_function` to each element in the sequence.
    """

    @wraps(plot_function)
    def wrapper(
        items: Sequence[T], *args, gif_duration: float = 5.0, fps: int = 10, **kwargs
    ) -> Image:
        nframes = int(gif_duration * fps)
        indices = gif_indices(len(items), nframes)

        frames = []
        for idx in tqdm(indices):
            plt.close()
            plot_function(items[idx], *args, **kwargs)  # plot frame
            canvas = cast(FigureCanvasAgg, plt.gcf().canvas)
            canvas.draw()  # ensure the figure is drawn
            frame = np.array(canvas.buffer_rgba())  # capture the RGBA buffer
            frames.append(frame)

        plt.close()

        # create a BytesIO object to save the GIF in memory
        gif_buffer = BytesIO()
        # duration per frame in ms, rescaled to account for eventual duplicate frames
        duration = int(1000 / fps * nframes / len(indices))
        pil_frames = [PILImage.fromarray(frame).convert('RGB') for frame in frames]
        pil_frames[0].save(
            gif_buffer,
            format='GIF',
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration,
            loop=0,
        )

        return Image(data=gif_buffer.getvalue(), format='gif')

    return wrapper

########################
# FloquetPlot class
########################

class FloquetPlot:
    def __init__(self, directory, filename,
                 use_tex=False, fontsize=12):
        """
        Inputs:
            directory : Directory of the result files
            filename  : Name of a result file (without .h5), or a list of names. A list
                        is joined along the drive frequency, in the order given, e.g. the
                        frequency chunks of one run (bif_ro_<job>_0, bif_ro_<job>_1, ...).
                        The files must share the photon numbers and chi, and their
                        frequencies must increase from one file to the next.
        """
        self.directory = directory
        self.filename = filename

        # Load data (lazily: memmaps or h5py datasets)
        filenames = [filename] if isinstance(filename, str) else list(filename)
        data_dicts = [read_from_file(f"{self.directory}/{name}.h5") for name in filenames]
        first = data_dicts[0]

        for name, d in zip(filenames[1:], data_dicts[1:]):
            if not (np.array_equal(d['drive_params']['photon_nums'], first['drive_params']['photon_nums'])
                    and d['static_params']['chi'] == first['static_params']['chi']):
                raise ValueError(f"{name} has different photon numbers or chi than {filenames[0]}")
        omega_rs = [np.asarray(d['drive_params']['omega_r_values']) for d in data_dicts]
        if not all(a[-1] < b[0] for a, b in zip(omega_rs[:-1], omega_rs[1:])):
            raise ValueError("the files' frequencies must increase from one file to the next")

        state_indices = [np.asarray(d['static_params']['state_indices']) for d in data_dicts]
        if any(not np.array_equal(si, state_indices[0]) for si in state_indices):
            raise ValueError("the files track different state indices")
        # product-state labels of the tracked states |0_t,0_r>, |1_t,0_r>, |0_t,1_r>, |1_t,1_r>
        self.state_indices = [int(i) for i in state_indices[0]]

        # FreqConcat also for a single file: it reads in fast, whole-frequency blocks
        def joined(key):
            return FreqConcat([d[key] for d in data_dicts])

        self.data = {
            'displaced_state_overlaps' : joined("displaced_state_overlaps"),
            'quasienergies'  : joined("quasienergies"),
            'avg_excitation' : joined("avg_excitation"),
        }

        self.chi = first['static_params']['chi'] # scalar
        self.photon_nums = first['drive_params']['photon_nums']  # Note: is an array
        self.omega_r = np.concatenate(omega_rs) # Note: is an array

        # Params and state labels
        self.hilbert_dim = first['avg_excitation'].shape[-1]
        self.lookup = np.arange(self.hilbert_dim)
        
        self._plot_style(use_tex=use_tex)
        self.fontsize = fontsize

    def _plot_style(self, use_tex=False):

        # Style+Color cycler
        color_cycler = cycler(plt.rcParams["axes.prop_cycle"])
        ls_cycler = cycler(ls=["-", "--", "-.", ":"])
        alpha_cycler = cycler(alpha=[1.0, 0.6, 0.2])
        lw_cycler = cycler(lw=[1.5,2.5,3.5,4.5])
        self.color_ls_alpha_cycler = lw_cycler * alpha_cycler * ls_cycler * color_cycler 

        plt.rc('xtick', direction='in') 
        plt.rc('xtick.major', width=0.75)
        plt.rc('xtick.minor', width=0.75)
        plt.rc('ytick', direction='in')
        plt.rc('ytick.major', width=0.75)
        plt.rc('ytick.minor', width=0.75)
        
        plt.rc('axes', unicode_minus = False, linewidth=0.5)
        plt.rc('figure.constrained_layout', use=True)

        if use_tex:
            plt.rc('font', family = 'serif')
            plt.rc('figure', dpi = 80)
            plt.rc('savefig', dpi = 100)
            plt.rc('text', usetex=True)
            plt.rc('mathtext', fontset = 'custom')

    @optional_figax
    def landscape(self, *, state_idx, 
                style='jaya_xu',
                omega_r_idx=-1, omega_r_lims = None,
                fig=None, ax=None, num_x_ticks=None, xticklabels=None,
                show_colorbar=True, colorbar_pad=0.0,
                interpolation="none", **kwargs):
        """
        Plot landscape plot. 
        Inputs:
            state_idx    : 0 = |g>, 1 = |e>
            style        : jaya_xu or blais
            omega_r_idx  : Drive frequency where we take a linecut
            omega_r_lims : Drive frequency limits
            fig, ax      : Figure and axis objects to plot on
        """
        if state_idx == 0:
            cmap = "Blues"
        elif state_idx == 1:
            cmap = "Reds"
        else:
            raise ValueError

        # NaN marks frequencies where the bare-parameter solve failed. imshow draws NaN in
        # the colormap's "bad" colour (transparent by default, which reads as white = best),
        # so set it to the colormap's darkest colour, i.e. maximally bad.
        cmap = plt.get_cmap(cmap).copy()
        cmap.set_bad(cmap(1.0))
    
        if style == 'jaya_xu':
            data = np.abs(self.data['displaced_state_overlaps'][:,:,state_idx].T)
            data = np.clip(1 - data ** 2, 0.0, 0.2)

        elif style == 'blais':
            # avg_excitation shape: (num_omega_r, num_photon_nums, 3, num_states)
            # where the second to last axis is [tmon, resonator, combined]
            # transmon (subsystem 0) excitation of the branch of the tracked state;
            # state_idx 0, 1 -> |0_t,0_r>, |1_t,0_r>, as for the overlaps
            data = self.data['avg_excitation'][:, :, 0, self.state_indices[state_idx]].T
            data = np.clip(data, 0, 3)

        else:
            raise ValueError('Unrecognized style. Valid ones are jaya_xu and blais')

        # X and Y axis
        xticks = (self.omega_r/(2. * np.pi))/(np.sqrt(8*20*0.2)) #self.omega_r/(2. * np.pi)
        yticks = np.abs(self.chi * self.photon_nums)/(2. * np.pi)
        num_x_pts = len(xticks)
        num_y_pts = len(yticks)

        # Plot data
        im = ax.imshow(data, origin="lower", cmap=cmap, interpolation=interpolation, aspect='auto')

        # Linecut
        if omega_r_idx >= 0:
            ax.axvline(omega_r_idx, color="grey", ls="--")

        # Title and axes
        if num_x_ticks is not None:
            xticklabel_locations = np.linspace(0, num_x_pts - 1, num_x_ticks, dtype=int, endpoint=True)
            xticklabels = np.around(xticks[xticklabel_locations], decimals=2)

        elif xticklabels is not None:
            xticklabels = np.asarray(xticklabels)
            xticklabels = np.around(xticklabels, decimals=2)

            # Nearest grid point; exact float equality misses e.g. 7.000000000000001 from linspace
            xticklabel_locations = np.array([np.argmin(np.abs(xticks - p)) for p in xticklabels])
        else:
            xticklabels = np.array([xticks[0]])
            xticklabels = np.concatenate([
                xticklabels, 
                np.arange(np.ceil(xticks[0]).astype(int), np.floor(xticks[-1]).astype(int))
            ])
            xticklabels = np.concatenate([
                xticklabels,
                np.array([xticks[-1]])
            ])
            xticklabels = np.around(xticklabels, decimals=2)
            
            xticklabel_locations = np.array([np.argmin(np.abs(xticks - p)) for p in xticklabels])

        ax.set_xticks(xticklabel_locations)
        ax.set_xticklabels(xticklabels.astype(str), fontsize=self.fontsize)
        yticklabel_locations = np.linspace(0, num_y_pts - 1, 3, dtype=int, endpoint=True)
        ax.set_yticks(yticklabel_locations)
        ax.set_yticklabels(np.array(np.around(yticks[yticklabel_locations], decimals=2), dtype=str),
                           fontsize=self.fontsize)
        ax.set_ylabel(r"$\Delta_{AC}$ [GHz]", fontsize=self.fontsize)
        ax.set_xlabel(r"$\omega_r$ [GHz]", fontsize=self.fontsize)

        if omega_r_lims is not None:
            ax.set_xlim(*omega_r_lims)

        if show_colorbar:
            colorbar = fig.colorbar(im, ax=ax, orientation='vertical', extend='max', 
                                    pad=colorbar_pad, shrink=0.9)
                                    
            if style == 'jaya_xu':
                colorbar.set_label(fr"$\Theta({state_idx}_t)$", fontsize=self.fontsize)
            elif style == 'blais':
                colorbar.set_label(fr"$\langle n_t \rangle$", fontsize=self.fontsize)
            colorbar.ax.tick_params(direction='out', labelsize=self.fontsize)

            # ticks = np.round(np.linspace(np.min(data), np.max(data), 3), decimals=3)
            ticks = np.round(np.linspace(np.nanmin(data), np.nanmax(data), 3), decimals=3)
            colorbar.set_ticks(ticks)

        return data,im

    @optional_figax
    def blais_branch(self, *, omega_r_idx, lookup_idxs=None, fig=None, ax=None):
        """
        Plot Blais-style branch analysis plot. 
        Inputs:
            omega_r_idx : Drive frequency where we take a linecut
            lookup_idxs : List of indices to highlight
            fig, ax     : Figure and axis objects to plot on
        """
        if omega_r_idx < 0:
            return

        if lookup_idxs is None:
            lookup_idxs = range(len(self.lookup))

        omega_r = self.omega_r[omega_r_idx]
        avg_excitation = self.data['avg_excitation'][omega_r_idx, :, :]
        
        zorder = 999
        sty_cycler = iter(cycler(self.color_ls_alpha_cycler))

        xdata = np.abs(self.chi * self.photon_nums)/(2. * np.pi)

        for idx, label in enumerate(self.lookup):
            if idx in lookup_idxs:
                sty = next(sty_cycler)
                if isinstance(label, np.int64) or isinstance(label, int):
                    label = fr"${label}$"
                else:
                    label = fr"${idx} = ({label[0]}_t, {label[1]}_r)$"
                sty['zorder'] = zorder
                sty['lw'] = 2.5
                zorder -= 1
            else:
                sty = {'color' : "#D9D9D9", 'ls':"-", 'alpha':0.6}
                label = None
                sty['zorder'] = idx

            ax.plot(xdata, avg_excitation[:, idx], label=label, **sty)

        ax.set_xlabel(r"$\Delta_{AC}$ [GHz]", fontsize = self.fontsize)
        ax.set_ylabel("Average excitation", fontsize = self.fontsize)
        ax.set_title("Branch analysis\n" + fr"($\omega_r$ = {omega_r/(2*np.pi):.3f} GHz)",
                     fontsize = self.fontsize)

    @optional_figax
    def qenergy(self, *, omega_r_idx, lookup_idxs=None, qenergy_lims=None, 
                fig=None, ax=None):
        """
        Plot quasienergies plot. 
        Inputs:
            omega_r_idx  : Drive frequency where we take a linecut
            lookup_idxs  : List of indices to highlight
            qenergy_lims : Y-limits for the quasienergies plot
            fig, ax      : Figure and axis objects to plot on
        """
        if omega_r_idx < 0:
            return

        if lookup_idxs is None:
            lookup_idxs = range(len(self.lookup))

        omega_r = self.omega_r[omega_r_idx]
        qenergies = self.data['quasienergies'][omega_r_idx, :, :]
    
        quasi_energy_max_min = omega_r/(4*np.pi)
        if qenergy_lims is None:
            qenergy_lims = (-1.1*quasi_energy_max_min, 1.1*quasi_energy_max_min)
        zorder = 999
        sty_cycler = iter(cycler(self.color_ls_alpha_cycler)) 

        # Helper to unwrap the quasienergy modulo L
        def unwrap_modulo(y, L = quasi_energy_max_min):
            y_unwrapped = np.copy(y)
            for i in range(1, len(y)):
                delta = y[i] - y[i - 1]
                if delta > 0.9*L:
                    y_unwrapped[i:] -= 2 * L
                elif delta < -0.9*L:
                    y_unwrapped[i:] += 2 * L
            return y_unwrapped

        for idx, label in enumerate(self.lookup):
            if idx in lookup_idxs:
                sty = next(sty_cycler)
                if isinstance(label, np.int64) or isinstance(label, int):
                    label = fr"${label}$"
                else:
                    label = fr"${idx} = ({label[0]}_t, {label[1]}_r)$"
                sty['zorder'] = zorder
                sty['lw'] = 2.5
                zorder -= 1
            else:
                sty = {'color' : "#D9D9D9", 'ls':"-", 'alpha':0.6}
                label = None
                sty['zorder'] = idx

            # Copy the quasienergy trace to the top and bottom of the plot
            for trace_copy in [-1,0,1]:
                ax.plot(
                    np.abs(self.chi * self.photon_nums)/(2. * np.pi),
                    (2*trace_copy*quasi_energy_max_min) + unwrap_modulo(qenergies[:,idx]/(2*np.pi)),
                    label= label if trace_copy==0 else None,
                    **sty,
                )

        ax.set_xlabel(r"$\Delta_{AC}$ [GHz]", fontsize = self.fontsize)
        ax.set_ylabel("Quasienergy [GHz]", fontsize = self.fontsize)
        ax.set_ylim(*qenergy_lims)
        ax.axhline(y=quasi_energy_max_min, color='black', linestyle='--', linewidth=2, zorder=1000)
        ax.axhline(y=-quasi_energy_max_min, color='black', linestyle='--', linewidth=2, zorder=1000)
        ax.set_title("Quasienergies\n" + fr"($\omega_r$ = {omega_r/(2*np.pi):.3f} GHz)",
                     fontsize = self.fontsize)

    def landscape_and_cross_section(self, *, omega_r_idx,
                                    style = 'jaya_xu',
                                    omega_r_lims = None, num_x_ticks=7,
                                    qenergy_lims=None,        
                                    lookup_idxs=None, save=False, figsize=(8.0,9.0),
                                    fig=None, axs=None, title=""):
                
        if (fig is None) and (axs is None):
            if omega_r_idx >= 0:
                fig = plt.figure(figsize=figsize)
                gs = gridspec.GridSpec(3, 2, height_ratios=[1, 1, 1], hspace=0.05, figure=fig)
                axs = [fig.add_subplot(gs[0, :]),  # First row spans both columns
                       fig.add_subplot(gs[1, :]),  # Second row spans both columns
                       fig.add_subplot(gs[2, 0]),  # Third row, first column
                       fig.add_subplot(gs[2, 1])]  # Third row, second column
            else:
                fig, axs = plt.subplots(2,1,figsize=(figsize[0], 0.7*figsize[1]))
                axs = axs.flatten()

        elif (fig is not None) and (axs is not None):
            if omega_r_idx >= 0:
                assert len(axs)==4, f"Provided axs of length {len(axs)}. Must be of length 4"
            else:
                assert len(axs)==2, f"Provided axs of length {len(axs)}. Must be of length 2"
        
        else:
            raise ValueError("Provide both fig and axs, or neither")

        self.landscape(state_idx=0, style=style, omega_r_idx=omega_r_idx, 
                       fig=fig, ax=axs[0],
                       omega_r_lims=omega_r_lims, num_x_ticks=num_x_ticks, colorbar_pad=-0.05)
        self.landscape(state_idx=1, style=style, omega_r_idx=omega_r_idx, 
                       fig=fig, ax=axs[1],
                       omega_r_lims=omega_r_lims, num_x_ticks=num_x_ticks, colorbar_pad=-0.05)

        axs[0].set_xticklabels([])
        axs[0].set_xlabel(None)

        if omega_r_idx >= 0:
            self.blais_branch(omega_r_idx=omega_r_idx, lookup_idxs=lookup_idxs, 
                            fig=fig, ax=axs[2])
            self.qenergy(omega_r_idx=omega_r_idx, lookup_idxs=lookup_idxs, 
                        qenergy_lims=qenergy_lims, fig=fig, ax=axs[3])

            # Share a single legend for the last two plots
            handles, labels = axs[2].get_legend_handles_labels()
            axs[3].legend(handles, labels, bbox_to_anchor=(1, 1))

        if title != "":
            fig.suptitle(title, fontsize = 1.5 * self.fontsize)

        if save:
            plt.savefig(f"{self.directory}/omega_r_idx={omega_r_idx}.pdf", bbox_inches="tight")
