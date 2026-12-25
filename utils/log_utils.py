import contextlib
import os
import tempfile
import time
from collections import defaultdict
from datetime import datetime

import absl.flags as flags
import ml_collections
import numpy as np
import wandb
from PIL import Image, ImageEnhance


class Timer:
    """Accumulate the wall-clock time spent in named sections of code (`with timer('name'): ...`).

    JAX dispatches computations asynchronously, so a timed section must wait for its results (e.g., with
    `jax.block_until_ready`) for its time to be attributed to it.
    """

    def __init__(self, names=()):
        # Start the given names at zero, so that they are logged (e.g., as CSV columns) before they are first timed.
        self.totals = defaultdict(float, {name: 0.0 for name in names})

    @contextlib.contextmanager
    def __call__(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.totals[name] += time.perf_counter() - start


def save_timing_plot(totals, total_time, path, title):
    """Save a bar graph of the wall-clock time of each timed section (and the untimed rest of `total_time`)."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = list(totals) + ['other (untimed)']
    seconds = list(totals.values()) + [max(total_time - sum(totals.values()), 0.0)]
    hours = [s / 3600 for s in seconds]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, hours)
    # Label each bar with its share of the total time.
    ax.bar_label(bars, labels=[f'{100 * s / total_time:.1f}%' for s in seconds], padding=2)
    ax.margins(y=0.1)  # Room for the labels above the bars.
    ax.set_title(title)
    ax.set_xlabel('Section of the training loop')
    ax.set_ylabel('Wall-clock time (hours)')
    ax.tick_params(axis='x', labelrotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


class CsvLogger:
    """CSV logger for logging metrics to a CSV file."""

    def __init__(self, path):
        self.path = path
        self.header = None
        self.file = None
        self.disallowed_types = (wandb.Image, wandb.Video, wandb.Histogram)

    def log(self, row, step):
        row['step'] = step
        if self.file is None:
            self.file = open(self.path, 'w')
            if self.header is None:
                self.header = [k for k, v in row.items() if not isinstance(v, self.disallowed_types)]
                self.file.write(','.join(self.header) + '\n')
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(','.join([str(filtered_row.get(k, '')) for k in self.header]) + '\n')
        else:
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(','.join([str(filtered_row.get(k, '')) for k in self.header]) + '\n')
        self.file.flush()

    def prefill(self, src_path, max_step):
        """Start this log with the header and the rows with step <= `max_step` of another CSV log, `src_path`.

        Used when resuming from a checkpoint, so that the new log also covers the steps before it. Later rows use the
        header of `src_path`. Returns the steps of the copied rows.
        """
        with open(src_path, 'r') as f:
            lines = f.read().splitlines()
        header = lines[0].split(',')
        assert header[-1] == 'step', f'The last column of {src_path} is not the step.'
        rows = [line for line in lines[1:] if line and int(line.rsplit(',', 1)[1]) <= max_step]
        self.header = header
        self.file = open(self.path, 'w')
        self.file.write('\n'.join([lines[0], *rows]) + '\n')
        self.file.flush()
        return [int(line.rsplit(',', 1)[1]) for line in rows]

    def close(self):
        if self.file is not None:
            self.file.close()


def get_exp_name(seed):
    """Return the experiment name."""
    parts = [datetime.now().strftime('%Y%m%d_%H%M%S')]
    if 'SLURM_JOB_ID' in os.environ:
        parts.append(f'job{os.environ["SLURM_JOB_ID"]}')
    parts.append(f'sd{seed:03d}')
    return '_'.join(parts)


def get_flag_dict():
    """Return the dictionary of flags."""
    flag_dict = {k: getattr(flags.FLAGS, k) for k in flags.FLAGS if '.' not in k}
    for k in flag_dict:
        if isinstance(flag_dict[k], ml_collections.ConfigDict):
            flag_dict[k] = flag_dict[k].to_dict()
    return flag_dict


def setup_wandb(
    entity=None,
    project='project',
    group=None,
    name=None,
    mode='online',
):
    """Set up Weights & Biases for logging."""
    wandb_output_dir = tempfile.mkdtemp()
    # W&B tags must be at most 64 characters (groups can be longer), so longer groups are not added as tags.
    tags = [group] if group is not None and len(group) <= 64 else None

    init_kwargs = dict(
        config=get_flag_dict(),
        project=project,
        entity=entity,
        tags=tags,
        group=group,
        dir=wandb_output_dir,
        name=name,
        mode=mode,
        save_code=True,
    )

    # When it starts, W&B creates and deletes a small temporary directory. On a network file system (e.g., with TMPDIR on
    # NFS), deleting it sometimes fails with "Directory not empty" and crashes the job, so use the node's memory instead.
    default_tempdir = tempfile.tempdir
    if os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK):
        tempfile.tempdir = '/dev/shm'
    try:
        run = wandb.init(**init_kwargs)
    finally:
        tempfile.tempdir = default_tempdir

    return run


def reshape_video(v, n_cols=None):
    """Helper function to reshape videos."""
    if v.ndim == 4:
        v = v[None,]

    _, t, h, w, c = v.shape

    if n_cols is None:
        # Set n_cols to the square root of the number of videos.
        n_cols = np.ceil(np.sqrt(v.shape[0])).astype(int)
    if v.shape[0] % n_cols != 0:
        len_addition = n_cols - v.shape[0] % n_cols
        v = np.concatenate((v, np.zeros(shape=(len_addition, t, h, w, c))), axis=0)
    n_rows = v.shape[0] // n_cols

    v = np.reshape(v, newshape=(n_rows, n_cols, t, h, w, c))
    v = np.transpose(v, axes=(2, 5, 0, 3, 1, 4))
    v = np.reshape(v, newshape=(t, c, n_rows * h, n_cols * w))

    return v


def get_wandb_video(renders=None, n_cols=None, fps=15):
    """Return a Weights & Biases video.

    It takes a list of videos and reshapes them into a single video with the specified number of columns.

    Args:
        renders: List of videos. Each video should be a numpy array of shape (t, h, w, c).
        n_cols: Number of columns for the reshaped video. If None, it is set to the square root of the number of videos.
    """
    # Pad videos to the same length.
    max_length = max([len(render) for render in renders])
    for i, render in enumerate(renders):
        assert render.dtype == np.uint8

        # Decrease brightness of the padded frames.
        final_frame = render[-1]
        final_image = Image.fromarray(final_frame)
        enhancer = ImageEnhance.Brightness(final_image)
        final_image = enhancer.enhance(0.5)
        final_frame = np.array(final_image)

        pad = np.repeat(final_frame[np.newaxis, ...], max_length - len(render), axis=0)
        renders[i] = np.concatenate([render, pad], axis=0)

        # Add borders.
        renders[i] = np.pad(renders[i], ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant', constant_values=0)
    renders = np.array(renders)  # (n, t, h, w, c)

    renders = reshape_video(renders, n_cols)  # (t, c, nr * h, nc * w)

    return wandb.Video(renders, fps=fps, format='mp4')
