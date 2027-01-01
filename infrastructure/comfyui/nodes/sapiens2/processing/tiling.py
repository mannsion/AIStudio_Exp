"""Where Sapiens2's 1024 x 768 windows sit on a picture whose long edge is worked at `size`.

Sapiens2 1B and 5B are trained at 1024 x 768 (height x width). A picture is resized so its long edge is `size`, then
covered by windows of exactly that size, evenly spaced with at least `OVERLAP` of the window shared between neighbours.
An edge shorter than its window gets one window, centred with black padding on both sides, as Sapiens2's own test
pipeline pads (`NormalResizePadImage`, pad value 0; the padding before is `(window - length) // 2`). Neighbouring
predictions are blended with weights that ramp linearly across the shared band, so no seam is left.
"""

from dataclasses import dataclass
import math

import torch

WINDOW = (1024, 768)
OVERLAP = 0.25
MIN_SIZE = 1024
MAX_SIZE = 8192


@dataclass(frozen=True)
class Window:
    """One window: `top`/`left` may be negative when the picture is shorter than the window on that axis (padding)."""

    top: int
    left: int


@dataclass(frozen=True)
class TilePlan:
    height: int
    width: int
    windows: tuple
    overlap: tuple


def working_size(height, width, size):
    """The picture's size with its long edge at `size`, the aspect kept (each edge at least one pixel)."""
    if not isinstance(size, int) or isinstance(size, bool) or not MIN_SIZE <= size <= MAX_SIZE:
        raise ValueError(f"size must be an integer from {MIN_SIZE} to {MAX_SIZE}.")
    if height < 1 or width < 1:
        raise ValueError("The picture is empty.")
    scale = size / max(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


def axis_starts(length, window, overlap):
    """Window starts along one axis: centred with padding when it fits, else evenly spread from edge to edge."""
    if length <= window:
        return (-((window - length) // 2),)
    step = window - overlap
    count = math.ceil((length - window) / step) + 1
    return tuple(round(index * (length - window) / (count - 1)) for index in range(count))


def plan_tiles(height, width, size):
    """The working size and every window over it, rows first."""
    work_height, work_width = working_size(height, width, size)
    overlap = tuple(int(window * OVERLAP) for window in WINDOW)
    rows = axis_starts(work_height, WINDOW[0], overlap[0])
    columns = axis_starts(work_width, WINDOW[1], overlap[1])
    windows = tuple(Window(top, left) for top in rows for left in columns)
    return TilePlan(work_height, work_width, windows, overlap)


def axis_ramp(window, ramp, single):
    """Blend weight along one axis of a window: 1 inside, falling linearly to near 0 over `ramp` pixels at each end."""
    if single or ramp <= 0:
        return torch.ones(window)
    index = torch.arange(window, dtype=torch.float32) + 0.5
    return torch.minimum(torch.ones(window), torch.minimum(index / ramp, (window - index) / ramp))


def window_weights(plan):
    """The 2-D blend weight of a window (H x W), the same for every window of the plan."""
    single_row = len({window.top for window in plan.windows}) == 1
    single_column = len({window.left for window in plan.windows}) == 1
    rows = axis_ramp(WINDOW[0], plan.overlap[0], single_row)
    columns = axis_ramp(WINDOW[1], plan.overlap[1], single_column)
    return rows[:, None] * columns[None, :]


def window_span(start, window, length):
    """The picture's span [source_from, source_to) a window covers and where it sits inside the window."""
    source_from = max(start, 0)
    source_to = min(start + window, length)
    return source_from, source_to, source_from - start, source_to - start


def cut_window(picture, window):
    """The window's pixels of a C x H x W picture, padded with 0 (black before normalisation) outside it."""
    channels, height, width = picture.shape
    tile = picture.new_zeros((channels, WINDOW[0], WINDOW[1]))
    top_from, top_to, inner_top, inner_bottom = window_span(window.top, WINDOW[0], height)
    left_from, left_to, inner_left, inner_right = window_span(window.left, WINDOW[1], width)
    tile[:, inner_top:inner_bottom, inner_left:inner_right] = picture[:, top_from:top_to, left_from:left_to]
    return tile


def add_window(total, weight_total, prediction, weights, window):
    """Accumulate one window's C x WINDOW prediction into the C x H x W running sums, dropping its padding."""
    _, height, width = total.shape
    top_from, top_to, inner_top, inner_bottom = window_span(window.top, WINDOW[0], height)
    left_from, left_to, inner_left, inner_right = window_span(window.left, WINDOW[1], width)
    weight = weights[inner_top:inner_bottom, inner_left:inner_right].to(total)
    total[:, top_from:top_to, left_from:left_to] += prediction[:, inner_top:inner_bottom, inner_left:inner_right] * weight
    weight_total[:, top_from:top_to, left_from:left_to] += weight
