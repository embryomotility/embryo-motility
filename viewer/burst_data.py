"""
Keyboard-driven OpenCV viewer for inspecting a 5D numpy array:
    [num_rois, num_bursts, burst_size, H, W]

Usage:
    python viewer/burst_data.py --array path/to/array.npy
"""

import argparse
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
DISPLAY_SIZE = 400          # frame is upscaled to this (square, INTER_NEAREST)
INFO_PANEL_HEIGHT = 50      # pixels for top info text area
TIMELINE_HEIGHT = 30        # pixels for burst timeline bar
KEYMAP_HEIGHT = 30          # pixels for keymap bar at bottom

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1

COLOR_BG = (30, 30, 30)             # dark background
COLOR_TEXT = (220, 220, 220)        # light text
COLOR_CURSOR = (0, 200, 0)          # green timeline cursor
COLOR_TIMELINE_BG = (60, 60, 60)    # timeline background
COLOR_TIMELINE_FG = (120, 120, 120) # timeline tick marks
COLOR_KEYMAP_BG = (20, 20, 20)      # keymap bar background

# ---------------------------------------------------------------------------
# Keybindings (change here to remap)
# ---------------------------------------------------------------------------
KEY_PREV_ROI   = ord('k')   # previous embryo ROI
KEY_NEXT_ROI   = ord('j')   # next embryo ROI
KEY_PREV_BURST = ord('h')   # previous burst
KEY_NEXT_BURST = ord('l')   # next burst
KEY_PREV_FRAME = ord('a')   # previous frame within burst
KEY_NEXT_FRAME = ord('d')   # next frame within burst
KEY_QUIT       = ord('q')   # quit

KEYMAP_LABEL = (
    "j/k: ROI  h/l: burst  a/d: frame  q: quit"
)

# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Percentile-stretch (1, 99) to uint8."""
    lo, hi = np.percentile(frame, (1, 99))
    if hi == lo:
        return np.zeros_like(frame, dtype=np.uint8)
    stretched = np.clip((frame.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return (stretched * 255).astype(np.uint8)


def _make_info_panel(width: int, state: dict, shape: tuple) -> np.ndarray:
    num_rois, num_bursts, burst_size = shape[:3]
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)

    roi_txt = f"ROI: {state['roi_idx']:04d} ({state['roi_idx']}/{num_rois - 1})"
    burst_txt = f"Burst: {state['burst_idx']}/{num_bursts - 1}"
    frame_txt = f"Frame: {state['frame_idx']}/{burst_size - 1}"

    line1 = f"{roi_txt}  |  {burst_txt}"
    line2 = frame_txt

    cv2.putText(panel, line1, (8, 17), FONT, FONT_SCALE, COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line2, (8, 38), FONT, FONT_SCALE, COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    return panel


def _make_frame_panel(array: np.ndarray, state: dict, masks: np.ndarray | None = None) -> np.ndarray:
    raw = np.asarray(array[state['roi_idx'], state['burst_idx'], state['frame_idx']])
    if masks is not None:
        raw = raw * masks[state['roi_idx']]
    gray = _normalize_frame(raw)
    upscaled = cv2.resize(gray, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(upscaled, cv2.COLOR_GRAY2BGR)


def _make_timeline_panel(width: int, state: dict, num_bursts: int) -> np.ndarray:
    panel = np.full((TIMELINE_HEIGHT, width, 3), COLOR_TIMELINE_BG, dtype=np.uint8)

    # Draw tick marks for each burst
    for i in range(num_bursts):
        x = int(i / max(num_bursts - 1, 1) * (width - 1))
        cv2.line(panel, (x, TIMELINE_HEIGHT // 2), (x, TIMELINE_HEIGHT - 4), COLOR_TIMELINE_FG, 1)

    # Draw green triangle cursor at current burst
    cx = int(state['burst_idx'] / max(num_bursts - 1, 1) * (width - 1))
    tri_pts = np.array([
        [cx, 2],
        [cx - 5, TIMELINE_HEIGHT - 5],
        [cx + 5, TIMELINE_HEIGHT - 5],
    ], dtype=np.int32)
    cv2.fillPoly(panel, [tri_pts], COLOR_CURSOR)

    return panel


def _make_keymap_panel(width: int) -> np.ndarray:
    panel = np.full((KEYMAP_HEIGHT, width, 3), COLOR_KEYMAP_BG, dtype=np.uint8)
    cv2.putText(panel, KEYMAP_LABEL, (8, 20), FONT, FONT_SCALE, COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    return panel


def render_window(array: np.ndarray, state: dict, masks: np.ndarray | None = None) -> np.ndarray:
    """Pure render function: state → canvas numpy array (BGR)."""
    shape = array.shape  # (num_rois, num_bursts, burst_size, H, W)
    num_rois, num_bursts, burst_size = shape[:3]
    width = DISPLAY_SIZE

    info_panel     = _make_info_panel(width, state, shape)
    frame_panel    = _make_frame_panel(array, state, masks)
    timeline_panel = _make_timeline_panel(width, state, num_bursts)
    keymap_panel   = _make_keymap_panel(width)

    canvas = np.concatenate([info_panel, frame_panel, timeline_panel, keymap_panel], axis=0)
    return canvas

# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

def update_state(state: dict, key: int, shape: tuple, roi_memory: dict) -> dict:
    num_rois, num_bursts, burst_size = shape[:3]
    r, b, f = state['roi_idx'], state['burst_idx'], state['frame_idx']

    if key == KEY_NEXT_FRAME:
        f += 1
        if f >= burst_size:
            f = 0
            b = (b + 1) % num_bursts
    elif key == KEY_PREV_FRAME:
        f -= 1
        if f < 0:
            b = (b - 1) % num_bursts
            f = burst_size - 1
    elif key == KEY_NEXT_BURST:
        b = (b + 1) % num_bursts
        f = 0
    elif key == KEY_PREV_BURST:
        b = (b - 1) % num_bursts
        f = 0
    elif key in (KEY_NEXT_ROI, KEY_PREV_ROI):
        roi_memory[r] = (b, f)
        r = (r + 1) % num_rois if key == KEY_NEXT_ROI else (r - 1) % num_rois
        b, f = roi_memory.get(r, (0, 0))

    return {'roi_idx': r, 'burst_idx': b, 'frame_idx': f}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Burst data viewer")
    parser.add_argument("--array", required=True, help="Path to .npy file with shape [num_rois, num_bursts, burst_size, H, W]")
    parser.add_argument("--masks", default=None, help="Path to .npy binary mask array with shape [num_rois, H, W]")
    args = parser.parse_args()

    try:
        array = np.load(args.array, mmap_mode='r')
    except FileNotFoundError:
        print(f"Error: file not found: {args.array}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded array: shape={array.shape}  dtype={array.dtype}")

    if array.ndim != 5:
        print(
            f"Error: expected 5D array [num_rois, num_bursts, burst_size, H, W], "
            f"got shape {array.shape}",
            file=sys.stderr,
        )
        sys.exit(1)

    masks = None
    if args.masks is not None:
        try:
            masks = np.load(args.masks, mmap_mode='r')
        except FileNotFoundError:
            print(f"Error: masks file not found: {args.masks}", file=sys.stderr)
            sys.exit(1)

        print(f"Loaded masks: shape={masks.shape}  dtype={masks.dtype}")

        if masks.ndim != 3:
            print(
                f"Error: expected 3D mask array [num_rois, H, W], got shape {masks.shape}",
                file=sys.stderr,
            )
            sys.exit(1)

        if masks.shape[0] != array.shape[0]:
            print(
                f"Error: masks num_rois ({masks.shape[0]}) does not match array num_rois ({array.shape[0]})",
                file=sys.stderr,
            )
            sys.exit(1)

    state = {'roi_idx': 0, 'burst_idx': 0, 'frame_idx': 0}
    roi_memory: dict[int, tuple[int, int]] = {}

    cv2.namedWindow("burst_viewer", cv2.WINDOW_AUTOSIZE)

    while True:
        canvas = render_window(array, state, masks)
        cv2.imshow("burst_viewer", canvas)

        key = cv2.waitKey(0) & 0xFF
        if key == KEY_QUIT or key == 27:  # q or ESC
            break

        state = update_state(state, key, array.shape, roi_memory)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
