#!/usr/bin/env python3
"""
grid_detection.py
=================
Vision-calibrated measurement system for a CNC cutting machine.

Detects four colored circular corner markers and red 10 mm-spaced grid dots,
computes a homography, and draws a calibrated grid overlay on the image.

Coordinate system (real-world mm):
    Origin (0, 0)  = bottom-right marker  (Purple / Dark Gray)
    (W,    0)      = bottom-left marker   (Orange)
    (0,    H)      = top-right marker     (Green)
    (W,    H)      = top-left marker      (Blue)

Usage:
    python grid_detection.py [input_image] [output_image] [--no-display]

Requirements: Python 3.8+, opencv-python, numpy
"""

import sys
import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional

# ── HSV colour ranges (H: 0-179, S: 0-255, V: 0-255) ────────────────────────

RED_RANGES = [
    (np.array([  0,  70,  80], np.uint8), np.array([ 10, 255, 255], np.uint8)),
    (np.array([165,  70,  80], np.uint8), np.array([179, 255, 255], np.uint8)),
]
BLUE_RANGE   = (np.array([100,  70,  80], np.uint8), np.array([135, 255, 240], np.uint8))
GREEN_RANGE  = (np.array([ 45,  70,  80], np.uint8), np.array([ 80, 255, 210], np.uint8))
ORANGE_RANGE = (np.array([ 10,  70, 120], np.uint8), np.array([ 28, 255, 255], np.uint8))
PURPLE_RANGE = (np.array([125,  30,  40], np.uint8), np.array([165, 230, 210], np.uint8))
DGRAY_RANGE  = (np.array([  0,   0,  60], np.uint8), np.array([179,  20, 155], np.uint8))

_COLOR_TO_CORNER = {
    "blue": "top_left", "green": "top_right",
    "orange": "bottom_left", "purple": "bottom_right",
}

# ── Drawing constants (BGR) ──────────────────────────────────────────────────

GRID_CLR    = (180, 105, 255)
AXIS_CLR    = (0,   220, 255)
DOT_CLR     = (255,  80,  80)
RED_DOT_CLR = (0,     0, 220)
ORIGIN_CLR  = (255, 255, 255)
LABEL_BG    = (60,   60,  60)
_FONT       = cv2.FONT_HERSHEY_SIMPLEX

_CORNER_BGR = {
    "top_left": (255, 80, 80), "top_right": (80, 200, 80),
    "bottom_left": (0, 140, 255), "bottom_right": (180, 80, 180),
}
_CORNER_LABEL = {
    "top_left": "Blue (TL)", "top_right": "Green (TR)",
    "bottom_left": "Orange (BL)", "bottom_right": "Purple (BR)",
}

# ── Internal helpers ─────────────────────────────────────────────────────────

def _find_circular_blobs(
    mask: np.ndarray,
    min_area: float = 100.0,
    max_area: float = 15_000.0,
    min_circ: float = 0.55,
) -> List[dict]:
    """Find circular blobs and return centroid, circularity, area."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 1e-6:
            continue
        circ = 4.0 * np.pi * area / (peri * peri)
        if circ < min_circ:
            continue
        M = cv2.moments(cnt)
        if M["m00"] < 1e-6:
            continue
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
        out.append({"centroid": np.array([cx, cy], np.float32), "circularity": circ, "area": area})
    return out


def _column_dots(
    red_dots: List[np.ndarray],
    top: np.ndarray, bot: np.ndarray,
    x_thresh: float = 50.0,
) -> List[np.ndarray]:
    """Red dots in a vertical column between two corners, sorted top-to-bottom."""
    avg_x = float((top[0] + bot[0]) / 2)
    y_lo = float(min(top[1], bot[1]))
    y_hi = float(max(top[1], bot[1]))
    margin = (y_hi - y_lo) * 0.04

    col = [d for d in red_dots
           if abs(float(d[0]) - avg_x) <= x_thresh
           and float(d[1]) - y_lo > margin
           and y_hi - float(d[1]) > margin]
    col.sort(key=lambda d: float(d[1]))
    return col


def _bottom_row_dots(
    red_dots: List[np.ndarray],
    corners: Dict[str, np.ndarray],
    col_dots: List[np.ndarray],
    y_thresh: float = 50.0,
) -> List[np.ndarray]:
    """Horizontal bottom-row dots below/near the BL-BR line, excluding column dots."""
    bot_y = max(float(corners["bottom_left"][1]), float(corners["bottom_right"][1]))
    col_set = {(round(float(d[0]), 1), round(float(d[1]), 1)) for d in col_dots}

    row = [d for d in red_dots
           if (round(float(d[0]), 1), round(float(d[1]), 1)) not in col_set
           and float(d[1]) >= bot_y - y_thresh]
    row.sort(key=lambda d: float(d[0]))
    return row


# ── Public API ───────────────────────────────────────────────────────────────

def detect_markers(image: np.ndarray) -> Tuple[Dict[str, np.ndarray], List[np.ndarray]]:
    """
    Detect four colored corner markers and red grid dots via HSV segmentation.

    Returns (corners_dict, red_dot_list).
    Raises RuntimeError if any corner colour is missing.
    """
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv, *RED_RANGES[0]),
        cv2.inRange(hsv, *RED_RANGES[1]),
    )

    color_masks = {
        "blue":   cv2.inRange(hsv, *BLUE_RANGE),
        "green":  cv2.inRange(hsv, *GREEN_RANGE),
        "orange": cv2.inRange(hsv, *ORANGE_RANGE),
    }

    # Purple mask: saturated purple + achromatic dark gray (restricted to bottom-right quadrant)
    img_h, img_w = image.shape[:2]
    spatial = np.zeros((img_h, img_w), np.uint8)
    spatial[img_h // 3:, img_w // 3:] = 255
    dgray = cv2.bitwise_and(cv2.inRange(hsv, *DGRAY_RANGE), spatial)
    color_masks["purple"] = cv2.bitwise_or(cv2.inRange(hsv, *PURPLE_RANGE), dgray)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for m in [mask_red] + list(color_masks.values()):
        cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, m, iterations=2)

    corners: Dict[str, np.ndarray] = {}
    for name, mask in color_masks.items():
        blobs = _find_circular_blobs(mask)
        if not blobs:
            raise RuntimeError(f"No '{name}' corner marker detected. Check HSV range / lighting.")
        corners[_COLOR_TO_CORNER[name]] = max(blobs, key=lambda b: b["circularity"])["centroid"]

    tl, tr = corners["top_left"], corners["top_right"]
    bl, br = corners["bottom_left"], corners["bottom_right"]
    if not (tl[1] < bl[1] and tr[1] < br[1]):
        print("[WARN] Top markers are not above bottom markers.")
    if not (tl[0] < tr[0] and bl[0] < br[0]):
        print("[WARN] Left markers are not left of right markers.")

    red_dots = [b["centroid"] for b in _find_circular_blobs(mask_red, 50, 10_000, 0.40)]
    return corners, red_dots


def compute_homography(
    corners: Dict[str, np.ndarray],
    red_dots: List[np.ndarray],
) -> Tuple[np.ndarray, int, int, List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Compute pixel->mm homography using corners + column dots.

    Returns (H_matrix, W_mm, H_mm, left_col, right_col, bottom_row).
    """
    tl, tr = corners["top_left"], corners["top_right"]
    bl, br = corners["bottom_left"], corners["bottom_right"]

    left_col  = _column_dots(red_dots, tl, bl)
    right_col = _column_dots(red_dots, tr, br)

    n_vert = max(len(left_col), len(right_col))
    if n_vert == 0:
        raise RuntimeError("No red dots in left/right columns. Check HSV ranges.")

    H_mm = (n_vert + 1) * 10

    bottom_row = _bottom_row_dots(red_dots, corners, left_col + right_col)

    if len(bottom_row) >= 2:
        W_mm = (len(bottom_row) + 1) * 10
    else:
        avg_lx = float(np.mean([d[0] for d in (left_col or [tl, bl])]))
        avg_rx = float(np.mean([d[0] for d in (right_col or [tr, br])]))
        span_px = abs(avg_rx - avg_lx)
        ref = left_col if len(left_col) >= len(right_col) else right_col
        ref_top = tl if len(left_col) >= len(right_col) else tr
        ref_bot = bl if len(left_col) >= len(right_col) else br
        px_per_mm = abs(float(ref_bot[1]) - float(ref_top[1])) / float(H_mm)
        W_mm = max(1, round(span_px / px_per_mm / 10.0) - 1 + 1) * 10

    # Build correspondences: 4 corners + all column dots
    src, dst = [], []
    corner_mm = {
        "bottom_right": [0.0, 0.0], "bottom_left": [float(W_mm), 0.0],
        "top_right": [0.0, float(H_mm)], "top_left": [float(W_mm), float(H_mm)],
    }
    for key, mm in corner_mm.items():
        src.append([float(corners[key][0]), float(corners[key][1])])
        dst.append(mm)

    for i, dot in enumerate(left_col):
        mm_y = float(H_mm) - (i + 1) * 10.0
        if mm_y < 0:
            break
        src.append([float(dot[0]), float(dot[1])])
        dst.append([float(W_mm), mm_y])

    for i, dot in enumerate(right_col):
        mm_y = float(H_mm) - (i + 1) * 10.0
        if mm_y < 0:
            break
        src.append([float(dot[0]), float(dot[1])])
        dst.append([0.0, mm_y])

    src_pts = np.array(src, np.float32).reshape(-1, 1, 2)
    dst_pts = np.array(dst, np.float32).reshape(-1, 1, 2)

    method = cv2.RANSAC if len(src) >= 4 else 0
    H_mat, _ = cv2.findHomography(src_pts, dst_pts, method, 3.0)
    if H_mat is None:
        raise RuntimeError("Homography computation failed (degenerate points).")
    if abs(np.linalg.det(H_mat)) < 1e-8:
        raise RuntimeError("Homography is singular. Check marker detection.")

    return H_mat, int(W_mm), int(H_mm), left_col, right_col, bottom_row


def draw_grid(
    image: np.ndarray,
    H_mat: np.ndarray,
    W: int, H: int,
    corners: Dict[str, np.ndarray],
    red_dots: List[np.ndarray],
    bottom_row: List[np.ndarray],
    spacing: int = 10,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    Overlay the calibrated grid on the image.

    Horizontal lines: homography-derived (anchored to column dots).
    Vertical lines:   straight 90-deg columns at bottom-row dot X positions.
    Intersections:    geometric crossings of both line sets.

    Returns (annotated_image, intersection_mm_list).
    """
    out = image.copy()
    H_inv = np.linalg.inv(H_mat)

    bl, br = corners["bottom_left"], corners["bottom_right"]

    # ── Horizontal lines (homography-based) ──────────────────────────────────
    h_lines = []
    for y_mm in range(0, H + 1, spacing):
        pts_mm = np.array([[0.0, float(y_mm)], [float(W), float(y_mm)]], np.float32)
        pts_px = cv2.perspectiveTransform(pts_mm.reshape(-1, 1, 2), H_inv).reshape(-1, 2).astype(int)
        h_lines.append((tuple(pts_px[0]), tuple(pts_px[1]), float(y_mm)))

    # ── Vertical lines (straight columns from bottom-row dots) ───────────────
    v_lines: List[Tuple[float, float, bool]] = []
    if bottom_row:
        merge_thresh = 20.0
        cands = sorted([float(bl[0]), float(br[0])] + [float(d[0]) for d in bottom_row])
        unique = [cands[0]]
        for px in cands[1:]:
            if px - unique[-1] > merge_thresh:
                unique.append(px)

        n = len(unique)
        W = (n - 1) * 10
        for i, px in enumerate(unique):
            v_lines.append((px, float(W - i * 10), i == 0 or i == n - 1))
    else:
        v_lines = [(float(bl[0]), float(W), True), (float(br[0]), 0.0, True)]
    v_lines.sort(key=lambda t: t[0])

    y_top = min(min(p1[1], p2[1]) for p1, p2, _ in h_lines)
    y_bot = max(max(p1[1], p2[1]) for p1, p2, _ in h_lines)
    if bottom_row:
        y_bot = max(y_bot, int(max(float(d[1]) for d in bottom_row)))

    # ── Draw horizontal lines ────────────────────────────────────────────────
    for p1, p2, y_mm in h_lines:
        axis = (y_mm == 0.0)
        cv2.line(out, p1, p2, AXIS_CLR if axis else GRID_CLR, 2 if axis else 1, cv2.LINE_AA)

    # ── Draw vertical lines ──────────────────────────────────────────────────
    for vx, _, axis in v_lines:
        x = int(round(vx))
        cv2.line(out, (x, y_top), (x, y_bot),
                 AXIS_CLR if axis else GRID_CLR, 2 if axis else 1, cv2.LINE_AA)

    # ── Intersection dots + coordinate labels ────────────────────────────────
    intersections: List[Tuple[float, float]] = []
    for p1, p2, y_mm in h_lines:
        x1, y1 = float(p1[0]), float(p1[1])
        dx = float(p2[0]) - x1
        if abs(dx) < 1e-6:
            continue
        dy = float(p2[1]) - y1
        for vx, x_mm, _ in v_lines:
            t = (vx - x1) / dx
            if t < -0.05 or t > 1.05:
                continue
            iy = int(round(y1 + t * dy))
            ix = int(round(vx))
            cv2.circle(out, (ix, iy), 3, DOT_CLR, -1, cv2.LINE_AA)
            intersections.append((x_mm, y_mm))

            label = f"{int(x_mm)},{int(y_mm)}"
            (tw, th), _ = cv2.getTextSize(label, _FONT, 0.30, 1)
            tx, ty = ix + 4, iy - 4
            cv2.rectangle(out, (tx - 1, ty - th - 1), (tx + tw + 1, ty + 2), LABEL_BG, -1)
            cv2.putText(out, label, (tx, ty), _FONT, 0.30, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Origin label ─────────────────────────────────────────────────────────
    origin = cv2.perspectiveTransform(
        np.array([[[0.0, 0.0]]], np.float32), H_inv).reshape(2).astype(int)
    cv2.circle(out, tuple(origin), 7, AXIS_CLR, 2, cv2.LINE_AA)
    cv2.putText(out, "(0,0)", (origin[0] + 8, origin[1] - 8), _FONT, 0.45, ORIGIN_CLR, 1, cv2.LINE_AA)

    # ── Corner markers ───────────────────────────────────────────────────────
    for key, pt in corners.items():
        c = (int(pt[0]), int(pt[1]))
        cv2.circle(out, c, 12, _CORNER_BGR[key], 2, cv2.LINE_AA)
        cv2.putText(out, _CORNER_LABEL[key], (c[0] + 14, c[1] - 8),
                    _FONT, 0.45, _CORNER_BGR[key], 1, cv2.LINE_AA)

    # ── Red dot centroids ────────────────────────────────────────────────────
    for d in red_dots:
        cv2.circle(out, (int(d[0]), int(d[1])), 4, RED_DOT_CLR, -1, cv2.LINE_AA)

    return out, intersections


# ── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_input = os.path.join(script_dir, "frame.png")

    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    input_path  = positional[0] if len(positional) > 0 else default_input
    output_path = positional[1] if len(positional) > 1 else os.path.join(script_dir, "grid_output.png")

    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {input_path}")
    print(f"[main] Loaded {image.shape[1]}x{image.shape[0]} from {input_path}")

    corners, red_dots = detect_markers(image)
    H_mat, W, H, left_col, right_col, bottom_row = compute_homography(corners, red_dots)
    result, intersections = draw_grid(image, H_mat, W, H, corners, red_dots, bottom_row)

    intersections.sort(key=lambda p: (-p[1], p[0]))

    # Save CSV
    csv_path = os.path.splitext(output_path)[0] + "_coordinates.csv"
    with open(csv_path, "w") as f:
        f.write("point_id,x_mm,y_mm\n")
        for i, (x, y) in enumerate(intersections, 1):
            f.write(f"{i},{x:.2f},{y:.2f}\n")
    print(f"[main] {len(intersections)} intersections saved to {csv_path}")

    if not cv2.imwrite(output_path, result):
        raise RuntimeError(f"Failed to save output: {output_path}")
    print(f"[main] Output image saved: {output_path}")

    if "--no-display" not in sys.argv:
        cv2.imshow("Calibrated Grid", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
