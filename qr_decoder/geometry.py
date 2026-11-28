"""Finder/alignment pattern detection, orientation, and 8-DOF perspective homography."""

from dataclasses import dataclass
import math
import numpy as np

from .tables import ALIGNMENT_COORDS


@dataclass
class FinderPattern:
    x: float
    y: float
    module_size: float
    count: int = 1


def _matches_ratio(counts: tuple[int, int, int, int, int], weights: tuple[int, ...]) -> float | None:
    """Return estimated unit module size if run-lengths match weights, else None."""
    total = sum(counts)
    total_w = sum(weights)
    if total < total_w:
        return None
    unit = total / total_w
    tol = unit * 0.55
    for c, w in zip(counts, weights):
        if abs(c - w * unit) > w * tol:
            return None
    return unit


def _matches_alignment_ratio(
    counts: tuple[int, int, int, int, int], expected_unit: float
) -> float | None:
    """Match 1:1:1:1:1 alignment pattern allowing outer dark rings to touch data modules."""
    c0, c1, c2, c3, c4 = counts
    inner_unit = (c1 + c2 + c3) / 3.0
    if inner_unit < 1.0:
        return None
    if abs(inner_unit - expected_unit) > expected_unit * 0.55:
        return None
    tol = inner_unit * 0.55
    if (
        abs(c1 - inner_unit) > tol
        or abs(c2 - inner_unit) > tol
        or abs(c3 - inner_unit) > tol
    ):
        return None
    if c0 < inner_unit - tol or c4 < inner_unit - tol:
        return None
    return inner_unit


def _cross_check_vertical(
    binary: np.ndarray,
    cx: int,
    cy: int,
    expected_unit: float,
    weights: tuple[int, ...],
    is_alignment: bool = False,
) -> tuple[float, float] | None:
    """Verify a 1D pattern vertically through (cx, cy) and return (refined_y, unit)."""
    h, w = binary.shape
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    col = binary[:, cx]
    if col[cy] != 1:
        return None

    # Walk up and down from cy to measure the center dark run
    top = cy
    while top > 0 and col[top - 1] == 1:
        top -= 1
    bot = cy
    while bot + 1 < h and col[bot + 1] == 1:
        bot += 1
    c2 = bot - top + 1

    # Walk up for c1 (light) and c0 (dark)
    i = top - 1
    c1 = 0
    while i >= 0 and col[i] == 0:
        c1 += 1
        i -= 1
    c0 = 0
    while i >= 0 and col[i] == 1:
        c0 += 1
        i -= 1

    # Walk down for c3 (light) and c4 (dark)
    j = bot + 1
    c3 = 0
    while j < h and col[j] == 0:
        c3 += 1
        j += 1
    c4 = 0
    while j < h and col[j] == 1:
        c4 += 1
        j += 1

    if c0 == 0 or c1 == 0 or c3 == 0 or c4 == 0:
        return None

    if is_alignment:
        unit = _matches_alignment_ratio((c0, c1, c2, c3, c4), expected_unit)
    else:
        unit = _matches_ratio((c0, c1, c2, c3, c4), weights)
    if unit is None:
        return None
    if abs(unit - expected_unit) > expected_unit * 0.5:
        return None

    refined_y = (top + bot + 1) / 2.0
    return refined_y, (unit + expected_unit) / 2.0


def find_finder_patterns(binary: np.ndarray) -> list[FinderPattern]:
    """Locate the 3 QR finder patterns (1:1:3:1:1) and return them ordered [TL, TR, BL]."""
    h, w = binary.shape
    step = max(1, h // 400)
    candidates: list[FinderPattern] = []
    weights = (1, 1, 3, 1, 1)

    for y in range(0, h, step):
        row = binary[y]
        # Run-length encode row using NumPy transition indices
        diff_idx = np.flatnonzero(row[1:] != row[:-1]) + 1
        starts = np.concatenate(([0], diff_idx))
        ends = np.concatenate((diff_idx, [w]))
        vals = row[starts]
        lengths = ends - starts

        for idx in range(len(lengths) - 4):
            if vals[idx] != 1:
                continue
            counts = (
                int(lengths[idx]),
                int(lengths[idx + 1]),
                int(lengths[idx + 2]),
                int(lengths[idx + 3]),
                int(lengths[idx + 4]),
            )
            unit = _matches_ratio(counts, weights)
            if unit is None:
                continue
            cx = (starts[idx + 2] + ends[idx + 2]) / 2.0
            checked = _cross_check_vertical(binary, int(round(cx)), y, unit, weights)
            if checked is None:
                continue
            refined_y, avg_unit = checked

            # Cluster with existing candidate if nearby and same scale
            merged = False
            for cand in candidates:
                if (
                    math.hypot(cand.x - cx, cand.y - refined_y) <= 1.5 * cand.module_size
                    and abs(cand.module_size - avg_unit) <= 0.35 * cand.module_size
                ):
                    n = cand.count
                    cand.x = (cand.x * n + cx) / (n + 1)
                    cand.y = (cand.y * n + refined_y) / (n + 1)
                    cand.module_size = (cand.module_size * n + avg_unit) / (n + 1)
                    cand.count = n + 1
                    merged = True
                    break
            if not merged:
                candidates.append(FinderPattern(cx, refined_y, avg_unit, 1))

    if len(candidates) < 3:
        raise ValueError(f"Expected 3 finder patterns, found {len(candidates)}")

    if len(candidates) == 3:
        return order_finder_patterns(candidates)

    # Pick the best 3-tuple among top candidates by hit count, scale consistency, and right-angle geometry
    from itertools import combinations

    candidates.sort(key=lambda c: c.count, reverse=True)
    pool = candidates[:8]
    best_triple: list[FinderPattern] | None = None
    best_score = -1.0

    for a, b, c in combinations(pool, 3):
        ordered = order_finder_patterns([a, b, c])
        tl, tr, bl = ordered
        d1 = math.hypot(tr.x - tl.x, tr.y - tl.y)
        d2 = math.hypot(bl.x - tl.x, bl.y - tl.y)
        if d1 < 10.0 or d2 < 10.0:
            continue
        # Reject collinear or wildly skewed triples
        cos_theta = ((tr.x - tl.x) * (bl.x - tl.x) + (tr.y - tl.y) * (bl.y - tl.y)) / (d1 * d2)
        if abs(cos_theta) > 0.55:
            continue
        mods = (tl.module_size, tr.module_size, bl.module_size)
        mod_ratio = max(mods) / min(mods)
        if mod_ratio > 1.5:
            continue
        leg_ratio = max(d1, d2) / min(d1, d2)
        if leg_ratio > 1.6:
            continue
        score = (tl.count + tr.count + bl.count) / (mod_ratio * (1.0 + abs(cos_theta)))
        if score > best_score:
            best_score = score
            best_triple = ordered

    if best_triple is not None:
        return best_triple
    return order_finder_patterns(pool[:3])


def order_finder_patterns(patterns: list[FinderPattern]) -> list[FinderPattern]:
    """Order 3 finder patterns as [Top-Left, Top-Right, Bottom-Left]."""
    if len(patterns) != 3:
        raise ValueError("Exactly 3 finder patterns required for ordering")

    p0, p1, p2 = patterns
    d01 = math.hypot(p0.x - p1.x, p0.y - p1.y)
    d12 = math.hypot(p1.x - p2.x, p1.y - p2.y)
    d20 = math.hypot(p2.x - p0.x, p2.y - p0.y)

    if d12 >= d01 and d12 >= d20:
        tl, pa, pb = p0, p1, p2
    elif d20 >= d01 and d20 >= d12:
        tl, pa, pb = p1, p0, p2
    else:
        tl, pa, pb = p2, p0, p1

    # In screen coords (+x right, +y down), (TR - TL) x (BL - TL) > 0
    cross = (pa.x - tl.x) * (pb.y - tl.y) - (pa.y - tl.y) * (pb.x - tl.x)
    if cross > 0:
        return [tl, pa, pb]
    return [tl, pb, pa]


def estimate_version(tl: FinderPattern, tr: FinderPattern, bl: FinderPattern) -> int:
    """Estimate preliminary QR version from finder distances and rotation-adjusted module size."""
    avg_mod_axis = (tl.module_size + tr.module_size + bl.module_size) / 3.0
    theta = math.atan2(tr.y - tl.y, tr.x - tl.x)
    axis_factor = max(abs(math.cos(theta)), abs(math.sin(theta)))
    true_mod = avg_mod_axis * axis_factor
    d_top = math.hypot(tr.x - tl.x, tr.y - tl.y)
    d_left = math.hypot(bl.x - tl.x, bl.y - tl.y)
    n_est = ((d_top + d_left) / (2.0 * true_mod)) + 7.0
    version = round((n_est - 17.0) / 4.0)
    return max(1, min(40, int(version)))


def find_alignment_pattern(
    binary: np.ndarray,
    tl: FinderPattern,
    tr: FinderPattern,
    bl: FinderPattern,
    version: int,
) -> tuple[float, float] | None:
    """Search for the bottom-right alignment pattern (1:1:1:1:1) for Version >= 2."""
    coords = ALIGNMENT_COORDS.get(version, ())
    if not coords:
        return None

    n = 17 + 4 * version
    # Alignment center in module coords is (coords[-1] + 0.5, coords[-1] + 0.5)
    # Finder centers are at (3.5, 3.5), (n - 3.5, 3.5), (3.5, n - 3.5)
    scale = (coords[-1] + 0.5 - 3.5) / (n - 7.0)
    est_x = tl.x + scale * ((tr.x - tl.x) + (bl.x - tl.x))
    est_y = tl.y + scale * ((tr.y - tl.y) + (bl.y - tl.y))

    avg_mod = (tl.module_size + tr.module_size + bl.module_size) / 3.0
    radius = int(max(12, round(10.0 * avg_mod)))
    h, w = binary.shape
    y0 = max(0, int(round(est_y)) - radius)
    y1 = min(h, int(round(est_y)) + radius + 1)
    x0 = max(0, int(round(est_x)) - radius)
    x1 = min(w, int(round(est_x)) + radius + 1)

    weights = (1, 1, 1, 1, 1)
    best_dist = float("inf")
    best_pt: tuple[float, float] | None = None

    for y in range(y0, y1):
        row = binary[y, x0:x1]
        if row.size < 5:
            continue
        diff_idx = np.flatnonzero(row[1:] != row[:-1]) + 1
        starts = np.concatenate(([0], diff_idx))
        ends = np.concatenate((diff_idx, [row.size]))
        vals = row[starts]
        lengths = ends - starts

        for idx in range(len(lengths) - 4):
            if vals[idx] != 1:
                continue
            counts = (
                int(lengths[idx]),
                int(lengths[idx + 1]),
                int(lengths[idx + 2]),
                int(lengths[idx + 3]),
                int(lengths[idx + 4]),
            )
            unit = _matches_alignment_ratio(counts, avg_mod)
            if unit is None:
                continue
            cx = x0 + (starts[idx + 2] + ends[idx + 2]) / 2.0
            checked = _cross_check_vertical(
                binary, int(round(cx)), y, unit, weights, is_alignment=True
            )
            if checked is None:
                continue
            refined_y, _ = checked
            dist = math.hypot(cx - est_x, refined_y - est_y)
            if dist < best_dist:
                best_dist = dist
                best_pt = (cx, refined_y)

    return best_pt


def compute_homography(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> np.ndarray:
    """Solve 8-DOF projective transform mapping src (u, v) -> dst (x, y)."""
    if len(src_pts) != 4 or len(dst_pts) != 4:
        raise ValueError("Homography requires exactly 4 point correspondences")

    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i, ((u, v), (x, y)) in enumerate(zip(src_pts, dst_pts)):
        A[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -x * u, -x * v]
        b[2 * i] = x
        A[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -y * u, -y * v]
        b[2 * i + 1] = y

    h = np.linalg.solve(A, b)
    return np.array(
        [
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0],
        ],
        dtype=np.float64,
    )


def sample_grid(binary: np.ndarray, H: np.ndarray, dimension: int) -> np.ndarray:
    """Sample an N x N binary module matrix using 5-point sub-module majority voting."""
    h_img, w_img = binary.shape
    cols, rows = np.meshgrid(
        np.arange(dimension, dtype=np.float64) + 0.5,
        np.arange(dimension, dtype=np.float64) + 0.5,
    )
    offsets = ((0.0, 0.0), (-0.18, 0.0), (0.18, 0.0), (0.0, -0.18), (0.0, 0.18))
    votes = np.zeros(dimension * dimension, dtype=np.uint8)
    ones = np.ones_like(cols)

    for du, dv in offsets:
        pts = np.stack([cols + du, rows + dv, ones], axis=-1).reshape(-1, 3)
        mapped = pts @ H.T
        xy = mapped[:, :2] / mapped[:, 2:3]
        xs = np.clip(np.round(xy[:, 0]).astype(int), 0, w_img - 1)
        ys = np.clip(np.round(xy[:, 1]).astype(int), 0, h_img - 1)
        votes += binary[ys, xs]

    return (votes >= 3).reshape(dimension, dimension).astype(np.uint8)
