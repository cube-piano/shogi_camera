"""盤の格子構造を使った四隅検出と透視補正。"""

from __future__ import annotations

import cv2
import numpy as np

BOARD_PIXELS = 900
_SCORE_SIZE = 360
_MIN_SCORE = 1.1


def order_corners(points: np.ndarray) -> np.ndarray:
    """点を画像上の左上、右上、右下、左下の順に並べる。"""
    points = points.astype(np.float32)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def _grid_score(image: np.ndarray, corners: np.ndarray) -> float:
    """正面化した候補で、10×10本の格子線が一貫して見えるか採点する。"""
    target = np.array(
        [[0, 0], [_SCORE_SIZE - 1, 0],
         [_SCORE_SIZE - 1, _SCORE_SIZE - 1], [0, _SCORE_SIZE - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    warped = cv2.warpPerspective(image, transform, (_SCORE_SIZE, _SCORE_SIZE))
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    def line_evidence(gradient: np.ndarray, vertical_lines: bool) -> tuple[float, float]:
        global_level = float(np.mean(np.abs(gradient))) + 1.0
        supports = []
        strengths = []
        magnitude = np.abs(gradient)
        for line_index in range(10):
            position = int(round(5 + line_index * (_SCORE_SIZE - 10) / 9))
            if vertical_lines:
                center_band = magnitude[:, position - 2:position + 3]
                left = magnitude[:, max(0, position - 11):max(1, position - 6)]
                right = magnitude[:, position + 6:min(_SCORE_SIZE, position + 11)]
                center_levels = np.median(center_band.reshape(9, 40, -1), axis=(1, 2))
                flank_band = np.concatenate((left, right), axis=1) if position >= 12 else right
                if position >= _SCORE_SIZE - 12:
                    flank_band = left
                flank_levels = np.median(flank_band.reshape(9, 40, -1), axis=(1, 2))
            else:
                center_band = magnitude[position - 2:position + 3, :].T
                left = magnitude[max(0, position - 11):max(1, position - 6), :].T
                right = magnitude[position + 6:min(_SCORE_SIZE, position + 11), :].T
                center_levels = np.median(center_band.reshape(9, 40, -1), axis=(1, 2))
                flank_band = np.concatenate((left, right), axis=1) if position >= 12 else right
                if position >= _SCORE_SIZE - 12:
                    flank_band = left
                flank_levels = np.median(flank_band.reshape(9, 40, -1), axis=(1, 2))
            contrast = np.maximum(0.0, center_levels - flank_levels) / global_level
            supports.extend(contrast > 0.18)
            strengths.extend(np.minimum(contrast, 2.0) / 2.0)
        return float(np.mean(supports)), float(np.mean(strengths))

    vertical_support, vertical_strength = line_evidence(gx, True)
    horizontal_support, horizontal_strength = line_evidence(gy, False)
    coverage = (vertical_support + horizontal_support) / 2
    strength = (vertical_strength + horizontal_strength) / 2
    # A random rectangle may contain a few strong lines, but rarely supports
    # most of all 180 line segments in both directions.
    return 0.65 + 1.2 * coverage + 0.5 * strength


def _valid_quad(points: np.ndarray, image_area: float) -> bool:
    if not cv2.isContourConvex(np.round(points).astype(np.int32).reshape(-1, 1, 2)):
        return False
    area = abs(float(cv2.contourArea(points.astype(np.float32))))
    if area < image_area * 0.008:
        return False
    edges = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if np.min(edges) < 18:
        return False
    horizontal = (edges[0] + edges[2]) / 2
    vertical = (edges[1] + edges[3]) / 2
    aspect = horizontal / max(vertical, 1.0)
    return 0.38 <= aspect <= 2.65


def _collect_candidates(image: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """複数のエッジ・二値化条件から盤の四角形候補を集める。"""
    height, width = image.shape[:2]
    image_area = float(height * width)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    masks = []
    for low, high in ((25, 85), (40, 125), (65, 180)):
        masks.append(cv2.Canny(blurred, low, high))
    for block_size in (31, 61):
        block_size = min(block_size, min(height, width) // 2 * 2 - 1)
        if block_size >= 15:
            masks.append(cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block_size, 5,
            ))

    candidates: dict[tuple[int, ...], tuple[float, np.ndarray]] = {}
    kernels = (np.ones((3, 3), np.uint8), np.ones((7, 7), np.uint8))
    for mask in masks:
        variants = [mask]
        # Bridge small breaks in the wooden border while avoiding the broad
        # dilation that previously joined the board to nearby piece stands.
        variants.extend(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) for kernel in kernels)
        for variant in variants:
            contours, _ = cv2.findContours(variant, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:240]
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < image_area * 0.008:
                    break
                perimeter = cv2.arcLength(contour, True)
                for epsilon in (0.008, 0.012, 0.018, 0.026, 0.038):
                    approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
                    if len(approx) != 4:
                        continue
                    points = order_corners(approx.reshape(4, 2))
                    if not _valid_quad(points, image_area):
                        continue
                    # Different thresholds often return the same contour.
                    key = tuple(np.round(points.flatten() / 6).astype(int))
                    if key not in candidates or area > candidates[key][0]:
                        candidates[key] = (area, points)
                    break

    # Only score a bounded set. Large contours are tried first, but selection
    # itself is driven by the repeated grid evidence rather than area.
    return sorted(candidates.values(), key=lambda item: item[0], reverse=True)[:160]


def _refine_candidate(image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, float]:
    """微調整した角を試し、格子線への整列が改善する位置を選ぶ。"""
    origin = corners.copy()
    edge_lengths = np.linalg.norm(np.roll(origin, -1, axis=0) - origin, axis=1)
    max_shift = max(6.0, float(np.mean(edge_lengths)) * 0.025)
    best = corners.copy()
    best_score = _grid_score(image, best)
    for step in (6.0, 3.0, 1.5):
        improved = True
        while improved:
            improved = False
            for corner_index in range(4):
                local_best = best
                local_score = best_score
                for dx in (-step, 0.0, step):
                    for dy in (-step, 0.0, step):
                        if dx == 0 and dy == 0:
                            continue
                        candidate = best.copy()
                        candidate[corner_index] += (dx, dy)
                        if np.linalg.norm(candidate[corner_index] - origin[corner_index]) > max_shift:
                            continue
                        if not _valid_quad(candidate, float(image.shape[0] * image.shape[1])):
                            continue
                        score = _grid_score(image, candidate)
                        if score > local_score + 0.002:
                            local_best, local_score = candidate, score
                if local_score > best_score + 0.002:
                    best, best_score = local_best, local_score
                    improved = True
    return best, best_score


def find_board_corners(image: np.ndarray) -> tuple[np.ndarray | None, float]:
    """格子パターンで複数候補を比較し、角位置を局所最適化する。"""
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    candidates = _collect_candidates(small)
    if not candidates:
        return None, 0.0

    ranked = []
    image_area = float(small.shape[0] * small.shape[1])
    for area, corners in candidates:
        score = _grid_score(small, corners)
        area_tiebreak = 0.04 * min(area / image_area, 1.0)
        ranked.append((score + area_tiebreak, score, corners))
    ranked.sort(key=lambda item: item[0], reverse=True)

    # Suppress near-identical polygons returned by the different thresholds.
    distinct = []
    for _, score, corners in ranked:
        if any(float(np.mean(np.linalg.norm(corners - old, axis=1))) < 14 for old in distinct):
            continue
        distinct.append(corners)
        if len(distinct) == 3:
            break

    refined = [_refine_candidate(small, corners) for corners in distinct]
    corners, score = max(refined, key=lambda item: item[1])
    if score < _MIN_SCORE:
        return None, score
    return (corners / scale).astype(np.float32), float(score)


def rectify_board(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    target = np.array(
        [[0, 0], [BOARD_PIXELS - 1, 0],
         [BOARD_PIXELS - 1, BOARD_PIXELS - 1], [0, BOARD_PIXELS - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(image, transform, (BOARD_PIXELS, BOARD_PIXELS))


def center_fallback(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return cv2.resize(image[top:top + side, left:left + side],
                      (BOARD_PIXELS, BOARD_PIXELS))
