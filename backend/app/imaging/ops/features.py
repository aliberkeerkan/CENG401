"""Advanced tools: classical keypoint detectors, no ML.

Keypoint detection offers five methods, chosen with `method`:

  kaze   KAZE (Alcantarilla, Bartoli & Davison 2012, OpenCV): a nonlinear
         scale space built with additive operator splitting, so diffusion
         stops at edges; keypoints are maxima of the scale-normalised
         determinant of the Hessian across space and scale.
  akaze  Accelerated-KAZE (Alcantarilla, Nuevo & Bartoli 2013, OpenCV): the
         same nonlinear scale space solved with Fast Explicit Diffusion,
         many times faster; the same Hessian detector.
  orb    Oriented FAST and Rotated BRIEF (Rublee et al. 2011, OpenCV):
         FAST corners in an image pyramid, ranked by Harris or FAST response,
         with orientation from intensity-centroid moments.
  sift   Scale-Invariant Feature Transform (Lowe 2004, OpenCV): extrema of a
         Difference-of-Gaussian scale space, refined in 3-D and filtered by
         contrast and edge response; orientation from local gradients.
  surf   SURF (Bay, Ess, Tuytelaars & Van Gool 2008), written here with NumPy:
         the Fast-Hessian detector on an integral image. The second
         derivatives of a Gaussian are approximated by box filters
         D_xx, D_yy, D_xy of size L = 9, 15, 21, ...; the response is
         det(H_approx) = D_xx D_yy - (0.9 D_xy)^2, kept where it reaches the
         threshold and is the largest of its 3 x 3 x 3 neighbours in
         (x, y, scale), then refined to sub-pixel and sub-scale by a 3-D
         quadratic fit. The orientation is the dominant direction of Haar
         wavelet responses inside a sliding 60 degree window.
         OpenCV's own SURF is patented and missing from the pip builds,
         so it is implemented here.

Each keypoint is drawn over the dimmed colour image as a circle whose
radius follows its scale, with a line along its orientation (style="rich",
the OpenCV KeyPoint convention: radius = size / 2), or as a dot
(style="points"). The colour shows the octave the keypoint was found in.
show="response" (SURF only) shows the first octave's det(H) instead.

Inputs and outputs are float64 RGB arrays of shape (H, W, 3) in [0, 255].
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import maximum_filter as _max_filter

from .basic import L, luma
from .geometry import OperationError

METHODS = ("kaze", "akaze", "orb", "sift", "surf")
DIFFUSIVITY = {
    "pm_g1": cv2.KAZE_DIFF_PM_G1,
    "pm_g2": cv2.KAZE_DIFF_PM_G2,
    "weickert": cv2.KAZE_DIFF_WEICKERT,
    "charbonnier": cv2.KAZE_DIFF_CHARBONNIER,
}
# colour = octave: green, blue, yellow, magenta, cyan, orange
OCTAVE_COLORS = (
    (60, 230, 90), (70, 160, 255), (255, 200, 40),
    (255, 70, 200), (40, 220, 230), (255, 120, 40),
)
ORIENTATION_COLOR = (255, 40, 40)
DIM = 0.6  # the image under the keypoints is dimmed to 60%, as in detection.py

# SURF box filters on the 9 x 9 base window (Bay et al., Fig. 1; the same
# layout as OpenCV): (x0, y0, x1, y1, weight), x1 and y1 exclusive.
_DXX = ((0, 2, 3, 7, 1), (3, 2, 6, 7, -2), (6, 2, 9, 7, 1))
_DYY = ((2, 0, 7, 3, 1), (2, 3, 7, 6, -2), (2, 6, 7, 9, 1))
_DXY = ((1, 1, 4, 4, 1), (5, 1, 8, 4, -1), (1, 5, 4, 8, -1), (5, 5, 8, 8, 1))
SURF_DXY_WEIGHT = 0.9  # Bay et al.: balances the box approximation of D_xy


@dataclass(frozen=True)
class Keypoint:
    x: float
    y: float
    size: float      # diameter, OpenCV convention
    angle: float     # degrees, clockwise on screen (y points down); -1: none
    response: float
    octave: int


# ---------- helpers ----------

def _to_u8(gray: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(gray + 0.5), 0, L - 1).astype(np.uint8)


def _thickness(h: int, w: int) -> int:
    return max(2, round(max(h, w) / 350))


def _strongest(kps: list[Keypoint], n: int) -> list[Keypoint]:
    """The n keypoints with the largest response; ties keep detection order."""
    order = sorted(range(len(kps)), key=lambda i: -kps[i].response)
    return [kps[i] for i in order[:n]]


def integral_image(gray: np.ndarray) -> np.ndarray:
    """S(y, x) = sum of gray[:y, :x]; one extra zero row and column."""
    s = np.zeros((gray.shape[0] + 1, gray.shape[1] + 1), dtype=np.float64)
    s[1:, 1:] = gray.cumsum(axis=0).cumsum(axis=1)
    return s


def box_sum(s: np.ndarray, y0, x0, y1, x1):
    """Sum over rows y0..y1-1 and columns x0..x1-1 with four lookups; the
    corners are clipped to the image, so a box past the border counts only
    the pixels inside it."""
    h, w = s.shape[0] - 1, s.shape[1] - 1
    y0, y1 = np.clip(y0, 0, h), np.clip(y1, 0, h)
    x0, x1 = np.clip(x0, 0, w), np.clip(x1, 0, w)
    return s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]


# ---------- SURF (own implementation) ----------

def surf_filter_size(octave: int, layer: int) -> int:
    """L = 3 (2^(o+1) (i+1) + 1): 9, 15, 21, 27 in octave 0; 15, 27, 39, 51
    in octave 1; 27, 51, 75, 99 in octave 2 ... (Bay et al., Fig. 4)."""
    return 3 * ((2 ** (octave + 1)) * (layer + 1) + 1)


def _scaled_boxes(pattern, size: int):
    """The base pattern resized to an L x L window, each weight divided by
    its box area so every lobe contributes its mean (as OpenCV does)."""
    r = size / 9.0
    out = []
    for x0, y0, x1, y1, wgt in pattern:
        bx0, by0, bx1, by1 = (int(round(r * v)) for v in (x0, y0, x1, y1))
        out.append((bx0, by0, bx1, by1, wgt / ((bx1 - bx0) * (by1 - by0))))
    return out


def surf_hessian(s: np.ndarray, size: int, step: int, shape) -> tuple[np.ndarray, np.ndarray]:
    """det(H_approx) for an L x L filter at every step-th pixel.

    Returns (det, valid): valid is False where the window leaves the image;
    det is 0 there. Inside, every box corner is an arithmetic progression of
    the grid, so the four lookups are strided slices of the integral image.
    """
    h, w = shape
    ys, xs = np.arange(0, h, step), np.arange(0, w, step)
    half = size // 2
    vy = (ys - half >= 0) & (ys + half < h)
    vx = (xs - half >= 0) & (xs + half < w)
    det = np.zeros((ys.size, xs.size))
    valid = vy[:, None] & vx[None, :]
    if not vy.any() or not vx.any():
        return det, valid
    ny, nx = int(vy.sum()), int(vx.sum())
    top, left = int(ys[vy][0]) - half, int(xs[vx][0]) - half

    def corner(dy, dx):
        r, c = top + dy, left + dx
        return s[r:r + (ny - 1) * step + 1:step, c:c + (nx - 1) * step + 1:step]

    def apply(pattern):
        total = 0.0
        for x0, y0, x1, y1, wgt in _scaled_boxes(pattern, size):
            total = total + wgt * (corner(y1, x1) - corner(y0, x1) - corner(y1, x0) + corner(y0, x0))
        return total

    dxx, dyy, dxy = apply(_DXX), apply(_DYY), apply(_DXY)
    det[np.ix_(vy, vx)] = dxx * dyy - (SURF_DXY_WEIGHT * dxy) ** 2
    return det, valid


def _haar(s, cx, cy, side):
    """Haar wavelet responses (right - left, bottom - top) of a side x side
    square centred on (cx, cy); cx, cy, side are integer arrays."""
    h = side // 2
    x0, y0, x1, y1 = cx - h, cy - h, cx + h, cy + h
    dx = box_sum(s, y0, cx, y1, x1) - box_sum(s, y0, x0, y1, cx)
    dy = box_sum(s, cy, x0, y1, x1) - box_sum(s, y0, x0, cy, x1)
    return dx, dy


# sample offsets of the orientation (radius 6 s, step s) and their weights
_OI, _OJ = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7))
_ORING = (_OI ** 2 + _OJ ** 2) < 36
_OI, _OJ = _OI[_ORING].astype(np.float64), _OJ[_ORING].astype(np.float64)
_OWEIGHT = np.exp(-(_OI ** 2 + _OJ ** 2) / (2 * 2.5 ** 2))  # Gaussian, sigma = 2.5 s
_BIN_DEG = 5  # the window slides in 5 degree steps


def surf_orientations(s: np.ndarray, xs, ys, scales) -> np.ndarray:
    """Dominant direction in degrees (Bay et al., Sec. 4.1).

    Haar responses of side 4s at the points (x + i s, y + j s), i^2 + j^2 < 36,
    weighted with a Gaussian of sigma 2.5 s; a window of pi/3 slides around
    the circle in 5 degree steps and the longest summed vector wins. The
    responses are first summed into 5 degree bins, so each window is the
    sum of 12 consecutive bins.
    """
    x, y, sc = (np.asarray(v, dtype=np.float64)[:, None] for v in (xs, ys, scales))
    n = x.shape[0]
    px = np.round(x + _OI * sc).astype(np.int64)
    py = np.round(y + _OJ * sc).astype(np.int64)
    side = np.maximum(2, 2 * np.round(2 * sc)).astype(np.int64)
    rx, ry = _haar(s, px, py, side)
    rx, ry = rx * _OWEIGHT, ry * _OWEIGHT
    nbins = 360 // _BIN_DEG
    bins = np.floor((np.rad2deg(np.arctan2(ry, rx)) % 360) / _BIN_DEG).astype(np.int64) % nbins
    flat = (np.arange(n)[:, None] * nbins + bins).ravel()
    sums = []
    for r in (rx, ry):
        hist = np.bincount(flat, r.ravel(), n * nbins).reshape(n, nbins)
        half = 30 // _BIN_DEG  # window [c - 30, c + 30) degrees
        ext = np.concatenate([hist[:, -half:], hist, hist[:, :half]], axis=1)
        cs = np.concatenate([np.zeros((n, 1)), np.cumsum(ext, axis=1)], axis=1)
        sums.append(cs[:, 2 * half:2 * half + nbins] - cs[:, :nbins])
    sx, sy = sums
    best = np.argmax(sx * sx + sy * sy, axis=1)
    k = np.arange(n)
    return np.rad2deg(np.arctan2(sy[k, best], sx[k, best])) % 360


def surf_keypoints(gray: np.ndarray, hessian_threshold: float = 400, octaves: int = 4,
                   layers: int = 2, upright: bool = False) -> list[Keypoint]:
    """Fast-Hessian keypoints (Bay et al., Sec. 3).

    In octave o the image is sampled every 2^o pixels and `layers` + 2
    filter sizes are evaluated; the inner `layers` are searched for maxima
    of det(H) that reach the threshold, against their 26 neighbours. A 3-D
    quadratic through those neighbours refines (x, y, L); the offset must be
    below one sample in each direction. The scale is s = 1.2 L / 9.
    """
    h, w = gray.shape
    s = integral_image(gray)
    found = []
    for o in range(octaves):
        step = 2 ** o
        sizes = [surf_filter_size(o, i) for i in range(layers + 2)]
        if sizes[-1] > min(h, w):
            break
        stack, valid = zip(*(surf_hessian(s, size, step, (h, w)) for size in sizes))
        det = np.stack(stack)
        top = valid[-1]  # where the largest window fits, every neighbour is defined
        peak = det == _max_filter(det, size=3, mode="constant", cval=-np.inf)
        for i in range(1, layers + 1):
            cand = peak[i] & (det[i] >= hessian_threshold) & top & (det[i] > 0)
            # neighbours one sample away must exist on the grid
            cand[[0, -1], :] = False
            cand[:, [0, -1]] = False
            for r, c in zip(*np.nonzero(cand)):
                d = det[i - 1:i + 2, r - 1:r + 2, c - 1:c + 2]
                g = 0.5 * np.array([d[1, 1, 2] - d[1, 1, 0], d[1, 2, 1] - d[1, 0, 1],
                                    d[2, 1, 1] - d[0, 1, 1]])
                v = d[1, 1, 1]
                hxx = d[1, 1, 2] - 2 * v + d[1, 1, 0]
                hyy = d[1, 2, 1] - 2 * v + d[1, 0, 1]
                hss = d[2, 1, 1] - 2 * v + d[0, 1, 1]
                hxy = 0.25 * (d[1, 2, 2] - d[1, 2, 0] - d[1, 0, 2] + d[1, 0, 0])
                hxs = 0.25 * (d[2, 1, 2] - d[2, 1, 0] - d[0, 1, 2] + d[0, 1, 0])
                hys = 0.25 * (d[2, 2, 1] - d[2, 0, 1] - d[0, 2, 1] + d[0, 0, 1])
                hess = np.array([[hxx, hxy, hxs], [hxy, hyy, hys], [hxs, hys, hss]])
                try:
                    off = -np.linalg.solve(hess, g)
                except np.linalg.LinAlgError:
                    continue
                if not np.all(np.abs(off) < 1):
                    continue
                size = sizes[i] + off[2] * (sizes[i + 1] - sizes[i])
                found.append(((c + off[0]) * step, (r + off[1]) * step, float(size),
                              float(v + 0.5 * g @ off), o))
    if not found:
        return []
    xs, ys, sizes, resp, octs = (np.array(v) for v in zip(*found))
    angles = (np.full(len(xs), -1.0) if upright
              else surf_orientations(s, xs, ys, 1.2 * sizes / 9.0))
    return [Keypoint(float(x), float(y), float(z), float(a), float(r), int(oc))
            for x, y, z, a, r, oc in zip(xs, ys, sizes, angles, resp, octs)]


def surf_response(gray: np.ndarray, layers: int = 2) -> np.ndarray:
    """The largest det(H) over the first octave's filters, at full resolution."""
    s = integral_image(gray)
    dets = [surf_hessian(s, surf_filter_size(0, i), 1, gray.shape)[0] for i in range(layers + 2)]
    return np.max(np.stack(dets), axis=0)


# ---------- KAZE and AKAZE (OpenCV) ----------

def opencv_keypoints(gray: np.ndarray, method: str, threshold: float, octaves: int,
                     octave_layers: int, diffusivity: str, upright: bool) -> list[Keypoint]:
    """KAZE or AKAZE from OpenCV. Their orientation is computed together with
    the descriptor, so detectAndCompute runs unless upright is set."""
    u8 = _to_u8(gray)
    diff = DIFFUSIVITY[diffusivity]
    if method == "kaze":
        det = cv2.KAZE_create(extended=False, upright=upright, threshold=float(threshold),
                              nOctaves=int(octaves), nOctaveLayers=int(octave_layers),
                              diffusivity=diff)
    else:
        kind = cv2.AKAZE_DESCRIPTOR_MLDB_UPRIGHT if upright else cv2.AKAZE_DESCRIPTOR_MLDB
        det = cv2.AKAZE_create(descriptor_type=kind, threshold=float(threshold),
                               nOctaves=int(octaves), nOctaveLayers=int(octave_layers),
                               diffusivity=diff)
    try:
        kps = det.detect(u8, None) if upright else det.detectAndCompute(u8, None)[0]
    except cv2.error as e:  # e.g. a picture too small for the scale space
        raise OperationError(f"{method.upper()} could not run on this image: {e.err}") from e
    return [Keypoint(k.pt[0], k.pt[1], k.size, -1.0 if upright else k.angle, k.response, k.octave)
            for k in kps]


# ---------- ORB and SIFT (OpenCV) ----------

def orb_keypoints(gray: np.ndarray, scale_factor: float = 1.2, n_levels: int = 8,
                  fast_threshold: int = 20, score_type: str = "harris",
                  max_keypoints: int = 500) -> list[Keypoint]:
    """Multiscale FAST keypoints with ORB orientation; no descriptors needed."""
    scores = {"harris": cv2.ORB_HARRIS_SCORE, "fast": cv2.ORB_FAST_SCORE}
    if score_type not in scores:
        raise OperationError(f"Unknown ORB score type: {score_type}")
    det = cv2.ORB_create(nfeatures=int(max_keypoints), scaleFactor=float(scale_factor),
                         nlevels=int(n_levels), fastThreshold=int(fast_threshold),
                         scoreType=scores[score_type])
    try:
        kps = det.detect(_to_u8(gray), None)
    except cv2.error as e:
        raise OperationError(f"ORB could not run on this image: {e.err}") from e
    return [Keypoint(k.pt[0], k.pt[1], k.size, k.angle, k.response, k.octave) for k in kps]


def _sift_octave(packed: int) -> int:
    """Unpack the signed octave stored in the low byte of a SIFT KeyPoint."""
    octave = packed & 0xFF
    return octave - 256 if octave >= 128 else octave


def sift_keypoints(gray: np.ndarray, contrast_threshold: float = 0.04,
                   edge_threshold: float = 10, sift_sigma: float = 1.6,
                   sift_octave_layers: int = 3, max_keypoints: int = 500) -> list[Keypoint]:
    """SIFT DoG extrema and gradient orientation; octave count is automatic."""
    det = cv2.SIFT_create(nfeatures=int(max_keypoints), nOctaveLayers=int(sift_octave_layers),
                          contrastThreshold=float(contrast_threshold),
                          edgeThreshold=float(edge_threshold), sigma=float(sift_sigma))
    try:
        kps = det.detect(_to_u8(gray), None)
    except cv2.error as e:
        raise OperationError(f"SIFT could not run on this image: {e.err}") from e
    return [Keypoint(k.pt[0], k.pt[1], k.size, k.angle, k.response, _sift_octave(k.octave))
            for k in kps]


# ---------- the operation ----------

def detect_keypoints(rgb: np.ndarray, method: str = "akaze", threshold: float = 0.001,
                     hessian_threshold: float = 400, octaves: int = 4, octave_layers: int = 4,
                     surf_layers: int = 2, diffusivity: str = "pm_g2",
                     upright: bool = False, max_keypoints: int = 500,
                     scale_factor: float = 1.2, n_levels: int = 8, fast_threshold: int = 20,
                     score_type: str = "harris", contrast_threshold: float = 0.04,
                     edge_threshold: float = 10, sift_sigma: float = 1.6,
                     sift_octave_layers: int = 3) -> list[Keypoint]:
    """The max_keypoints strongest keypoints of the luma of rgb."""
    if method not in METHODS:
        raise OperationError(f"Unknown keypoint method: {method}")
    if upright and method in ("orb", "sift"):
        raise OperationError(f"upright is not supported for {method.upper()}; its orientation is always computed.")
    gray = luma(rgb)
    if method == "surf":
        kps = surf_keypoints(gray, hessian_threshold, octaves, surf_layers, upright)
    elif method == "orb":
        kps = orb_keypoints(gray, scale_factor, n_levels, fast_threshold, score_type, max_keypoints)
    elif method == "sift":
        kps = sift_keypoints(gray, contrast_threshold, edge_threshold, sift_sigma,
                             sift_octave_layers, max_keypoints)
    else:
        kps = opencv_keypoints(gray, method, threshold, octaves, octave_layers, diffusivity, upright)
    return _strongest(kps, max_keypoints)


def draw_keypoints(canvas: np.ndarray, kps: list[Keypoint], style: str = "rich") -> None:
    """Circles of radius size / 2 with an orientation line, or dots; the
    colour is the octave."""
    thick = _thickness(*canvas.shape[:2])
    line = max(1, thick // 2)
    for k in kps:
        color = OCTAVE_COLORS[k.octave % len(OCTAVE_COLORS)]
        c = (int(round(k.x)), int(round(k.y)))
        if style == "points":
            cv2.circle(canvas, c, thick + 1, color, -1, cv2.LINE_AA)
            continue
        r = max(2.0, k.size / 2)
        cv2.circle(canvas, c, int(round(r)), color, line, cv2.LINE_AA)
        if k.angle >= 0:
            t = np.deg2rad(k.angle)
            tip = (int(round(k.x + r * np.cos(t))), int(round(k.y + r * np.sin(t))))
            cv2.line(canvas, c, tip, ORIENTATION_COLOR, line, cv2.LINE_AA)


def keypoint_detection(rgb: np.ndarray, method: str = "akaze", show: str = "image",
                       style: str = "rich", threshold: float = 0.001,
                       hessian_threshold: float = 400, octaves: int = 4,
                       octave_layers: int = 4, surf_layers: int = 2,
                       diffusivity: str = "pm_g2", upright: bool = False,
                       max_keypoints: int = 500, scale_factor: float = 1.2,
                       n_levels: int = 8, fast_threshold: int = 20,
                       score_type: str = "harris", contrast_threshold: float = 0.04,
                       edge_threshold: float = 10, sift_sigma: float = 1.6,
                       sift_octave_layers: int = 3) -> np.ndarray:
    """Detects KAZE, AKAZE, ORB, SIFT or SURF keypoints and draws them. See the
    module docstring for the methods."""
    if show not in ("image", "response"):
        raise OperationError(f"Unknown keypoint view: {show}")
    if show == "response" and method != "surf":
        raise OperationError("The det(H) view is only available for SURF.")
    if style not in ("rich", "points"):
        raise OperationError(f"Unknown keypoint style: {style}")
    kps = detect_keypoints(
        rgb, method, threshold, hessian_threshold, octaves, octave_layers,
        surf_layers, diffusivity, upright, max_keypoints,
        scale_factor=scale_factor, n_levels=n_levels, fast_threshold=fast_threshold,
        score_type=score_type, contrast_threshold=contrast_threshold,
        edge_threshold=edge_threshold, sift_sigma=sift_sigma,
        sift_octave_layers=sift_octave_layers,
    )
    if show == "response":
        det = np.maximum(surf_response(luma(rgb), surf_layers), 0)
        # det is in squared grey levels: its square root has image-like contrast
        root = np.sqrt(det)
        top = float(root.max())
        gray = root * ((L - 1) / top) if top > 0 else root
        canvas = np.ascontiguousarray(np.repeat(_to_u8(gray)[..., None], 3, axis=2))
    else:
        canvas = np.ascontiguousarray(np.clip(np.floor(rgb * DIM + 0.5), 0, L - 1).astype(np.uint8))
    draw_keypoints(canvas, kps, style)
    return canvas.astype(np.float64)
