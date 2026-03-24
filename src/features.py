"""
features.py  —  Skeleton-Graph Feature Extraction
==================================================
Converts a glyph image (template OR plate crop) into a deterministic
multi-dimensional feature vector for structural matching.

Feature vector
--------------
Scalar topology:
  node_count, edge_count, loop_count, endpoint_count, junction_count

Histogram features (L1-normalised):
  angle_hist    [36]   depth-weighted, 10° bins, 0–360°  (dominant)
  length_hist   [8]    relative stroke length distribution
  degree_hist   [5]    degree-1…5+ node distribution
  curvature_hist[8]    stroke curvature distribution

Spatial:
  junction_quad [4]    junction centroid in quadrants
  aspect_ratio         skeleton bounding-box w/h
  principal_angle      PCA dominant direction (°)
"""

from __future__ import annotations
import cv2
import numpy as np
import networkx as nx
from skimage.morphology import skeletonize
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

# 8-connectivity offsets
_OFF = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


# ── Feature container ──────────────────────────────────────────────────────────

@dataclass
class GlyphFeatures:
    glyph_id: str = ""

    # Scalar topology
    node_count:     int   = 0
    edge_count:     int   = 0
    loop_count:     int   = 0
    endpoint_count: int   = 0
    junction_count: int   = 0

    # Histogram features
    angle_hist:     np.ndarray = field(default_factory=lambda: np.zeros(36))
    length_hist:    np.ndarray = field(default_factory=lambda: np.zeros(8))
    degree_hist:    np.ndarray = field(default_factory=lambda: np.zeros(5))
    curvature_hist: np.ndarray = field(default_factory=lambda: np.zeros(8))
    junction_quad:  np.ndarray = field(default_factory=lambda: np.zeros(4))

    # Spatial
    aspect_ratio:    float = 1.0
    principal_angle: float = 0.0

    # Intermediates (not used in matching, kept for visualisation)
    _binary: np.ndarray = field(default=None, repr=False)
    _skel:   np.ndarray = field(default=None, repr=False)
    _depth:  np.ndarray = field(default=None, repr=False)
    _graph:  Any        = field(default=None, repr=False)

    def feature_vector(self) -> np.ndarray:
        """Concatenate all histogram features into one flat array."""
        return np.concatenate([
            self.angle_hist,
            self.length_hist,
            self.degree_hist,
            self.curvature_hist,
            self.junction_quad,
        ])


# ── Extractor ──────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Extracts GlyphFeatures from an image.

    Parameters
    ----------
    is_binary : bool
        True  → image is already a clean binary template (1.png…164.png)
        False → image is a plate crop; full gradient + threshold pipeline applied
    """

    def __init__(self, is_binary: bool = False):
        self.is_binary = is_binary

    def extract(self, image_bgr: np.ndarray,
                glyph_id: str = "") -> GlyphFeatures:
        gray = _to_gray(image_bgr)
        binary, depth = self._preprocess(gray)
        skel  = self._skeletonise(binary)
        G     = self._build_graph(skel)
        feats = self._compute_features(G, depth, binary, skel)
        feats.glyph_id = glyph_id
        return feats

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def _preprocess(self, gray: np.ndarray):
        """Returns (binary mask, depth/gradient map)."""
        if self.is_binary:
            binary = (gray > 127).astype(np.uint8) * 255
            depth  = _gradient_map(gray)
        else:
            # Plate crop: white script on dark background.
            # Use CLAHE then Otsu for robustness to uneven illumination.
            clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(gray)
            _, binary = cv2.threshold(enhanced, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # If background is mostly bright → invert
            if binary.mean() > 127:
                binary = 255 - binary

            # Close only: bridges genuine corrosion gaps without eroding thin
            # strokes.  Deliberately skip MORPH_OPEN here — even a 2×2 open
            # can sever thin engraved lines and break the skeleton into pieces.
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close,
                                       iterations=1)

            # Remove tiny isolated specks (area < 15 px) without touching
            # larger strokes — safer than a morphological open.
            n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8)
            clean = np.zeros_like(binary)
            for lbl in range(1, n_lab):
                if stats[lbl, cv2.CC_STAT_AREA] >= 15:
                    clean[labels == lbl] = 255
            binary = clean

            depth = _gradient_map(gray)

        return binary, depth

    # ── Skeletonisation ───────────────────────────────────────────────────────

    @staticmethod
    def _skeletonise(binary: np.ndarray) -> np.ndarray:
        skel = skeletonize(binary > 0).astype(np.uint8)
        # Prune very short spurs (< 3 px) only — using 4 px was too aggressive
        # for complex glyphs with short but structurally significant branches.
        skel = _prune_skel(skel, min_branch=3)
        return skel

    # ── Graph construction ────────────────────────────────────────────────────

    @staticmethod
    def _build_graph(skel: np.ndarray) -> nx.Graph:
        H, W = skel.shape
        G    = nx.Graph()

        pts = list(zip(*np.where(skel)))
        if not pts:
            return G

        def deg(r, c):
            return sum(1 for dr, dc in _OFF
                       if 0 <= r+dr < H and 0 <= c+dc < W and skel[r+dr, c+dc])

        deg_map = {p: deg(*p) for p in pts}

        # Key pixels: endpoints (deg==1) and junctions (deg>=3).
        key = {p for p, d in deg_map.items() if d == 1 or d >= 3}

        # ── Handle pure loops (no endpoints/junctions) ──────────────────────
        # A pure closed loop has all pixels with degree == 2.  Without a seed
        # it would be skipped entirely, leaving the loop absent from the graph.
        # Walk each connected component; if it contributes no key pixel, inject
        # one arbitrary seed so the loop is traced and added as a self-edge.
        n_lab, labels = cv2.connectedComponents(skel.astype(np.uint8),
                                                connectivity=8)
        for lbl in range(1, n_lab):
            comp_mask = (labels == lbl)
            if not comp_mask.any():
                continue
            comp_pts = list(zip(*np.where(comp_mask)))
            # Check whether this component already has a key pixel
            if not any(p in key for p in comp_pts):
                # Pure loop — inject its first pixel as an anchor node
                key.add(comp_pts[0])

        if not key and pts:
            key.add(pts[0])

        for p in key:
            G.add_node(p)

        visited = set()
        for start in list(key):
            for dr, dc in _OFF:
                nr, nc = start[0]+dr, start[1]+dc
                if not (0 <= nr < H and 0 <= nc < W) or not skel[nr, nc]:
                    continue
                path = _trace(skel, deg_map, key, start, (nr, nc), H, W)
                if path is None or len(path) < 2:
                    continue
                end  = path[-1]
                edge = (min(start, end), max(start, end))
                if edge in visited:
                    continue
                visited.add(edge)
                if not G.has_node(end):
                    G.add_node(end)
                G.add_edge(start, end, path=path)

        return G

    # ── Feature computation ───────────────────────────────────────────────────

    @staticmethod
    def _compute_features(G: nx.Graph, depth: np.ndarray,
                          binary: np.ndarray, skel: np.ndarray
                          ) -> GlyphFeatures:
        f = GlyphFeatures()
        f._binary = binary
        f._skel   = skel
        f._depth  = depth
        f._graph  = G

        f.node_count     = G.number_of_nodes()
        f.edge_count     = G.number_of_edges()
        f.endpoint_count = sum(1 for _, d in G.degree() if d == 1)
        f.junction_count = sum(1 for _, d in G.degree() if d >= 3)
        f.loop_count     = len(nx.cycle_basis(G))

        # Collect per-edge attributes
        angles, lengths, curvatures, dweights = [], [], [], []
        H, W = depth.shape

        for u, v, data in G.edges(data=True):
            path = data.get('path', [u, v])
            pa   = np.array(path, dtype=float)

            # Signed direction angle (0–360°)
            dy = path[-1][0] - path[0][0]
            dx = path[-1][1] - path[0][1]
            ang = float(np.degrees(np.arctan2(dy, dx)) % 360)
            angles.append(ang)

            # Stroke length
            diffs  = np.diff(pa, axis=0)
            ls     = np.linalg.norm(diffs, axis=1)
            lengths.append(float(ls.sum()))

            # Mean curvature along stroke
            curv = 0.0
            if len(diffs) >= 2:
                cvs = []
                for k in range(len(diffs)-1):
                    v1, v2 = diffs[k], diffs[k+1]
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if n1 > 0 and n2 > 0:
                        c = np.clip(np.dot(v1,v2)/(n1*n2), -1, 1)
                        cvs.append(float(np.degrees(np.arccos(c))))
                curv = float(np.mean(cvs)) if cvs else 0.0
            curvatures.append(curv)

            # Depth weight (engraving depth from gradient magnitude)
            dw_vals = [depth[int(r), int(c)] / 255.0
                       for r, c in path
                       if 0 <= int(r) < H and 0 <= int(c) < W]
            dweights.append(float(np.mean(dw_vals)) if dw_vals else 1.0)

        # Depth-weighted angle histogram (patent core feature)
        if angles:
            ah = np.zeros(36)
            for a, dw in zip(angles, dweights):
                ah[int(a // 10) % 36] += max(dw, 0.1)
            f.angle_hist = _norm(ah)

        # Length histogram
        if lengths:
            mx = max(lengths) or 1.0
            lh, _ = np.histogram([l/mx for l in lengths], bins=8, range=(0,1))
            f.length_hist = _norm(lh)

        # Degree histogram
        dh = np.zeros(5)
        for _, d in G.degree():
            dh[min(d-1, 4)] += 1
        f.degree_hist = _norm(dh)

        # Curvature histogram
        if curvatures:
            ch, _ = np.histogram(curvatures, bins=8, range=(0,180))
            f.curvature_hist = _norm(ch)

        # Junction quadrant distribution
        jpts = [n for n, d in G.degree() if d >= 3]
        if jpts:
            co  = np.array(jpts, dtype=float)
            cx, cy = co.mean(axis=0)
            jq = np.zeros(4)
            for r2, c2 in co:
                jq[(1 if c2 >= cx else 0) + (2 if r2 >= cy else 0)] += 1
            f.junction_quad = _norm(jq)

        # Skeleton PCA → aspect ratio + principal angle
        all_nodes = list(G.nodes())
        if len(all_nodes) >= 2:
            pa  = np.array(all_nodes, dtype=float)
            r_rng = max(pa[:,0].max() - pa[:,0].min(), 1)
            c_rng = max(pa[:,1].max() - pa[:,1].min(), 1)
            f.aspect_ratio = float(c_rng / r_rng)
            cen = pa - pa.mean(axis=0)
            _, _, vt = np.linalg.svd(cen, full_matrices=False)
            pv = vt[0]
            f.principal_angle = float(
                np.degrees(np.arctan2(abs(pv[1]), abs(pv[0]))))

        return f


# ── Utilities ──────────────────────────────────────────────────────────────────

def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _gradient_map(gray: np.ndarray) -> np.ndarray:
    g   = gray.astype(np.float32)
    sx  = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    sy  = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sx**2 + sy**2)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    fused = 0.65 * mag + 0.35 * lap
    return cv2.normalize(fused, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _norm(arr: np.ndarray) -> np.ndarray:
    s = arr.sum()
    return arr / s if s > 0 else arr.astype(float)


def _prune_skel(skel: np.ndarray, min_branch: int = 4) -> np.ndarray:
    """Remove short skeleton spurs shorter than min_branch pixels."""
    s = skel.copy()
    H, W = s.shape

    def deg(r, c):
        return sum(1 for dr, dc in _OFF
                   if 0 <= r+dr < H and 0 <= c+dc < W and s[r+dr, c+dc])

    changed = True
    while changed:
        changed = False
        for r, c in zip(*np.where(s)):
            if deg(r, c) != 1:
                continue
            path = [(r, c)]
            pr, pc = r, c
            nr, nc = r, c
            for _ in range(min_branch):
                nb = [(nr+dr, nc+dc) for dr, dc in _OFF
                      if 0 <= nr+dr < H and 0 <= nc+dc < W
                      and s[nr+dr, nc+dc] and (nr+dr, nc+dc) != (pr, pc)]
                if not nb:
                    break
                pr, pc = nr, nc
                nr, nc = nb[0]
                path.append((nr, nc))
                if deg(nr, nc) >= 3:
                    break
            else:
                for pr2, pc2 in path[:-1]:
                    s[pr2, pc2] = 0
                changed = True
    return s


def _trace(skel, deg_map, key_pix, start, nxt, H, W):
    path = [start, nxt]
    prev, cur = start, nxt
    for _ in range(20000):
        if cur in key_pix:
            return path
        nb = [(cur[0]+dr, cur[1]+dc) for dr, dc in _OFF
              if 0 <= cur[0]+dr < H and 0 <= cur[1]+dc < W
              and skel[cur[0]+dr, cur[1]+dc]
              and (cur[0]+dr, cur[1]+dc) != prev]
        if not nb:
            key_pix.add(cur)
            return path
        nxt2 = nb[0]
        path.append(nxt2)
        prev, cur = cur, nxt2
    return None
