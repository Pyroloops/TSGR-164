"""
matcher.py  —  Template Library + Structural Matching Engine
=============================================================
Loads 164 binary glyph images, builds feature vectors, then recognises
query characters using weighted multi-feature structural scoring.

Scoring formula (patent core):
    Score = Σ w_i · sim_i

where sim_i ∈ [0,1] for each feature dimension.
"""

from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import cv2

from features import GlyphFeatures, FeatureExtractor


# ── Matching weights ───────────────────────────────────────────────────────────
# Angle histogram is the dominant feature (0.30) — it captures stroke direction.
# Topology scalars break ties between similar-looking glyphs.
WEIGHTS = dict(
    node        = 0.07,
    edge        = 0.07,
    loop        = 0.10,
    endpoint    = 0.06,
    junction    = 0.06,
    angle       = 0.30,   # depth-weighted angle histogram — most discriminative
    length      = 0.10,
    degree      = 0.07,
    curvature   = 0.05,
    junction_q  = 0.05,
    aspect      = 0.04,
    principal   = 0.03,
)

# Pre-filter tolerances (structural elimination before scoring)
FILTER_TOL = dict(node=5, edge=6, loop=1, endpoint=5, junction=4)


# ── Engine ─────────────────────────────────────────────────────────────────────

class TSGR164Matcher:
    """
    Template library + recognition engine for 164-class Vatteluttu recognition.

    Usage
    -----
    # Build once from glyph folder:
    matcher = TSGR164Matcher()
    matcher.build_from_folder("/path/to/glyphs/")   # 1.png … 164.png
    matcher.save("templates.pkl")

    # Recognise:
    matcher.load("templates.pkl")
    results = matcher.recognise_image(plate_crop_bgr, top_k=3)
    """

    def __init__(self):
        # {glyph_id: [GlyphFeatures, ...]}  — list supports multiple registrations
        self.library: Dict[str, List[GlyphFeatures]] = {}
        self._tmpl_extractor = FeatureExtractor(is_binary=True)
        self._query_extractor= FeatureExtractor(is_binary=False)

    # ── Build / persist ───────────────────────────────────────────────────────

    def build_from_folder(self, folder: str,
                          verbose: bool = True) -> None:
        """
        Load all .png/.jpg images from `folder`.
        Files must be named  1.png, 2.png … 164.png  (numeric stems).
        """
        supported = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        files = sorted(
            [f for f in os.listdir(folder)
             if Path(f).suffix.lower() in supported],
            key=lambda f: (int(Path(f).stem)
                           if Path(f).stem.isdigit() else float('inf'))
        )

        if verbose:
            print(f"[Matcher] Building templates from {len(files)} images …")

        for fname in files:
            glyph_id = Path(fname).stem
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                if verbose:
                    print(f"  ⚠ Cannot read {fname} — skipped")
                continue
            feats = self._tmpl_extractor.extract(img, glyph_id=glyph_id)
            self.library.setdefault(glyph_id, []).append(feats)
            if verbose:
                print(f"  ✓  [{glyph_id:>4}]  "
                      f"nodes={feats.node_count:>3}  "
                      f"edges={feats.edge_count:>3}  "
                      f"loops={feats.loop_count}")

        if verbose:
            print(f"[Matcher] Library: {len(self.library)} classes\n")

    def register(self, glyph_id: str, image_bgr: np.ndarray) -> None:
        """Register one image as an additional template for glyph_id."""
        feats = self._tmpl_extractor.extract(image_bgr, glyph_id=glyph_id)
        self.library.setdefault(glyph_id, []).append(feats)

    def save(self, path: str) -> None:
        """Serialise template library (without graph objects) to disk."""
        slim: Dict[str, List[GlyphFeatures]] = {}
        for gid, fl in self.library.items():
            slim[gid] = []
            for f in fl:
                fc = GlyphFeatures(**{k: v for k, v in f.__dict__.items()
                                       if not k.startswith('_')})
                slim[gid].append(fc)
        with open(path, 'wb') as fh:
            pickle.dump(slim, fh)
        print(f"[Matcher] Saved {len(slim)} classes → {path}")

    def load(self, path: str) -> None:
        """Load a previously saved template library."""
        with open(path, 'rb') as fh:
            self.library = pickle.load(fh)
        print(f"[Matcher] Loaded {len(self.library)} classes ← {path}")

    # ── Recognition ───────────────────────────────────────────────────────────

    def recognise(self, query: GlyphFeatures,
                  top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Match a pre-computed GlyphFeatures against all templates.

        Returns
        -------
        list of (glyph_id, score) sorted best-first, length = top_k
        """
        # Stage 1: structural pre-filter (fast elimination)
        candidates = self._filter(query)

        # Stage 2: score — best template per class (best-of-N)
        best: Dict[str, float] = {}
        for gid in candidates:
            for tmpl in self.library[gid]:
                s = _score(query, tmpl)
                if gid not in best or s > best[gid]:
                    best[gid] = s

        return sorted(best.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def recognise_image(self, image_bgr: np.ndarray,
                        top_k: int = 3) -> List[Tuple[str, float]]:
        """Convenience: extract features from image, then recognise."""
        feats = self._query_extractor.extract(image_bgr)
        return self.recognise(feats, top_k)

    def recognise_features(self, feats: GlyphFeatures,
                           top_k: int = 3) -> List[Tuple[str, float]]:
        return self.recognise(feats, top_k)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _filter(self, q: GlyphFeatures) -> List[str]:
        tol = FILTER_TOL
        survivors = [
            gid for gid, tlist in self.library.items()
            if any(
                abs(q.node_count     - t.node_count)     <= tol['node']
                and abs(q.edge_count - t.edge_count)     <= tol['edge']
                and abs(q.loop_count - t.loop_count)     <= tol['loop']
                and abs(q.endpoint_count-t.endpoint_count)<= tol['endpoint']
                and abs(q.junction_count-t.junction_count)<= tol['junction']
                for t in tlist
            )
        ]
        # If nothing survives, fall back to all classes (no elimination)
        return survivors if survivors else list(self.library.keys())


# ── Scoring function ───────────────────────────────────────────────────────────

def _score(q: GlyphFeatures, t: GlyphFeatures) -> float:
    w = WEIGHTS

    def sc(a, b):
        """Scalar similarity ∈ [0,1]."""
        m = max(abs(a), abs(b), 1)
        return 1.0 - abs(a - b) / m

    def hc(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity of histograms ∈ [0,1]."""
        a = a + 1e-9;  b = b + 1e-9
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    s = (
        w['node']      * sc(q.node_count,      t.node_count)
      + w['edge']      * sc(q.edge_count,      t.edge_count)
      + w['loop']      * sc(q.loop_count,      t.loop_count)
      + w['endpoint']  * sc(q.endpoint_count,  t.endpoint_count)
      + w['junction']  * sc(q.junction_count,  t.junction_count)
      + w['angle']     * hc(q.angle_hist,      t.angle_hist)
      + w['length']    * hc(q.length_hist,     t.length_hist)
      + w['degree']    * hc(q.degree_hist,     t.degree_hist)
      + w['curvature'] * hc(q.curvature_hist,  t.curvature_hist)
      + w['junction_q']* hc(q.junction_quad,   t.junction_quad)
      + w['aspect']    * sc(q.aspect_ratio,    t.aspect_ratio)
      + w['principal'] * (1.0 - abs(q.principal_angle - t.principal_angle) / 180.0)
    )
    return round(float(s), 6)
