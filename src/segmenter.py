"""
segmenter.py  —  Character Segmentation for Vatteluttu Copper Plate Inscriptions
=================================================================================
Extracts individual character regions from a full copper plate scan.

Algorithm
---------
1. Binarise  : white-on-dark Otsu/fixed threshold
2. Line find : horizontal projection profile → 9 text lines
3. Per-line  : connected components (no dilation) → merge tiny gaps (≤3px)
4. Split     : wide blobs (> SPLIT_ABOVE) cut at near-zero column-projection valleys
5. Filter    : discard fragments < MIN_W × MIN_H
6. Output    : list of CharBox (x, y, w, h, line, pos, image)
"""

from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from scipy.signal import find_peaks


# ── Tunable constants ──────────────────────────────────────────────────────────
BINARY_THRESH   = 130      # global threshold — script pixels are bright
SPLIT_ABOVE     = 32       # split blobs wider than this (px)
MERGE_BELOW     = 8        # merge leftover pieces smaller than this back
MIN_W           = 6        # discard chars narrower than this
MIN_H           = 3        # discard chars shorter than this
MIN_AREA        = 25       # discard chars with fewer foreground pixels
BLOB_MERGE_GAP  = 3        # gap (px) within which adjacent blobs are merged
LINE_PEAK_DIST  = 14       # min distance (px) between detected text-line peaks
LINE_PEAK_THR   = 0.15     # fraction of max projection to count as a line peak
VALLEY_THRESH   = 0.05     # col-projection fraction below which we cut


@dataclass
class CharBox:
    """One segmented character region."""
    x:       int
    y:       int
    w:       int
    h:       int
    line:    int            # 0-based line index
    pos:     int            # 0-based position within line
    image:   np.ndarray = field(default=None, repr=False)   # BGR crop

    @property
    def x2(self): return self.x + self.w
    @property
    def y2(self): return self.y + self.h
    @property
    def center(self): return (self.x + self.w//2, self.y + self.h//2)
    @property
    def area(self): return self.w * self.h


# ── Public API ─────────────────────────────────────────────────────────────────

class CopperPlateSegmenter:
    """
    Parameters
    ----------
    binary_thresh  : pixel value above which script pixels are detected
    split_above    : blob widths wider than this are sub-split
    pad            : pixels of padding added around each character crop
    """

    def __init__(self,
                 binary_thresh: int = BINARY_THRESH,
                 split_above:   int = SPLIT_ABOVE,
                 pad:           int = 4):
        self.binary_thresh = binary_thresh
        self.split_above   = split_above
        self.pad           = pad

    # ── Main entry ────────────────────────────────────────────────────────────

    def segment(self, plate_bgr: np.ndarray,
                verbose: bool = False) -> List[CharBox]:
        """
        Segment `plate_bgr` into individual character regions.
        Returns a list of CharBox in reading order (top→bottom, left→right).
        """
        gray   = _to_gray(plate_bgr)
        binary = self._binarise(gray)
        bands  = self._find_line_bands(binary, gray.shape[0])

        if verbose:
            print(f"[Segmenter] {len(bands)} text lines detected")

        chars: List[CharBox] = []
        for li, (y_top, y_bot) in enumerate(bands):
            line_chars = self._segment_line(binary, gray.shape[1],
                                            y_top, y_bot)
            for ci, (x, y, w, h) in enumerate(line_chars):
                # Crop with padding
                pad = self.pad
                x0 = max(0, x - pad);  y0 = max(0, y - pad)
                x1 = min(plate_bgr.shape[1], x+w+pad)
                y1 = min(plate_bgr.shape[0], y+h+pad)
                crop = plate_bgr[y0:y1, x0:x1]
                chars.append(CharBox(x=x, y=y, w=w, h=h,
                                     line=li, pos=ci, image=crop))

        if verbose:
            print(f"[Segmenter] {len(chars)} characters extracted")
            for li in range(len(bands)):
                n = sum(1 for c in chars if c.line == li)
                print(f"  Line {li+1}: {n} chars")

        return chars

    def annotate(self, plate_bgr: np.ndarray,
                 chars: List[CharBox],
                 labels: Optional[List[str]] = None,
                 scale: float = 1.0) -> np.ndarray:
        """Draw bounding boxes (+ optional glyph labels) on a copy of the plate."""
        if scale != 1.0:
            H, W = plate_bgr.shape[:2]
            vis = cv2.resize(plate_bgr,
                             (int(W*scale), int(H*scale)),
                             interpolation=cv2.INTER_LINEAR)
        else:
            vis = plate_bgr.copy()

        palette = [
            (0,220,255),(0,255,140),(255,200,0),
            (200,80,255),(80,200,255),(255,120,60),
            (80,255,200),(255,80,160),(160,255,80),
        ]
        for i, c in enumerate(chars):
            col  = palette[c.line % len(palette)]
            x, y = int(c.x*scale), int(c.y*scale)
            x2,y2= int(c.x2*scale), int(c.y2*scale)
            cv2.rectangle(vis, (x,y), (x2,y2), col, 1)
            lbl = labels[i] if (labels and i < len(labels)) else str(i+1)
            cv2.putText(vis, lbl, (x, max(y-2, 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30*scale, col, 1, cv2.LINE_AA)
        return vis

    # ── Internals ─────────────────────────────────────────────────────────────

    def _binarise(self, gray: np.ndarray) -> np.ndarray:
        """White script on dark background → binary mask."""
        _, binary = cv2.threshold(gray, self.binary_thresh, 255,
                                  cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=1)
        return binary

    def _find_line_bands(self, binary: np.ndarray, H: int) -> List[Tuple[int,int]]:
        """Detect horizontal text-line bands from projection profile."""
        proj     = binary.sum(axis=1).astype(float)
        smoothed = np.convolve(proj, np.ones(5)/5, mode='same')
        peaks, _ = find_peaks(smoothed,
                              height   = smoothed.max() * LINE_PEAK_THR,
                              distance = LINE_PEAK_DIST)

        bands = []
        for i, pk in enumerate(peaks):
            y_top = max(0, (peaks[i-1]+pk)//2 if i > 0             else pk - LINE_PEAK_DIST)
            y_bot = min(H, (pk+peaks[i+1])//2 if i < len(peaks)-1  else pk + LINE_PEAK_DIST)
            bands.append((y_top, y_bot))
        return bands

    def _segment_line(self, binary: np.ndarray, W: int,
                      y_top: int, y_bot: int) -> List[Tuple[int,int,int,int]]:
        """Segment one text line. Returns sorted list of (x,y,w,h)."""
        line_bin = binary[y_top:y_bot, :]

        # Step 1: connected components (no dilation — preserve inter-char gaps)
        n, _, stats, _ = cv2.connectedComponentsWithStats(
            line_bin, connectivity=8)

        blobs = []
        for i in range(1, n):
            bx = stats[i, cv2.CC_STAT_LEFT]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            ba = stats[i, cv2.CC_STAT_AREA]
            if ba < 8 or bw < 3 or bh < 2:
                continue
            blobs.append({'x1': bx, 'x2': bx + bw})
        blobs.sort(key=lambda b: b['x1'])

        # Step 2: merge blobs with tiny gap (broken strokes of same char)
        merged: List[Tuple[int,int]] = []
        if blobs:
            cur_x1, cur_x2 = blobs[0]['x1'], blobs[0]['x2']
            for b in blobs[1:]:
                if b['x1'] - cur_x2 <= BLOB_MERGE_GAP:
                    cur_x2 = max(cur_x2, b['x2'])
                else:
                    merged.append((cur_x1, cur_x2))
                    cur_x1, cur_x2 = b['x1'], b['x2']
            merged.append((cur_x1, cur_x2))

        # Step 3: split wide blobs at column-projection valleys
        segments: List[Tuple[int,int]] = []
        for (xs, xe) in merged:
            if xe - xs > self.split_above:
                subs = _col_split(binary, xs, xe, y_top, y_bot)
                segments.extend(subs)
            else:
                segments.append((xs, xe))

        # Step 4: merge tiny leftover pieces (< MERGE_BELOW) with neighbour
        final: List[Tuple[int,int]] = []
        for xs, xe in segments:
            w = xe - xs
            if w < MERGE_BELOW and final:
                px0, px1 = final[-1]
                if xs - px1 <= 5:
                    final[-1] = (px0, xe)
                    continue
            final.append((xs, xe))

        # Step 5: get tight bboxes and filter
        result = []
        for xs, xe in final:
            bb = _tight_bbox(binary, xs, xe, y_top, y_bot)
            if bb is None:
                continue
            x, y, w, h = bb
            if w < MIN_W or h < MIN_H:
                continue
            # Count foreground pixels for area filter
            sub  = binary[y_top:y_bot, xs:xe]
            area = int((sub > 0).sum())
            if area < MIN_AREA:
                continue
            result.append((x, y, w, h))

        result.sort(key=lambda c: c[0])
        return result


# ── Helpers ────────────────────────────────────────────────────────────────────

def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _col_split(binary: np.ndarray,
               x_start: int, x_end: int,
               y_top: int,   y_bot: int,
               min_piece: int = MERGE_BELOW) -> List[Tuple[int,int]]:
    """
    Split a column range [x_start, x_end) at near-zero projection valleys.
    Returns list of (x_start, x_end) sub-ranges.
    """
    strip = binary[y_top:y_bot, x_start:x_end].astype(float)
    cp    = strip.sum(axis=0)
    n     = len(cp)

    local_max = cp.max()
    if local_max == 0:
        return [(x_start, x_end)]

    cut_thresh = local_max * VALLEY_THRESH
    cut_mask   = (cp <= cut_thresh)

    segments = []
    in_cut   = False
    cut_s    = 0
    seg_s    = 0

    for c in range(n):
        if cut_mask[c] and not in_cut:
            in_cut = True
            cut_s  = c
        elif not cut_mask[c] and in_cut:
            in_cut   = False
            cut_mid  = (cut_s + c) // 2
            seg_w    = cut_mid - seg_s
            if seg_w >= min_piece:
                segments.append((x_start + seg_s, x_start + cut_mid))
            seg_s = cut_mid

    last_w = n - seg_s
    if last_w >= min_piece:
        segments.append((x_start + seg_s, x_end))

    return segments if segments else [(x_start, x_end)]


def _tight_bbox(binary: np.ndarray,
                xs: int, xe: int,
                y_top: int, y_bot: int
                ) -> Optional[Tuple[int,int,int,int]]:
    """Tight bounding box of foreground pixels in column range."""
    sub  = binary[y_top:y_bot, xs:xe]
    rows = np.where(sub.sum(axis=1) > 0)[0]
    cols = np.where(sub.sum(axis=0) > 0)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return (xs + cols[0],
            y_top + rows[0],
            int(cols[-1] - cols[0] + 1),
            int(rows[-1] - rows[0] + 1))
