# TSGR-164  
## Topology-Based Skeleton Graph Recognition for Vatteluttu Copper Plate Inscriptions

Deterministic, training-free OCR for 164-class Vatteluttu script engraved on copper plates.  
**No CNN. No training data. Pure geometry.**

---

## Project Structure

```
tsgr164_project/
├── run.py                  ← Main CLI (build / run / test)
├── requirements.txt
├── src/
│   ├── segmenter.py        ← Character extraction from plate image
│   ├── features.py         ← Skeleton-graph feature extraction
│   ├── matcher.py          ← Template library + structural matching
│   └── visualiser.py       ← All output generation
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Build template library (one time)

```bash
python run.py build \
  --glyphs ./glyphs/ \
  --save   templates.pkl
```

- `--glyphs` : folder containing **1.png, 2.png … 164.png** (your binary Vatteluttu glyphs)
- `--save`   : output `.pkl` file to reuse for all future recognitions

---

### Step 2 — Recognise a copper plate

```bash
python run.py run \
  --templates templates.pkl \
  --plate     plate.jpg \
  --out-dir   ./output/
```

**Optional tuning flags:**

| Flag | Default | Meaning |
|---|---|---|
| `--threshold` | 130 | Pixel brightness cutoff for script detection |
| `--split-above` | 32 | Split blobs wider than this (px) into sub-characters |
| `--pad` | 4 | Pixels of padding around each character crop |
| `--scale` | 3.0 | Scale factor for annotated output image |
| `--top-k` | 3 | How many top matches to report per character |

**Outputs saved in `--out-dir`:**

| File | Contents |
|---|---|
| `annotated_plate.jpg` | Plate with coloured boxes + glyph labels (one colour per line) |
| `character_strip.jpg` | Grid of all cropped characters with G-ID + confidence |
| `pipeline_stages.png` | 5-stage pipeline illustration for best-matched character |
| `results_dashboard.png` | Full statistical dashboard |
| `recognition_results.json` | Complete results including top-3 matches per character |
| `glyph_sequence.csv` | Reading-order table: line, pos, glyph_id, confidence, bbox |

---

### Step 3 — Test on a single character image (optional)

```bash
python run.py test \
  --templates templates.pkl \
  --image     single_char.png \
  --top-k 5
```

Add `--binary` if the image is already a clean binary glyph (no plate processing needed).

---

## Algorithm

```
Copper Plate Image
      │
      ▼  Binary threshold (white script on dark)
      │
      ▼  Horizontal projection profile → 9 text line bands
      │
      ▼  Per-line: connected components (no dilation)
      │           merge broken strokes (gap ≤ 3px)
      │           split wide blobs at column-projection valleys
      │           tight bounding-box per character
      │
      ▼  For each character crop:
         ┌─ CLAHE normalisation
         ├─ Otsu binarisation
         ├─ Zhang–Suen skeletonisation
         ├─ Skeleton → graph (nodes = endpoints + junctions)
         └─ Feature extraction:
              · Depth-weighted angle histogram  [36 bins]  ← dominant
              · Stroke length histogram         [8 bins]
              · Node degree histogram           [5 bins]
              · Curvature histogram             [8 bins]
              · Junction quadrant distribution  [4 bins]
              · Scalar topology: nodes, edges, loops, endpoints, junctions
              · Skeleton PCA: aspect ratio, principal angle
      │
      ▼  Structural pre-filter: eliminate ~80% of 164 classes by topology
      │
      ▼  Weighted cosine + scalar scoring:
         Score = 0.30·angle + 0.10·length + 0.07·degree
               + 0.07·node + 0.07·edge + 0.10·loop
               + 0.06·endpoint + 0.06·junction + ...
      │
      ▼  Best match → (glyph_id, confidence)
```

---

## Tuning Guide

**Too few characters found** → lower `--threshold` (e.g. 110) or `--split-above` (e.g. 25)  
**Too many boxes (over-split)** → raise `--split-above` (e.g. 40) or `--threshold` (e.g. 140)  
**Low confidence across the board** → the plate scan may need higher DPI or CLAHE pre-processing  
**Specific glyphs confused** → re-register that template multiple times with variations via `matcher.register()`

---

## Patent Claims

1. Depth-gradient-aware skeleton extraction for copper-engraved scripts  
2. Skeleton-to-graph topology conversion with depth-weighted edge attributes  
3. Projection-profile-based character segmentation with recursive valley splitting  
4. Multi-feature structural matching: depth-weighted angle histogram + loop count + degree sequence + junction spatial distribution  
5. Deterministic 164-class elimination-based classification  
6. Rotation/scale-invariant structural scoring  
