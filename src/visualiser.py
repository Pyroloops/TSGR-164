"""
visualiser.py  —  Output Generation
=====================================
Produces all visual and data outputs:
  1. annotated_plate.jpg    — plate with character bounding boxes + glyph labels
  2. character_strip.jpg    — grid of all crops with labels + confidence scores
  3. pipeline_stages.png    — 5-stage pipeline illustration for one example crop
  4. results_dashboard.png  — full statistical dashboard
  5. glyph_sequence.csv     — reading-order table
  6. recognition_results.json
"""

from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import networkx as nx

from segmenter import CharBox


# ── Palette (one colour per text line) ────────────────────────────────────────
_PALETTE = [
    (0,220,255),(0,255,140),(255,200,0),
    (200,80,255),(80,200,255),(255,120,60),
    (80,255,200),(255,80,160),(160,255,80),
]


def save_annotated_plate(plate_bgr: np.ndarray,
                         chars: List[CharBox],
                         results: List[Dict],
                         out_path: str,
                         scale: float = 3.0) -> None:
    """Plate image scaled up with coloured boxes + glyph-ID labels."""
    H, W = plate_bgr.shape[:2]
    vis  = cv2.resize(plate_bgr,
                      (int(W*scale), int(H*scale)),
                      interpolation=cv2.INTER_LINEAR)

    for c, r in zip(chars, results):
        col   = _PALETTE[c.line % len(_PALETTE)]
        conf  = r['confidence']
        thick = 2 if conf >= 0.6 else 1
        x, y  = int(c.x*scale),  int(c.y*scale)
        x2,y2 = int(c.x2*scale), int(c.y2*scale)
        cv2.rectangle(vis, (x,y), (x2,y2), col, thick)
        lbl = f"G{r['glyph_id']}"
        cv2.putText(vis, lbl, (x, max(y-2, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32*scale, col, 1, cv2.LINE_AA)

    cv2.imwrite(out_path, vis, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  [saved] {out_path}")


def save_character_strip(plate_bgr: np.ndarray,
                         chars: List[CharBox],
                         results: List[Dict],
                         out_path: str,
                         cols: int = 25,
                         cell: int = 64) -> None:
    """Grid of all character crops labelled with glyph ID + confidence."""
    H_pl, W_pl = plate_bgr.shape[:2]
    n    = len(chars)
    rows = (n + cols - 1) // cols
    strip= np.ones((rows*cell, cols*cell, 3), np.uint8) * 22

    for i, (c, r) in enumerate(zip(chars, results)):
        row, col = divmod(i, cols)
        y0, x0   = row*cell, col*cell
        pad = 4
        cx0=max(0,c.x-pad); cy0=max(0,c.y-pad)
        cx1=min(W_pl,c.x2+pad); cy1=min(H_pl,c.y2+pad)
        crop = plate_bgr[cy0:cy1, cx0:cx1]
        if crop.size == 0: continue
        crop_r = cv2.resize(crop, (cell-4, cell-18))
        strip[y0+18:y0+cell, x0+2:x0+cell-2] = crop_r

        conf = r['confidence']
        ctxt = (0,210,90) if conf >= 0.6 else (0,170,255) if conf >= 0.4 else (60,60,240)
        cv2.putText(strip, f"G{r['glyph_id']}",
                    (x0+2, y0+12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, ctxt, 1, cv2.LINE_AA)
        cv2.putText(strip, f"{conf:.2f}",
                    (x0+34, y0+12), cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                    (110,110,110), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, strip, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"  [saved] {out_path}")


def save_pipeline_stages(plate_bgr: np.ndarray,
                         example_char: CharBox,
                         example_feats,
                         out_path: str) -> None:
    """5-stage pipeline illustration for one example character crop."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 5), facecolor='#090912')
    titles = [
        '① Input\n(plate crop)',
        '② Depth Gradient\nFusion',
        '③ Binary\nEngraving Map',
        '④ Zhang–Suen\nSkeleton',
        '⑤ Skeleton\nGraph',
    ]
    gray = cv2.cvtColor(example_char.image, cv2.COLOR_BGR2GRAY) \
           if example_char.image.ndim == 3 else example_char.image

    skel  = getattr(example_feats, '_skel',   None)
    depth = getattr(example_feats, '_depth',  np.zeros_like(gray))
    bmap  = getattr(example_feats, '_binary', np.zeros_like(gray))

    # Stage images: skeleton display uses uint8 (0/255) for crisp rendering
    skel_display = (skel * 255).astype(np.uint8) if skel is not None \
                   else np.zeros_like(gray)

    imgs  = [gray, depth, bmap, skel_display, None]
    cmaps = ['gray', 'inferno', 'gray', 'gray', None]

    for ax, title, im, cmap in zip(axes, titles, imgs, cmaps):
        ax.set_facecolor('#090912')
        ax.set_title(title, color='#aaddff', fontsize=10, pad=5,
                     linespacing=1.4)
        ax.axis('off')

        if im is not None:
            ax.imshow(im, cmap=cmap, interpolation='nearest')
        else:
            # ── Skeleton Graph panel ─────────────────────────────────────────
            # Always draw the skeleton as background so structure is visible
            # even when the graph has very few formal nodes.
            if skel is not None and skel.any():
                ax.imshow(skel_display, cmap='gray', interpolation='nearest',
                          alpha=0.35)

            G = getattr(example_feats, '_graph', None)
            if G is not None and G.number_of_nodes() > 0:
                # NetworkX position: (col, row) → (x, y) for imshow axes
                pos = {n: (n[1], n[0]) for n in G.nodes()}

                # Draw all edges first (below nodes)
                nx.draw_networkx_edges(G, pos, ax=ax,
                                       edge_color='#00d4ff', width=2,
                                       alpha=0.9)

                # Colour nodes by role
                junctions = [n for n, d in G.degree() if d >= 3]
                endpoints  = [n for n, d in G.degree() if d == 1]
                loops      = [n for n, d in G.degree() if d == 2]  # pure-loop anchors

                if junctions:
                    nx.draw_networkx_nodes(G, pos, nodelist=junctions,
                                           ax=ax, node_color='#ff6b35',
                                           node_size=120)
                if endpoints:
                    nx.draw_networkx_nodes(G, pos, nodelist=endpoints,
                                           ax=ax, node_color='#ffd700',
                                           node_size=80)
                if loops:
                    nx.draw_networkx_nodes(G, pos, nodelist=loops,
                                           ax=ax, node_color='#aa44ff',
                                           node_size=60)

            elif skel is not None and skel.any():
                # Graph is empty but skeleton exists — show skeleton alone
                ax.imshow(skel_display, cmap='gray', interpolation='nearest')

    plt.suptitle('TSGR-164  Pipeline Stages  —  Copper Plate → Skeleton Graph',
                 color='white', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout(pad=1.5)
    plt.savefig(out_path, dpi=160, bbox_inches='tight', facecolor='#090912')
    plt.close()
    print(f"  [saved] {out_path}")


def save_results_dashboard(plate_bgr: np.ndarray,
                           chars: List[CharBox],
                           results: List[Dict],
                           num_lines: int,
                           out_path: str) -> None:
    """Full statistical results dashboard."""
    from collections import Counter

    confs = [r['confidence'] for r in results]
    high   = sum(1 for c in confs if c >= 0.6)
    medium = sum(1 for c in confs if 0.4 <= c < 0.6)
    low    = sum(1 for c in confs if c < 0.4)
    n      = len(results)

    fig = plt.figure(figsize=(24, 19), facecolor='#090912')
    gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.32,
                            left=0.04, right=0.97, top=0.93, bottom=0.04)

    fig.suptitle('TSGR-164  ·  Real Vatteluttu Copper Plate  —  Recognition Results',
                 color='white', fontsize=16, fontweight='bold', y=0.97)

    # ── A: plate thumbnail ────────────────────────────────────────────────────
    axA = fig.add_subplot(gs[0, :])
    axA.set_facecolor('#090912')
    # Draw annotated plate inline
    vis = plate_bgr.copy()
    for c, r in zip(chars, results):
        col = _PALETTE[c.line % len(_PALETTE)]
        cv2.rectangle(vis, (c.x,c.y), (c.x2,c.y2), col, 1)
        cv2.putText(vis, f"G{r['glyph_id']}", (c.x, max(c.y-2,6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, col, 1, cv2.LINE_AA)
    axA.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axA.set_title(
        f'{n} characters recognised across {num_lines} text lines  '
        f'|  Mean confidence = {np.mean(confs):.3f}',
        color='#aaddff', fontsize=11, pad=4)
    axA.axis('off')

    # ── B: confidence histogram ───────────────────────────────────────────────
    axB = fig.add_subplot(gs[1, 0])
    axB.set_facecolor('#111122')
    bins = np.linspace(0, 1, 21)
    _, edges, patches = axB.hist(confs, bins=bins,
                                  edgecolor='#090912', linewidth=0.5)
    for patch, left in zip(patches, edges[:-1]):
        patch.set_facecolor('#00d4ff' if left>=0.6 else '#ffa500' if left>=0.4 else '#ff4444')
    axB.axvline(np.mean(confs),   color='white',   ls='--', lw=1.5,
                label=f'μ={np.mean(confs):.3f}')
    axB.axvline(np.median(confs), color='#ffd700', ls=':',  lw=1.5,
                label=f'med={np.median(confs):.3f}')
    axB.set_xlabel('Confidence', color='white')
    axB.set_ylabel('Count', color='white')
    axB.set_title('Confidence Distribution', color='#aaddff', fontsize=11)
    axB.tick_params(colors='white')
    axB.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
    for sp in axB.spines.values(): sp.set_edgecolor('#333355')

    # ── C: pie chart ──────────────────────────────────────────────────────────
    axC = fig.add_subplot(gs[1, 1])
    axC.set_facecolor('#111122')
    sz=[s for s in [high,medium,low] if s>0]
    lb=[]; cl=[]
    if high:   lb.append(f'High ≥0.6\n({high})');   cl.append('#00d4ff')
    if medium: lb.append(f'Med 0.4–0.6\n({medium})');cl.append('#ffa500')
    if low:    lb.append(f'Low <0.4\n({low})');      cl.append('#ff4444')
    axC.pie(sz, labels=lb, colors=cl, autopct='%1.0f%%',
            textprops={'color':'white','fontsize':9},
            startangle=90, wedgeprops={'linewidth':1,'edgecolor':'#090912'})
    axC.set_title(f'Confidence Bands\n({n} characters)', color='#aaddff', fontsize=11)

    # ── D: per-line bar+line ──────────────────────────────────────────────────
    axD = fig.add_subplot(gs[1, 2])
    axD.set_facecolor('#111122')
    per_line_n = [sum(1 for r in results if r['line']==li+1)
                  for li in range(num_lines)]
    per_line_c = [np.mean([r['confidence'] for r in results if r['line']==li+1])
                  for li in range(num_lines)]
    axD.bar(range(1,num_lines+1), per_line_n, color='#00d4ff',
            edgecolor='#090912', alpha=0.85)
    ax2 = axD.twinx()
    ax2.plot(range(1,num_lines+1), per_line_c, 'o-', color='#ffd700', lw=2, ms=6)
    ax2.set_ylim(0,1); ax2.set_ylabel('Mean Conf.', color='#ffd700')
    ax2.tick_params(colors='#ffd700')
    axD.set_xlabel('Text Line', color='white')
    axD.set_ylabel('Char Count', color='white')
    axD.set_title('Characters & Confidence per Line', color='#aaddff', fontsize=11)
    axD.tick_params(colors='white')
    for sp in axD.spines.values(): sp.set_edgecolor('#333355')

    # ── E: glyph frequency ────────────────────────────────────────────────────
    axE = fig.add_subplot(gs[2, :2])
    axE.set_facecolor('#111122')
    freq   = Counter([r['glyph_id'] for r in results])
    top20  = freq.most_common(20)
    g_ids  = [f"G{g}" for g,_ in top20]
    counts = [c for _,c in top20]
    bar_c  = ['#00d4ff' if counts[i]==max(counts) else '#0088aa'
               for i in range(len(counts))]
    axE.bar(range(len(g_ids)), counts, color=bar_c, edgecolor='#090912', alpha=0.9)
    axE.set_xticks(range(len(g_ids)))
    axE.set_xticklabels(g_ids, rotation=45, ha='right', color='white', fontsize=8)
    axE.set_ylabel('Occurrences', color='white')
    axE.tick_params(colors='white')
    axE.set_title('Top 20 Most Frequent Glyphs', color='#aaddff', fontsize=11)
    for sp in axE.spines.values(): sp.set_edgecolor('#333355')

    # ── F: stats panel ────────────────────────────────────────────────────────
    axF = fig.add_subplot(gs[2, 2])
    axF.set_facecolor('#111122'); axF.axis('off')
    rows_txt = [
        ('Script',            'Vatteluttu'),
        ('Glyph classes',     '164'),
        ('Characters found',  str(n)),
        ('Text lines',        str(num_lines)),
        ('Mean confidence',   f'{np.mean(confs):.4f}'),
        ('Median confidence', f'{np.median(confs):.4f}'),
        ('Min / Max',         f'{np.min(confs):.3f} / {np.max(confs):.3f}'),
        ('High conf ≥0.6',    f'{high}  ({100*high//n if n else 0}%)'),
        ('Medium 0.4–0.6',    f'{medium}  ({100*medium//n if n else 0}%)'),
        ('Low conf <0.4',     f'{low}  ({100*low//n if n else 0}%)'),
        ('Method',            'Skeleton Graph Matching'),
        ('Training data',     'NONE'),
        ('ML model',          'NONE'),
    ]
    for j, (k, v) in enumerate(rows_txt):
        y2 = 0.96 - j*0.074
        axF.text(0.02, y2, k+':', color='#88aacc', fontsize=9,
                 transform=axF.transAxes)
        col = '#00ff88' if v in ('NONE','Skeleton Graph Matching') else 'white'
        axF.text(0.52, y2, v, color=col, fontsize=9,
                 fontweight='bold', transform=axF.transAxes)
    axF.set_title('System Statistics', color='#aaddff', fontsize=11, pad=6)

    # ── G: reading order sequence ─────────────────────────────────────────────
    axG = fig.add_subplot(gs[3, :])
    axG.set_facecolor('#0d0d1e'); axG.axis('off')
    axG.set_title('Reading-Order Glyph Sequence  (line by line, left→right)',
                  color='#aaddff', fontsize=11, pad=4)
    y_pos = 0.90
    for li in range(num_lines):
        lr   = [r for r in results if r['line']==li+1]
        seq  = '  '.join(f"G{r['glyph_id']}" for r in lr)
        mc   = np.mean([r['confidence'] for r in lr]) if lr else 0
        col  = '#00d4ff' if mc>=0.6 else '#ffa500' if mc>=0.4 else '#ff8888'
        axG.text(0.005, y_pos, f'L{li+1}:', color='#aaddff',
                 fontsize=8, fontweight='bold', transform=axG.transAxes)
        axG.text(0.04, y_pos, seq, color=col, fontsize=7.5,
                 transform=axG.transAxes, fontfamily='monospace')
        y_pos -= 0.10

    plt.savefig(out_path, dpi=160, bbox_inches='tight', facecolor='#090912')
    plt.close()
    print(f"  [saved] {out_path}")


def save_json(results: List[Dict], plate_path: str,
              plate_shape: tuple, num_lines: int,
              out_path: str) -> None:
    """Full JSON output."""
    confs = [r['confidence'] for r in results]
    data  = {
        'system':           'TSGR-164',
        'script':           'Vatteluttu',
        'plate_image':      str(plate_path),
        'plate_size':       {'width': plate_shape[1], 'height': plate_shape[0]},
        'total_characters': len(results),
        'text_lines':       num_lines,
        'mean_confidence':  round(float(np.mean(confs)), 4),
        'median_confidence':round(float(np.median(confs)), 4),
        'reading_order_sequence': [r['glyph_id'] for r in results],
        'characters': [
            {
                'char_idx':   r['char_idx'],
                'line':       r['line'],
                'pos_in_line':r['pos'],
                'bbox':       {'x':r['x'],'y':r['y'],'w':r['w'],'h':r['h']},
                'glyph_id':   r['glyph_id'],
                'confidence': r['confidence'],
                'top3_matches': [{'glyph_id':g,'score':s} for g,s in r['top3']],
            }
            for r in results
        ],
    }
    class _Enc(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            return super().default(o)

    with open(out_path, 'w') as f:
        json.dump(data, f, indent=2, cls=_Enc)
    print(f"  [saved] {out_path}")


def save_csv(results: List[Dict], out_path: str) -> None:
    """CSV reading-order table."""
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['char_idx','line','pos_in_line','glyph_id','confidence',
                    'top2_glyph','top2_conf','top3_glyph','top3_conf',
                    'x','y','w','h'])
        for r in results:
            t3 = r['top3']
            w.writerow([
                r['char_idx'], r['line'], r['pos'],
                r['glyph_id'], r['confidence'],
                t3[1][0] if len(t3)>1 else '', t3[1][1] if len(t3)>1 else '',
                t3[2][0] if len(t3)>2 else '', t3[2][1] if len(t3)>2 else '',
                r['x'], r['y'], r['w'], r['h'],
            ])
    print(f"  [saved] {out_path}")
