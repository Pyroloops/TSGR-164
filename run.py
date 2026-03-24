#!/usr/bin/env python3
"""
run.py  —  TSGR-164 Main CLI
==============================
Topology-Based Skeleton Graph Recognition for Vatteluttu Copper Plate Inscriptions.

Commands
--------
build   Build template library from 164 glyph images
run     Recognise characters in a copper plate image
test    Test recognition on a single character image

Examples
--------
# Step 1 — build templates (one time):
python run.py build --glyphs ./glyphs/ --save templates.pkl

# Step 2 — run on copper plate:
python run.py run --templates templates.pkl --plate plate.jpg --out-dir ./output/

# Step 3 (optional) — test on single crop:
python run.py test --templates templates.pkl --image crop.png --top-k 5
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ── make src/ importable ──────────────────────────────────────────────────────
SRC = Path(__file__).parent / 'src'
sys.path.insert(0, str(SRC))

from segmenter  import CopperPlateSegmenter
from features   import FeatureExtractor
from matcher    import TSGR164Matcher
from visualiser import (save_annotated_plate, save_character_strip,
                        save_pipeline_stages, save_results_dashboard,
                        save_json, save_csv)


# ════════════════════════════════════════════════════════════════════════════════
# BUILD
# ════════════════════════════════════════════════════════════════════════════════

def cmd_build(args):
    if not os.path.isdir(args.glyphs):
        sys.exit(f'ERROR: glyph folder not found: {args.glyphs}')

    matcher = TSGR164Matcher()
    matcher.build_from_folder(args.glyphs, verbose=True)
    matcher.save(args.save)
    print(f'[build] Done → {args.save}')


# ════════════════════════════════════════════════════════════════════════════════
# RUN (full plate)
# ════════════════════════════════════════════════════════════════════════════════

def cmd_run(args):
    # ── load ──────────────────────────────────────────────────────────────────
    matcher = TSGR164Matcher()
    matcher.load(args.templates)

    plate = cv2.imread(args.plate)
    if plate is None:
        sys.exit(f'ERROR: cannot read plate image: {args.plate}')
    print(f'[run] Plate: {plate.shape[1]}×{plate.shape[0]} px')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── segment ───────────────────────────────────────────────────────────────
    print('\n[run] Segmenting …')
    t0   = time.time()
    seg  = CopperPlateSegmenter(
        binary_thresh = args.threshold,
        split_above   = args.split_above,
        pad           = args.pad,
    )
    chars = seg.segment(plate, verbose=True)
    t_seg = time.time() - t0

    if not chars:
        sys.exit('[run] ERROR: no characters found. '
                 'Try adjusting --threshold or --split-above.')

    # ── recognise ─────────────────────────────────────────────────────────────
    print(f'\n[run] Recognising {len(chars)} characters …')
    extractor = FeatureExtractor(is_binary=False)
    results   = []
    t0        = time.time()

    for i, c in enumerate(chars):
        feats   = extractor.extract(c.image)
        matches = matcher.recognise(feats, top_k=args.top_k)
        top_id  = matches[0][0] if matches else '?'
        top_sc  = matches[0][1] if matches else 0.0
        results.append(dict(
            char_idx   = i+1,
            line       = c.line+1,
            pos        = c.pos+1,
            x=c.x, y=c.y, w=c.w, h=c.h,
            glyph_id   = top_id,
            confidence = round(top_sc, 4),
            top3       = [(g, round(s,4)) for g,s in matches[:3]],
            _feats     = feats,
        ))
        if (i+1) % 50 == 0 or (i+1) == len(chars):
            print(f'  [{i+1:>4}/{len(chars)}] …')

    t_rec  = time.time() - t0
    confs  = [r['confidence'] for r in results]
    num_lines = max(c.line for c in chars) + 1

    # ── outputs ───────────────────────────────────────────────────────────────
    print('\n[run] Saving outputs …')

    save_annotated_plate(plate, chars, results,
                         str(out_dir / 'annotated_plate.jpg'),
                         scale=args.scale)

    save_character_strip(plate, chars, results,
                         str(out_dir / 'character_strip.jpg'))

    # Pipeline stages for the first high-confidence character
    best_idx = max(range(len(results)), key=lambda i: results[i]['confidence'])
    save_pipeline_stages(plate, chars[best_idx],
                         results[best_idx]['_feats'],
                         str(out_dir / 'pipeline_stages.png'))

    save_results_dashboard(plate, chars, results, num_lines,
                           str(out_dir / 'results_dashboard.png'))

    save_json(results, args.plate, plate.shape, num_lines,
              str(out_dir / 'recognition_results.json'))

    save_csv(results, str(out_dir / 'glyph_sequence.csv'))

    # ── summary ───────────────────────────────────────────────────────────────
    print(f'\n{"─"*55}')
    print(f'  Characters found : {len(chars)}')
    print(f'  Text lines       : {num_lines}')
    print(f'  Mean confidence  : {np.mean(confs):.4f}')
    print(f'  Median confidence: {np.median(confs):.4f}')
    print(f'  High conf ≥0.6   : {sum(1 for c in confs if c>=0.6)}/{len(results)}')
    print(f'  Segmentation time: {t_seg:.2f}s')
    print(f'  Recognition time : {t_rec:.2f}s  '
          f'({t_rec/len(results)*1000:.1f} ms/char)')
    print(f'{"─"*55}')

    print('\n  Reading-order glyph sequence:')
    for li in range(num_lines):
        lr  = [r for r in results if r['line']==li+1]
        seq = '→'.join(f"G{r['glyph_id']}" for r in lr)
        print(f'  L{li+1}: {seq}')


# ════════════════════════════════════════════════════════════════════════════════
# TEST (single image)
# ════════════════════════════════════════════════════════════════════════════════

def cmd_test(args):
    matcher = TSGR164Matcher()
    matcher.load(args.templates)

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f'ERROR: cannot read image: {args.image}')

    extractor = FeatureExtractor(is_binary=args.binary)
    feats     = extractor.extract(img)

    print(f'[test] {args.image}')
    print(f'  nodes={feats.node_count}  edges={feats.edge_count}  '
          f'loops={feats.loop_count}  '
          f'endpoints={feats.endpoint_count}  junctions={feats.junction_count}')

    matches = matcher.recognise(feats, top_k=args.top_k)

    print(f'\n  Top-{args.top_k} matches:')
    print(f'  {"Rank":<5} {"Glyph":>7} {"Score":>8}  Bar')
    print('  ' + '─'*42)
    for rank, (gid, score) in enumerate(matches, 1):
        bar = '█' * int(score * 25)
        print(f'  {rank:<5} G{gid:>5}  {score:>8.4f}  {bar}')


# ════════════════════════════════════════════════════════════════════════════════
# ARGUMENT PARSER
# ════════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        prog='run.py',
        description='TSGR-164: Topology-Based Skeleton Graph Recognition — Vatteluttu',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest='cmd', required=True)

    # build ──────────────────────────────────────────────────────────────────
    pb = sub.add_parser('build', help='Build template library from glyph images')
    pb.add_argument('--glyphs', required=True, metavar='DIR',
                    help='Folder with 1.png … 164.png')
    pb.add_argument('--save',   required=True, metavar='FILE',
                    help='Output .pkl path')

    # run ────────────────────────────────────────────────────────────────────
    pr = sub.add_parser('run', help='Recognise a full copper plate image')
    pr.add_argument('--templates',   required=True, metavar='FILE')
    pr.add_argument('--plate',       required=True, metavar='FILE')
    pr.add_argument('--out-dir',     default='./output/', metavar='DIR')
    pr.add_argument('--top-k',       type=int,   default=3)
    pr.add_argument('--threshold',   type=int,   default=130,
                    help='Binary threshold for script detection (default 130)')
    pr.add_argument('--split-above', type=int,   default=32,
                    help='Split blobs wider than this px (default 32)')
    pr.add_argument('--pad',         type=int,   default=4,
                    help='Padding added around each character crop (default 4)')
    pr.add_argument('--scale',       type=float, default=3.0,
                    help='Scale factor for annotated output image (default 3.0)')

    # test ───────────────────────────────────────────────────────────────────
    pt = sub.add_parser('test', help='Test on a single character image')
    pt.add_argument('--templates', required=True, metavar='FILE')
    pt.add_argument('--image',     required=True, metavar='FILE')
    pt.add_argument('--top-k',     type=int, default=5)
    pt.add_argument('--binary',    action='store_true',
                    help='Image is already a clean binary glyph')

    args = p.parse_args()
    {'build': cmd_build, 'run': cmd_run, 'test': cmd_test}[args.cmd](args)


if __name__ == '__main__':
    main()
