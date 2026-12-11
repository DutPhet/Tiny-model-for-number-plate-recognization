"""Replay annotated video windows through both demo backends without changing their settings.

Run from the project root: python -m scripts.eval.diagnose_plate_pipeline --out report/diagnostics/probe.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from demo.engine import DemoEngine
from demo.registry import DemoSelectionConfig
from edge_alpr.pipeline import _box_iou
from edge_alpr.zones import extract_vehicle_roi, is_in_capture_zone


def contains(box, point):
    return bool(np.all(box[:2] <= point) and np.all(box[2:] >= point))


def overlap(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = size.prod()
    areas = [np.prod(r[2:] - r[:2]) for r in (a, b)]
    return inter / (sum(areas) - inter), inter / min(areas)


def spatial_pairs(old, new, threshold):
    """One-to-one spatial correspondence, independent of the tracker IDs."""
    candidates = [(float(_box_iou(a, b)), i, j) for i, a in enumerate(old) for j, b in enumerate(new)]
    used_a, used_b = set(), set()
    for value, i, j in sorted(candidates, reverse=True):
        if value < threshold:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            yield value, i, j


def box_metrics(detections, previous, counts, jitter):
    boxes = [d.box_xyxy for d in detections if d.cls_id == 1]
    counts['motorcycle_boxes'] += len(boxes)
    jitter.extend(x for x, _, _ in spatial_pairs(previous, boxes, .10))
    for i, det in enumerate(detections):
        a = det.box_xyxy
        for other in detections[i+1:]:
            b = other.box_xyxy
            iou, ioa = overlap(a, b)
            if det.cls_id != other.cls_id:
                counts['cross'] += int(iou >= .55)
                continue
            counts['nested'] += int(ioa >= .75)
            width = min(a[2]-a[0], b[2]-b[0])
            height = max(a[3]-a[1], b[3]-b[1])
            same_bottom = abs(a[3]-b[3]) <= .15 * height
            same_center = abs(a[0]+a[2]-b[0]-b[2]) <= .80 * width
            counts['split_geometry'] += int(same_bottom and same_center and (iou >= .42 or ioa >= .65))
    return boxes


def anchors_for_window(cap, spec, start, length):
    """Keep only locally re-identified patches near each manually marked frame."""
    anchors = []
    for a in spec['anchors']:
        if not start <= a['frame'] < start + length:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, a['frame'])
        ok, frame = cap.read()
        if not ok:
            raise ValueError(a['frame'])
        h, w = frame.shape[:2]
        scale = np.tile([w / spec['reference_hw'][1], h / spec['reference_hw'][0]], 2)
        box = np.rint(np.array(a['plate']) * scale).astype(int)
        x, y, r, b = box
        gray = cv2.cvtColor(frame[y:b, x:r], cv2.COLOR_BGR2GRAY)
        anchors.append((a, box, np.asarray(a['vehicle']) * scale, gray))
    return anchors


def locate(frame, index, anchors):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hits = {}
    for a, box, vehicle, template in anchors:
        delta = abs(index - a['frame'])
        if delta > 23:
            continue
        moved = box
        if delta:
            x, y, r, b = box
            margin = min(100, 8 + 5 * delta)
            left, top = max(0, x-margin), max(0, y-margin)
            region = gray[top:b+margin, left:r+margin]
            scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
            if score < .82:
                continue
            moved = box + np.tile([left+dx-x, top+dy-y], 2)
        hits[a['name']] = (moved, vehicle, delta == 0)
    return hits


def run_window(source, spec, start, length, mode, out, provider):
    cap = cv2.VideoCapture(str(source))
    try:
        anchors = anchors_for_window(cap, spec, start, length)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        fps = cap.get(cv2.CAP_PROP_FPS)
        with DemoEngine() as engine:
            info = engine.load(DemoSelectionConfig(mode=mode, provider=provider))
            for module, filename in info['models'].items():
                if module in out['models']:
                    continue
                path = Path(filename)
                sidecar = path.with_suffix('.meta.json')
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                assert sha == json.loads(sidecar.read_text(encoding='utf-8'))['onnx_sha256']
                out['models'][module] = {'path': str(path), 'sidecar': str(sidecar), 'sha256': sha,
                                         'provider': info['model_providers'][module]}
            p = engine.pipeline
            aggregate = out[mode]
            peaks, locks = {}, {}
            previous_tracks = {}
            previous_boxes = {}
            observed_ids = defaultdict(list)
            if mode == 'traffic':
                m1 = p.vehicle_detector
                baseline_decode, baseline_infer = m1.decode, p.worker.infer_jobs
                low = copy(p.plate_detector)
                low.cfg = {**low.cfg, 'm2': {**low.cfg['m2'], 'score_thresh': .20}}
                score = p.cfg['m1']['score_floor']
                out['settings'] = {'conf': score, 'nms': p.cfg['m1']['nms_iou'], 'm2': p.cfg['m2'],
                                   'voting': p.cfg['voting'], 'tracker': p.cfg['tracker'],
                                   'batch': p.dispatcher.max_plate_batch, 'view': p.dispatcher.view_mode}

                def decode(raw, lb):
                    nonlocal actual_moto
                    cfg = m1.cfg['m1']
                    floor = cfg['score_floor']
                    answers = {}
                    try:
                        for conf in sorted({.08, .35, score, floor}):
                            cfg['score_floor'] = conf
                            ds = baseline_decode(raw, lb)
                            answers[conf] = ds
                            key = str(conf)
                            totals = out['m1'][key]
                            boxes = box_metrics(ds, previous_boxes.get(key, []), totals, out['ious'][key])
                            previous_boxes[key] = boxes
                            for plate, vehicle, manual in labels.values():
                                if manual:
                                    covered = any(contains(b, (plate[:2]+plate[2:])/2) for b in boxes)
                                    totals['manual_covered'] += int(covered)
                                    nearest = max(boxes, key=lambda b: _box_iou(b, vehicle), default=None)
                                    if nearest is not None and _box_iou(nearest, vehicle) >= .25:
                                        totals['manual_matched_vehicle'] += 1
                                        totals['manual_short'] += int(nearest[3]-nearest[1] < .70*(vehicle[3]-vehicle[1]))
                        actual_moto = [d.box_xyxy for d in answers[floor] if d.cls_id == 1]
                        return answers[floor]
                    finally:
                        cfg['score_floor'] = floor

                def infer(jobs):
                    results = baseline_infer(jobs)
                    moto = [(j,r) for j,r in zip(jobs, results) if j.vehicle_class == 'motorcycle']
                    low_hits = low.detect_batch([j.roi_bgr for j,_ in moto]) if moto else []
                    for (j,r), candidates in zip(moto, low_hits):
                        obs = r.plate
                        aggregate['rois'] += 1
                        aggregate['has_detection'] += int(obs.rejected_reason != 'no_plate')
                        aggregate['aligned_detection'] += int(obs.plate_box_xyxy is not None)
                        aggregate['ocr_inputs'] += int(obs.raw_text is not None)
                        aggregate['low_score_only'] += int(bool(candidates) and candidates[0].score < .40)
                        out['reader_reasons'][obs.rejected_reason or 'valid_format'] += 1
                        for name,(b,_,_) in labels.items():
                            if not contains(j.vehicle_box_xyxy,(b[:2]+b[2:])/2):
                                continue
                            a = out['anchors'][name]
                            a['dispatched'] += 1
                            aligned = obs.plate_box_xyxy is not None and _box_iou(b,obs.plate_box_xyxy)>=.5
                            offset = np.tile(j.roi_origin,2)
                            if any(.20 <= hit.score < .40 and _box_iou(b,hit.box_xyxy+offset)>=.5 for hit in candidates):
                                a['low_conf_match'] += 1
                            if aligned:
                                a['m2'] += 1
                                a['ocr_inputs'] += int(obs.raw_text is not None)
                                a['valid_format'] += int(obs.rejected_reason is None)
                                observed_ids[name].append(j.track_id)
                    return results

                m1.decode, p.worker.infer_jobs = decode, infer
                baseline_select = p.dispatcher.select_jobs

                def select(tracks, **kwargs):
                    jobs = baseline_select(tracks, **kwargs)
                    selected = {j.track_id for j in jobs}
                    for t in tracks:
                        if t['vehicle_class'] != 'motorcycle' or t['is_coasting']:
                            continue
                        tid = t['track_id']
                        if tid in selected: reason = 'sent'
                        elif not t['confirmed']: reason = 'unconfirmed'
                        elif not is_in_capture_zone(t['vehicle_box_xyxy'],kwargs['capture_polygon'],kwargs['frame_hw']): reason = 'outside_zone'
                        elif tid in kwargs['locked_tracks']: reason = 'locked'
                        elif tid in kwargs['in_flight_track_ids']: reason = 'in_flight_or_retry_gap'
                        elif kwargs['now_ts'] < p.dispatcher.plate_cooldown_until.get(tid,0): reason = 'cooldown'
                        else: reason = 'batch_or_ineligible'
                        out['dispatch'][reason] += 1
                    return jobs

                p.dispatcher.select_jobs = select
            for index in range(start, start + length):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'No frame {index} in {source}')
                labels = locate(frame, index, anchors)
                actual_moto = []
                result = p.process_frame(frame, index/fps, sync=mode == 'traffic')
                aggregate['frames'] += 1
                current_tracks = {}
                for t in result.tracks:
                    if mode == 'traffic' and t.vehicle_class != 'motorcycle':
                        continue
                    tid = t.track_id
                    peaks[tid] = max(t.votes, peaks.get(tid,0))
                    if t.is_locked:
                        locks[tid] = t.plate_text
                    if t.vehicle_box_xyxy is not None:
                        current_tracks[tid] = t.vehicle_box_xyxy
                    for name,(b,_,_) in labels.items():
                        observed = t.observed_plate_box_xyxy if mode == 'traffic_fullframe' else t.plate_box_xyxy
                        if observed is not None and _box_iou(b,observed)>=.5:
                            a = out['anchors'][name]
                            a[mode+'_box'] += 1
                            a[mode+'_votes'] = max(a[mode+'_votes'],t.votes)
                            if t.is_locked: a[mode+'_locked'] = 1
                if mode == 'traffic':
                    for name,(b,_,_) in labels.items():
                        a = out['anchors'][name]
                        a['verified_frames'] += 1
                        a['covered'] += int(any(contains(box,(b[:2]+b[2:])/2) for box in actual_moto))
                    old = list(previous_tracks)
                    new = list(current_tracks)
                    for _,i,j in spatial_pairs(list(previous_tracks.values()),list(current_tracks.values()),.65):
                        if old[i] not in current_tracks and new[j] not in previous_tracks:
                            aggregate['id_change_proxy'] += 1
                    previous_tracks = current_tracks
            for name,ids in observed_ids.items():
                out['anchors'][name]['associated_ids'] = len(set(ids))
            aggregate['ids'] += len(peaks)
            aggregate['one_vote_ids'] += sum(v == 1 for v in peaks.values())
            aggregate['locked_ids'] += len(locks)
            out['lock_texts'][mode].update(locks.values())
    finally:
        cap.release()


def centered_control(source, spec, provider):
    """Score M2 on raw M1 ROIs and on crops centered using the human labels."""
    cap = cv2.VideoCapture(str(source))
    rows = []
    try:
        with DemoEngine() as engine:
            engine.load(DemoSelectionConfig(provider=provider, m1_conf=.08))
            p = engine.pipeline
            for start, length in spec["windows"]:
                anchors = anchors_for_window(cap, spec, start, length)
                for frame_index in sorted({a["frame"] for a, *_ in anchors}):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(frame_index)
                    vehicles = [det.box_xyxy for det in p.vehicle_detector.detect(frame) if det.cls_id == 1]
                    predictions = []
                    for vehicle in vehicles:
                        roi, origin = extract_vehicle_roi(frame, vehicle, p.cfg["roi"]["pad_ratio"])
                        hits, = p.plate_detector.detect_batch([roi])
                        predictions.append([hit.box_xyxy + np.tile(origin, 2) for hit in hits])
                    for anchor, plate, _, _ in anchors:
                        if anchor["frame"] != frame_index:
                            continue
                        center = (plate[:2] + plate[2:]) / 2
                        boxes = [v for v in vehicles if contains(v, center)]
                        candidates = [b for v, hits in zip(vehicles, predictions) if contains(v, center)
                                      for b in hits if contains(v, (b[:2] + b[2:]) / 2)]
                        radius = 3 * max(plate[2:] - plate[:2])
                        roi, origin = extract_vehicle_roi(frame, np.r_[center-radius, center+radius], 0)
                        hits, = p.plate_detector.detect_batch([roi])
                        local = [hit.box_xyxy + np.tile(origin, 2) for hit in hits]
                        rows.append({"name": anchor["name"], "covered": bool(boxes),
                                     "vehicle_iou": max((_box_iou(b, plate) for b in candidates), default=0),
                                     "centered_iou": max((_box_iou(b, plate) for b in local), default=0)})
    finally:
        cap.release()
    return {"targets": rows, "iou_threshold": .5, "m1_conf": .08}


def whole_cascade(source, provider):
    """Fast end-to-end counter; counts tracks, not independently verified vehicles."""
    cap = cv2.VideoCapture(str(source))
    peaks = Counter()
    locked = {}
    frames = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0:
            raise ValueError(f'Cannot open {source}')
        with DemoEngine() as engine:
            engine.load(DemoSelectionConfig(provider=provider))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = engine.pipeline.process_frame(frame, frames / fps, sync=True)
                frames += 1
                for track in result.tracks:
                    if track.vehicle_class == 'motorcycle':
                        tid = track.track_id
                        peaks[tid] = max(peaks[tid], track.votes)
                        if track.is_locked and tid not in locked:
                            box = track.plate_box_xyxy
                            locked[tid] = {'frame': frames - 1, 'track_id': tid, 'text': track.plate_text,
                                           'plate_box': box.tolist() if box is not None else None}
        if total > 0 and frames != total:
            raise ValueError(f'Decoded {frames} of {total} frames')
        return {'frames': frames, 'ids': len(peaks), 'locked_ids': len(locked),
                'one_vote_ids': sum(v == 1 for v in peaks.values()),
                'unique_locked_texts': len({r['text'] for r in locked.values()}),
                'first_locks': list(locked.values())}
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, default=Path('samples/1206_2_probe.json'))
    parser.add_argument('--out', type=Path, default=Path('report/diagnostics/probe.json'))
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--centered-control', action='store_true',
                        help='Compare M1 crops against plate-centered crops on manual anchors.')
    checks.add_argument('--whole-cascade', action='store_true',
                        help='Replay every frame through the cascade; count motorcycle IDs and locks.')
    parser.add_argument('--provider', choices=['auto','cuda','cpu'], default='auto')
    args = parser.parse_args()
    spec = json.loads(args.probe.read_text(encoding='utf-8'))
    source = args.probe.parent / spec['video']
    if args.whole_cascade or args.centered_control:
        output = (whole_cascade(source, args.provider) if args.whole_cascade
                  else centered_control(source, spec, args.provider))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2), encoding='utf-8')
        print(json.dumps(output))
        return
    out = {'video':str(source),'windows':spec['windows'],'models':{},'traffic':Counter(),
           'traffic_fullframe':Counter(),'m1':defaultdict(Counter),'ious':defaultdict(list),
           'anchors':defaultdict(Counter),'reader_reasons':Counter(),'dispatch':Counter(),
           'lock_texts':defaultdict(set)}
    for start,length in spec['windows']:
        for mode in ('traffic','traffic_fullframe'):
            run_window(source,spec,start,length,mode,out,args.provider)
    for key,values in out.pop('ious').items():
        if values:
            out['m1'][key]['adjacent_iou_p10_p50'] = np.quantile(values,[.1,.5]).round(3).tolist()
    out['lock_texts'] = {k:sorted(v) for k,v in out['lock_texts'].items()}
    for a in out['anchors'].values():
        if a['traffic_locked']:
            stage = 'spatially_associated_lock'
        elif not a['covered']:
            stage = 'M1'
        elif not a['dispatched']:
            stage = 'handoff'
        elif not a['m2']:
            stage = 'M2'
        else:
            stage = 'after_M2'
        a['first_unmet_stage'] = stage
    out['first_unmet_stage'] = Counter(a['first_unmet_stage'] for a in out['anchors'].values())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:out[k] for k in ('traffic','traffic_fullframe','m1','dispatch','reader_reasons')}))


if __name__ == '__main__':
    main()

