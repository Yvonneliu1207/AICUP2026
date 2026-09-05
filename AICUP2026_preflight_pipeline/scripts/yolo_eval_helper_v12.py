from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import cv2
import joblib
import numpy as np

from yolo_v12_common import CLASSES, HARD_CLASSES, FINE_LINE_CLASSES, iou, read_jsonl


def condition_labels(row: dict[str, Any]) -> list[str]:
    out: list[str] = []
    profile = str(row.get('robustness_profile') or 'nominal')
    out.append(profile)
    out.extend(str(x) for x in (row.get('robustness_degradations', []) or []))
    secondary = row.get('secondary_type')
    if secondary:
        out.extend(['mixed_defect', 'mixed:' + str(secondary)])
    scale = row.get('robustness_scale')
    if scale is not None:
        s = float(scale); out.append('scale:small' if s < .8 else 'scale:large' if s > 1.15 else 'scale:nominal')
    if profile == 'weak_defect':
        keep = row.get('weak_keep')
        if keep is not None:
            k=float(keep); out.append('weak:very' if k <= .45 else 'weak:medium' if k < .60 else 'weak:mild')
    return sorted(set(out))


def load_eval_rows(run: Path) -> list[dict[str, Any]]:
    path = run / 'yolo_v12_dataset' / 'evaluation_metadata.jsonl'
    if not path.exists():
        raise SystemExit(f'Missing {path}. Run export_yolo_v12_dataset.py first.')
    return read_jsonl(path)


def predict_raw(
    rows: list[dict[str, Any]],
    weights: Path,
    min_conf: float,
    nms_iou: float,
    *,
    imgsz: int,
    device: str | None = None,
) -> list[list[dict[str, Any]]]:
    """Run detector inference with an explicit resolution contract.

    v1.2 never relies on Ultralytics' implicit prediction default. The caller must
    state imgsz so training/selection/calibration/evaluation/deployment can be
    audited and reproduced.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run: pip install -r requirements-yolo.txt')
    model = YOLO(str(weights)); cache=[]
    for row in rows:
        kwargs: dict[str, Any] = {
            'source': row['image_path'], 'conf': min_conf, 'iou': nms_iou,
            'imgsz': int(imgsz), 'verbose': False,
        }
        if device is not None:
            kwargs['device'] = device
        result = model.predict(**kwargs)[0]
        preds=[]
        if result.boxes is not None:
            for xy,cf,cl in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
                cid=int(cl)
                if 0 <= cid < len(CLASSES):
                    preds.append({'bbox':[float(x) for x in xy], 'confidence':float(cf), 'class_id':cid, 'type':CLASSES[cid]})
        cache.append(preds)
    return cache


def _crop_from_prediction(image_path: str, bbox: list[float], cfg: dict[str, Any]) -> np.ndarray | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx, cy = (x1+x2)/2.0, (y1+y2)/2.0
    bw, bh = max(2.0, x2-x1), max(2.0, y2-y1)
    context = float(cfg.get('crop_context_scale', 1.8))
    side = max(float(cfg.get('min_crop_px', 48)), max(bw, bh) * context)
    xa=max(0,int(round(cx-side/2))); ya=max(0,int(round(cy-side/2)))
    xb=min(w,int(round(cx+side/2))); yb=min(h,int(round(cy+side/2)))
    if xb <= xa or yb <= ya:
        return None
    crop=image[ya:yb, xa:xb]
    size=int(cfg.get('crop_size',96))
    return cv2.resize(crop,(size,size),interpolation=cv2.INTER_AREA if crop.shape[0]>size else cv2.INTER_CUBIC)


def _numpy_hog_descriptor(
    g: np.ndarray,
    *,
    cell_px: int = 8,
    block_cells: int = 2,
    bins: int = 9,
) -> np.ndarray:
    """Portable HOG fallback when cv2.HOGDescriptor is unavailable.

    Some OpenCV builds expose image-processing primitives but omit the objdetect
    HOGDescriptor binding.  v1.2.1 keeps the pairwise feature contract usable in
    those environments by computing an unsigned-gradient HOG in NumPy.

    For the default 96x96 crop this returns 4356 values, the same dimensionality
    as OpenCV HOGDescriptor with 16x16 blocks, 8x8 stride/cells and 9 bins.
    """
    if g.ndim != 2:
        raise ValueError('HOG fallback expects a single-channel image.')
    h_px, w_px = g.shape[:2]
    if h_px < cell_px * block_cells or w_px < cell_px * block_cells:
        raise ValueError(f'Crop too small for HOG: {w_px}x{h_px}')

    # Use the same Sobel primitives already required elsewhere in this module.
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)

    ncy, ncx = h_px // cell_px, w_px // cell_px
    hh, ww = ncy * cell_px, ncx * cell_px
    mag = mag[:hh, :ww]
    angle = angle[:hh, :ww]

    bin_pos = angle * (float(bins) / 180.0)
    b0 = np.floor(bin_pos).astype(np.int32) % bins
    frac = bin_pos - np.floor(bin_pos)
    b1 = (b0 + 1) % bins

    yy = np.repeat(np.arange(ncy, dtype=np.int32), cell_px)[:, None]
    xx = np.repeat(np.arange(ncx, dtype=np.int32), cell_px)[None, :]
    cy = np.broadcast_to(yy, (hh, ww)).reshape(-1)
    cx = np.broadcast_to(xx, (hh, ww)).reshape(-1)

    hist = np.zeros((ncy, ncx, bins), dtype=np.float32)
    m = mag.reshape(-1).astype(np.float32)
    f = frac.reshape(-1).astype(np.float32)
    np.add.at(hist, (cy, cx, b0.reshape(-1)), m * (1.0 - f))
    np.add.at(hist, (cy, cx, b1.reshape(-1)), m * f)

    # L2-Hys block normalization.  With a 2x2-cell block and one-cell stride,
    # default 96x96 produces 11x11x36 = 4356 features.
    eps = np.float32(1e-6)
    blocks: list[np.ndarray] = []
    for by in range(ncy - block_cells + 1):
        for bx in range(ncx - block_cells + 1):
            v = hist[by:by+block_cells, bx:bx+block_cells, :].reshape(-1).copy()
            v /= np.sqrt(np.dot(v, v) + eps * eps)
            np.minimum(v, np.float32(0.2), out=v)
            v /= np.sqrt(np.dot(v, v) + eps * eps)
            blocks.append(v.astype(np.float32, copy=False))
    if not blocks:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(blocks).astype(np.float32, copy=False)


def _hog_features(g: np.ndarray, size: int) -> np.ndarray:
    ctor = getattr(cv2, 'HOGDescriptor', None)
    if callable(ctor):
        try:
            hog = ctor((size, size), (16, 16), (8, 8), (8, 8), 9)
            return hog.compute(g).reshape(-1).astype(np.float32)
        except (AttributeError, cv2.error, TypeError):
            # Fall through to the portable implementation.  This also covers
            # partially built OpenCV packages where the symbol exists but fails.
            pass
    return _numpy_hog_descriptor(g)


def extract_pairwise_features(crop: np.ndarray, cfg: dict[str, Any] | None = None) -> np.ndarray:
    cfg = cfg or {}
    size=int(cfg.get('crop_size',96))
    if crop.ndim == 3:
        crop=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    if crop.shape[:2] != (size,size):
        crop=cv2.resize(crop,(size,size),interpolation=cv2.INTER_AREA)
    clahe=cv2.createCLAHE(clipLimit=float(cfg.get('clahe_clip',2.0)),tileGridSize=(8,8))
    g=clahe.apply(crop.astype(np.uint8))
    h=_hog_features(g,size)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    mag=cv2.magnitude(gx,gy)
    stats=np.array([
        float(g.mean())/255.0,float(g.std())/255.0,
        float(np.mean(np.abs(gx)))/255.0,float(np.mean(np.abs(gy)))/255.0,
        float(mag.mean())/255.0,float(mag.std())/255.0,
    ],dtype=np.float32)
    # Low-dimensional morphology profiles retain elongated-line orientation cues.
    rp=cv2.resize(g,(24,24),interpolation=cv2.INTER_AREA).mean(axis=1).astype(np.float32)/255.0
    cp=cv2.resize(g,(24,24),interpolation=cv2.INTER_AREA).mean(axis=0).astype(np.float32)/255.0
    return np.concatenate([h,stats,rp,cp]).astype(np.float32)


def load_pairwise_bundle(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    obj=joblib.load(path)
    if not isinstance(obj,dict) or 'model' not in obj:
        raise ValueError(f'Invalid pairwise model bundle: {path}')
    return obj


def apply_pairwise_reclassifier(
    rows: list[dict[str, Any]],
    cache: list[list[dict[str, Any]]],
    bundle: dict[str, Any] | None,
    cfg: dict[str, Any],
) -> list[list[dict[str, Any]]]:
    if bundle is None:
        return cache
    model=bundle['model']
    classes=[str(x) for x in bundle.get('classes', ['finger_failure','micro_crack','snail_trail'])]
    allowed=set(classes)
    min_prob=float(cfg.get('min_reclass_probability',0.55))
    only_when_fine=bool(cfg.get('only_reclassify_fine_line_predictions',True))
    out: list[list[dict[str, Any]]] = []
    for row,preds in zip(rows,cache):
        updated=[]
        for pred in preds:
            q=dict(pred)
            if only_when_fine and str(q.get('type')) not in allowed:
                updated.append(q); continue
            crop=_crop_from_prediction(str(row['image_path']),[float(x) for x in q['bbox']],cfg)
            if crop is None:
                updated.append(q); continue
            feat=extract_pairwise_features(crop,cfg).reshape(1,-1)
            try:
                prob=np.asarray(model.predict_proba(feat))[0]
                idx=int(np.argmax(prob)); p=float(prob[idx]); label=str(model.classes_[idx])
            except Exception:
                label=str(model.predict(feat)[0]); p=1.0
            if label in allowed and p >= min_prob:
                q['detector_type']=q.get('type')
                q['type']=label
                q['class_id']=CLASSES.index(label)
                q['pairwise_probability']=p
                q['pairwise_reclassified']=label != q.get('detector_type')
            updated.append(q)
        out.append(updated)
    return out


def detail_from_predictions(row: dict[str, Any], predictions: list[dict[str, Any]], threshold: float, match_iou: float=.3) -> dict[str, Any]:
    preds=[p for p in predictions if float(p['confidence']) >= threshold]
    if row['kind'] == 'normal':
        return {**row,'predictions':preds,'false_positive':bool(preds),'localization_recall_iou_0_3':False,'end2end_recall_iou_0_3':False,'class_correct_any':not preds,'class_correct_given_localized':None,'best_iou_any_class':None,'best_iou_correct_class':None,'localized_predicted_type':None}
    gt=[float(x) for x in row['bbox_xyxy']]
    scored=[(iou(p['bbox'],gt),p) for p in preds]
    best_any_iou,best_any_pred=max(scored,default=(0.0,None),key=lambda x:x[0])
    correct=[(s,p) for s,p in scored if p['type']==row['defect_type']]
    best_correct_iou,_=max(correct,default=(0.0,None),key=lambda x:x[0])
    localized=best_any_iou>=match_iou; end2end=best_correct_iou>=match_iou
    localized_type=best_any_pred['type'] if localized and best_any_pred else None
    return {**row,'predictions':preds,'false_positive':False,'localization_recall_iou_0_3':localized,'end2end_recall_iou_0_3':end2end,'class_correct_any':any(p['type']==row['defect_type'] for p in preds),'class_correct_given_localized':(localized_type==row['defect_type']) if localized else None,'best_iou_any_class':float(best_any_iou),'best_iou_correct_class':float(best_correct_iou),'localized_predicted_type':localized_type}


def summarize_details(details: list[dict[str, Any]]) -> dict[str, Any]:
    defect=[d for d in details if d['kind']=='defect']; normal=[d for d in details if d['kind']=='normal']; localized=[d for d in defect if d['localization_recall_iou_0_3']]
    return {
        'defect_n':len(defect),'normal_n':len(normal),
        'localization_recall_iou_0_3':sum(bool(d['localization_recall_iou_0_3']) for d in defect)/max(1,len(defect)),
        'end2end_recall_iou_0_3':sum(bool(d['end2end_recall_iou_0_3']) for d in defect)/max(1,len(defect)),
        'class_accuracy_any':sum(bool(d['class_correct_any']) for d in defect)/max(1,len(defect)),
        'class_accuracy_given_localized':sum(bool(d['class_correct_given_localized']) for d in localized)/max(1,len(localized)),
        'mean_best_iou_any_class':sum(float(d['best_iou_any_class'] or 0) for d in defect)/max(1,len(defect)),
        'mean_best_iou_correct_class':sum(float(d['best_iou_correct_class'] or 0) for d in defect)/max(1,len(defect)),
        'normal_fpr':sum(bool(d['false_positive']) for d in normal)/max(1,len(normal)),
    }


def split_summaries(details: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets=defaultdict(list)
    for d in details: buckets[str(d.get('evaluation_split','unknown'))].append(d)
    return {k:summarize_details(v) for k,v in sorted(buckets.items())}


def breakdown(details: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    defect=[d for d in details if d['kind']=='defect']; buckets=defaultdict(list)
    for d in defect:
        split_name=str(d.get('evaluation_split','unknown'))
        buckets['overall'].append(d); buckets['class:'+str(d['defect_type'])].append(d)
        buckets['split:'+split_name].append(d)
        buckets[split_name+':class:'+str(d['defect_type'])].append(d)
        if str(d['defect_type']) in HARD_CLASSES: buckets['hard_classes'].append(d)
        if str(d['defect_type']) in FINE_LINE_CLASSES: buckets['fine_line_classes'].append(d)
        for label in condition_labels(d): buckets[label].append(d)
        for label in condition_labels(d): buckets[f"{d.get('evaluation_split','unknown')}:{label}"].append(d)
    out={}
    for key,rows in sorted(buckets.items()):
        loc=[r for r in rows if r['localization_recall_iou_0_3']]
        out[key]={'n':len(rows),'localization_recall_iou_0_3':sum(bool(r['localization_recall_iou_0_3']) for r in rows)/len(rows),'end2end_recall_iou_0_3':sum(bool(r['end2end_recall_iou_0_3']) for r in rows)/len(rows),'class_accuracy_any':sum(bool(r['class_correct_any']) for r in rows)/len(rows),'class_accuracy_given_localized':sum(bool(r['class_correct_given_localized']) for r in loc)/max(1,len(loc)),'mean_best_iou_any_class':sum(float(r['best_iou_any_class'] or 0) for r in rows)/len(rows),'mean_best_iou_correct_class':sum(float(r['best_iou_correct_class'] or 0) for r in rows)/len(rows)}
    return out


def localized_confusion(details: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    columns=CLASSES+['miss']; matrix={e:{p:0 for p in columns} for e in CLASSES}
    for d in details:
        if d['kind']!='defect': continue
        matrix[str(d['defect_type'])][d.get('localized_predicted_type') or 'miss'] += 1
    return matrix


def evaluate_cached(rows: list[dict[str, Any]], cache: list[list[dict[str, Any]]], threshold: float, match_iou: float=.3) -> list[dict[str, Any]]:
    return [detail_from_predictions(r,p,threshold,match_iou) for r,p in zip(rows,cache)]


def select_threshold(rows: list[dict[str, Any]], target_fpr: float) -> dict[str, Any] | None:
    candidates=[r for r in rows if float(r['normal_fpr']) <= target_fpr]
    if not candidates: return None
    return max(candidates,key=lambda r:(float(r['end2end_recall_iou_0_3']),float(r['localization_recall_iou_0_3']),-float(r['normal_fpr']),float(r['threshold'])))
