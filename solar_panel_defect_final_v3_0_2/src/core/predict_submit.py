#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_submit.py (v0.3) — YOLO11-OBB 偵測 + timm 分類器 + 檢索式根因，
產生官方格式單一提交 JSON(EO + IR 合併)。

流程：
  1. YOLO11-OBB 偵測每片模組(旋轉框)。
  2. 對每個框做透視校正裁切(crop_utils.warp_crop)。
  3. timm 分類器判類別(EO: solar_panel/crack；IR: solar_panel/hotspot)。
  4. 異常(crack/hotspot)回填 reason bank 的語意代表句。
  5. 組成官方格式：key=影像路徑、物件含 label/points(異常加 reason)、無 confidence。

向下相容：不給 --eo-classifier/--ir-classifier 時，一律當 solar_panel(等同 v0.2)。

官方格式重點：label ∈ {solar_panel, hotspot, crack}(無 string_offline)；
points 2~100 個 [x,y]；reason 只有異常要填；無 confidence 欄位(濫送框扣 Precision)。

範例(正式提交)：
    python predict_submit.py \
      --eo-weights EO_best.pt --eo-images /path/test/EO/image --eo-classifier clf_EO.pt \
      --ir-weights IR_best.pt --ir-images /path/test/IR/image --ir-classifier clf_IR.pt \
      --reason-bank reason_bank.json --test-csv /path/test_images.csv \
      --out submission.json --conf 0.4
"""
import argparse, glob, json, os
import numpy as np
import cv2
from crop_utils import warp_crop

ANOMALY_LABELS = ("crack", "hotspot")


def thermal_features(polygons, gray):
    """對每片 panel 計算相對熱度特徵(reviewer 建議，對色盤/亮度漂移免疫)。
    gray: 整張影像的灰階(0~255)。回傳 list(與 polygons 對齊)，每個是 dict：
      local_contrast = panel P99 - panel median(局部比自己亮多少)
      panel_p95      = panel 的 P95 強度
      thermal_z      = (panel_p95 - 全場 panel_p95 中位數)/(MAD+eps)  同場相對熱度
    真 hotspot 應「局部比自己亮」且「比同場其他板亮」→ local_contrast 大且 thermal_z 高。
    「整片偏暖的正常板」local_contrast 小、thermal_z 不突出 → 可被壓低。"""
    H, W = gray.shape[:2]
    feats = []
    p99s = []
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.int32)
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        vals = gray[mask == 1].astype(np.float32)
        if vals.size < 5:
            feats.append({"local_contrast": 0.0, "panel_p95": 0.0, "panel_p99": 0.0,
                          "top1pct_mean": 0.0, "hot_pixel_frac": 0.0,
                          "local_contrast_norm": 0.0})
            p99s.append(0.0); continue
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95)); p99 = float(np.percentile(vals, 99))
        p1 = float(np.percentile(vals, 1))
        top = vals[vals >= p99]
        top1 = float(top.mean()) if top.size else p99
        # hot pixel fraction：比 median 高出 50(灰階)以上的像素比例(小 hotspot 也抓得到)
        hot_frac = float(np.mean(vals >= med + 50))
        lc = p99 - med
        # 正規化尺度：用 MAD(對均勻 panel 的 IQR=0 更穩)，下限夾 5.0、結果 clamp，避免爆值
        mad_pix = float(np.median(np.abs(vals - med)))
        scale = max(1.4826 * mad_pix, 5.0)
        lc_norm = round(float(np.clip(lc / scale, 0.0, 20.0)), 3)
        feats.append({"local_contrast": round(lc, 2), "panel_p95": round(p95, 2),
                      "panel_p99": round(p99, 2), "top1pct_mean": round(top1, 2),
                      "hot_pixel_frac": round(hot_frac, 4),
                      "local_contrast_norm": lc_norm})
        p99s.append(p99)
    # 同場 z-score：改用 P99(對小 hotspot 較敏感)，MAD 下限夾 1.0、結果 clamp(避免爆值)
    if p99s:
        arr = np.asarray(p99s, dtype=np.float32)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        scale = max(1.4826 * mad, 1.0)          # 1.4826*MAD≈std;下限 1.0 防除0爆值
        for f, v in zip(feats, p99s):
            z = (v - med) / scale
            f["thermal_z"] = round(float(np.clip(z, -10.0, 10.0)), 3)
    return feats


def load_image_bgr(path, grayscale=False):
    """讀圖(BGR)。grayscale=True 時轉成灰階再複製回 3 通道，
    用於把彩色 colormap 的 test IR 拉回「灰階訓練域」(訓練 IR 為灰階)。"""
    bgr = cv2.imread(path)
    if grayscale:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return bgr


# ---------------- 分類器 ----------------
class Classifier:
    def __init__(self, ckpt_path, device=None, tta=False, anomaly_threshold=0.5):
        import torch, timm
        from torchvision import transforms
        self.torch = torch
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.classes = ck["classes"]
        self.imgsz = ck.get("imgsz", 224)
        self.pad = float(ck.get("pad", 0.0))   # 與訓練裁切一致的外擴比例
        self.tta = tta
        # 異常判定門檻：異常類機率 >= 此值才判異常，否則當 solar_panel。
        # 用來壓低 domain shift 造成的誤報(尤其 IR hotspot)。0.5 = 原本 argmax 行為。
        self.anomaly_threshold = anomaly_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(ck["model_name"], pretrained=False,
                                       num_classes=len(self.classes))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        # 找出「正常」類別索引(其餘視為異常)
        self.normal_idx = self.classes.index("solar_panel") if "solar_panel" in self.classes else 0

    def predict_batch(self, crops_rgb):
        """一次分類一張影像的所有裁切；回傳 label 字串 list。
        tta=True 時對每張裁切平均 [原圖, 水平翻轉, 垂直翻轉] 的機率。
        僅當「異常類機率 >= anomaly_threshold」才判該異常，否則回傳 solar_panel。"""
        if not crops_rgb:
            return []
        import torch
        ims = []
        for c in crops_rgb:
            c = cv2.resize(c, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            ims.append(self.tf(c))
        x = torch.stack(ims).to(self.device)
        with torch.no_grad():
            if self.tta:
                prob = (self.model(x).softmax(1)
                        + self.model(torch.flip(x, [3])).softmax(1)
                        + self.model(torch.flip(x, [2])).softmax(1)) / 3.0
            else:
                prob = self.model(x).softmax(1)
            prob = prob.cpu()
        labels = []
        for row in prob:
            top = int(row.argmax())
            if top == self.normal_idx:
                labels.append("solar_panel")
            else:
                # 異常類：要夠有把握才採信，否則退回 solar_panel
                if float(row[top]) >= self.anomaly_threshold:
                    labels.append(self.classes[top])
                else:
                    labels.append("solar_panel")
        return labels

    def predict_batch_audit(self, crops_rgb):
        """audit 用：回傳每個裁切的 (異常類別名, 異常機率)。
        二元分類器只有一個異常類(EO=crack、IR=hotspot)，回傳該類機率供離線調門檻。"""
        if not crops_rgb:
            return []
        import torch
        anomaly_idx = [i for i in range(len(self.classes)) if i != self.normal_idx]
        ai = anomaly_idx[0] if anomaly_idx else self.normal_idx
        aname = self.classes[ai]
        ims = []
        for c in crops_rgb:
            c = cv2.resize(c, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            ims.append(self.tf(c))
        x = torch.stack(ims).to(self.device)
        with torch.no_grad():
            if self.tta:
                prob = (self.model(x).softmax(1)
                        + self.model(torch.flip(x, [3])).softmax(1)
                        + self.model(torch.flip(x, [2])).softmax(1)) / 3.0
            else:
                prob = self.model(x).softmax(1)
            prob = prob.cpu()
        return [(aname, float(row[ai])) for row in prob]

class ReasonBank:
    def __init__(self, path=None):
        self.bank = {}
        if path and os.path.exists(path):
            self.bank = json.load(open(path, encoding="utf-8"))

    def get(self, label):
        entry = self.bank.get(label)
        if isinstance(entry, dict):
            return entry.get("representative", "") or ""
        return ""

    def reason(self, label, crop=None):
        """統一介面(與 ReasonEngine 一致)：retrieval 模式忽略影像。"""
        return self.get(label)


# ---------------- OBB 取框 ----------------
def obb_result_to_polygons(result):
    """自動辨識 OBB 或 seg result，回傳 [(polygon(Nx2 np), conf), ...]。
    OBB → 4 角點；seg → mask 輪廓多邊形(簡化至 <=80 點以符合官方 2~100 限制)。"""
    import cv2 as _cv2
    out = []
    # 1) OBB
    obb = getattr(result, "obb", None)
    if obb is not None and getattr(obb, "xyxyxyxy", None) is not None and len(obb.xyxyxyxy) > 0:
        corners = obb.xyxyxyxy.cpu().numpy()
        confs = obb.conf.cpu().numpy() if obb.conf is not None else np.ones(len(corners))
        for c, cf in zip(corners, confs):
            out.append((c.reshape(4, 2), float(cf)))
        return out
    # 2) seg(實例分割)：用 mask 輪廓多邊形
    masks = getattr(result, "masks", None)
    if masks is not None and getattr(masks, "xy", None) is not None and len(masks.xy) > 0:
        boxes = getattr(result, "boxes", None)
        confs = (boxes.conf.cpu().numpy() if (boxes is not None and boxes.conf is not None)
                 else np.ones(len(masks.xy)))
        for poly, cf in zip(masks.xy, confs):
            poly = np.asarray(poly, dtype=np.float32)
            if len(poly) < 3:
                continue
            # 簡化多邊形至 <=80 點(官方上限 100)，兼顧貼合與檔案大小
            peri = _cv2.arcLength(poly.reshape(-1, 1, 2), True)
            eps = 0.01 * peri
            approx = _cv2.approxPolyDP(poly.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
            if len(approx) > 80:
                approx = approx[:: max(1, len(approx) // 80)][:80]
            if len(approx) < 3:
                approx = poly[:: max(1, len(poly) // 80)][:80]
            out.append((approx.astype(np.float32), float(cf)))
        return out
    return out


# ---------------- 核心：一張影像 → 官方物件陣列 ----------------
# ---------------- polygon clip / 過濾 ----------------
def _poly_area(pts):
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]; x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def clip_filter_polygon(corners, W, H, min_area=4.0):
    """把座標夾在 [0,W]×[0,H](消除負值/超界)，退化(面積<min_area)回傳 None。
    回傳 (clipped_points 或 None, 本框是否有超界座標)。"""
    oob = False
    pts = []
    for x, y in corners:
        x = float(x); y = float(y)
        if x < 0 or y < 0 or x > W or y > H:
            oob = True
        pts.append([min(max(x, 0.0), float(W)), min(max(y, 0.0), float(H))])
    if _poly_area(pts) < min_area:
        return None, oob
    return [[round(x, 2), round(y, 2)] for x, y in pts], oob


# ---------------- 核心：一張影像 → 中立物件 ----------------
def image_predictions(rgb, polygons, classifier, reason_engine,
                      clip=True, min_area=4.0, stats=None):
    """rgb: HxWx3 numpy。polygons: [(corners(4x2), conf), ...]。
    回傳「中立內部物件」list：{"label", "points", "reason"}。
    clip=True 時把座標夾進影像範圍、丟棄退化框(官方要求座標不得越界)。"""
    H, W = rgb.shape[:2]
    if classifier is not None and polygons:
        pad = getattr(classifier, "pad", 0.0)
        crops = [warp_crop(rgb, corners, pad_ratio=pad) for corners, _ in polygons]
        labels = classifier.predict_batch(crops)
    else:
        labels = ["solar_panel"] * len(polygons)
        crops = [None] * len(polygons)

    objs = []
    img_had_oob = False
    for (corners, conf), label, crop in zip(polygons, labels, crops):
        if clip:
            pts, oob = clip_filter_polygon(corners, W, H, min_area)
            if oob:
                img_had_oob = True
                if stats is not None:
                    stats["oob_boxes"] = stats.get("oob_boxes", 0) + 1
            if pts is None:          # 退化框，丟棄
                if stats is not None:
                    stats["dropped"] = stats.get("dropped", 0) + 1
                continue
        else:
            pts = [[round(float(x), 2), round(float(y), 2)] for x, y in corners]
        reason = ""
        if label in ANOMALY_LABELS and reason_engine is not None:
            reason = reason_engine.reason(label, crop) or ""
        objs.append({"label": label, "points": pts, "reason": reason})
    if stats is not None and img_had_oob:
        stats["imgs_with_oob"] = stats.get("imgs_with_oob", 0) + 1
    return objs


COLORMAPS = {"INFERNO": cv2.COLORMAP_INFERNO, "MAGMA": cv2.COLORMAP_MAGMA,
             "HOT": cv2.COLORMAP_HOT, "JET": cv2.COLORMAP_JET, "TURBO": cv2.COLORMAP_TURBO}


def _base_image(path, sim_colormap=None):
    """讀圖(BGR)。sim_colormap 設定時(通常用於 val 校準)，把灰階影像套 colormap，
    模擬 test 的彩色域，之後再依 det/clf grayscale 分別處理，達成 deployment-matched 校準。"""
    bgr = cv2.imread(path)
    if sim_colormap:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bgr = cv2.applyColorMap(g, COLORMAPS[sim_colormap])
    return bgr


def _apply_gray(bgr, grayscale):
    if not grayscale:
        return bgr
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def infer_audit(weights, images, imgsz, conf, iou, max_det, modality, classifier,
                clip=True, min_area=4.0, det_grayscale=False, clf_grayscale=False,
                sim_colormap=None):
    """audit 推論：回傳 (image_stems, box_records)。
    det_grayscale / clf_grayscale：分別控制「偵測器輸入」與「分類器裁切」是否灰階化。
    每筆 box 另附相對熱度特徵(thermal_z/local_contrast)供離線重排序或建融合模型。"""
    from ultralytics import YOLO
    import torch
    model = YOLO(weights)
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        paths += glob.glob(os.path.join(images, ext))
    paths = sorted(set(paths))
    assert paths, f"{images} 沒有影像"

    stems = []
    boxes = []
    n = len(paths)
    for i, p in enumerate(paths, 1):
        stem = os.path.splitext(os.path.basename(p))[0]
        stems.append(stem)
        base = _base_image(p, sim_colormap=sim_colormap)   # 可模擬 test 色彩域
        bgr_det = _apply_gray(base, det_grayscale)
        with torch.no_grad():
            r = model.predict(source=bgr_det, imgsz=imgsz, conf=conf, iou=iou,
                              max_det=max_det, verbose=False)[0]
        polys = obb_result_to_polygons(r)
        bgr_clf = _apply_gray(base, clf_grayscale)
        rgb = cv2.cvtColor(bgr_clf, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        # 相對熱度特徵：用 base 的灰階(與 test 同域)算每片 panel 的熱度統計 + 同場 z-score
        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        tfeat = thermal_features([c for c, _ in polys], gray)
        # 裁切 + 分類機率
        crops = [warp_crop(rgb, corners, pad_ratio=getattr(classifier, "pad", 0.0))
                 for corners, _ in polys] if (classifier and polys) else []
        audit = classifier.predict_batch_audit(crops) if (classifier and crops) else []
        for (corners, det_conf), (aname, aprob), tf in zip(polys, audit, tfeat):
            if clip:
                pts, _ = clip_filter_polygon(corners, W, H, min_area)
                if pts is None:
                    continue
            else:
                pts = [[round(float(x), 2), round(float(y), 2)] for x, y in corners]
            rec = {"image_id": stem, "modality": modality,
                   "detector_conf": round(float(det_conf), 4),
                   "anomaly_label": aname,
                   "anomaly_prob": round(aprob, 4),
                   "p_normal": round(1.0 - aprob, 4),
                   "polygon": pts}
            rec.update(tf)   # local_contrast / panel_p95 / thermal_z 等
            boxes.append(rec)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if i % 20 == 0 or i == n:
            print(f"  [{modality}] audit 推論 {i}/{n}")
    return stems, boxes


def infer_dir(weights, images, imgsz, conf, iou, max_det, tag,
              classifier=None, reason_engine=None, clip=True, min_area=4.0,
              det_grayscale=False, clf_grayscale=False):
    from ultralytics import YOLO
    import torch
    model = YOLO(weights)
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        paths += glob.glob(os.path.join(images, ext))
    paths = sorted(set(paths))
    assert paths, f"{images} 沒有影像"

    by_base = {}
    stats = {}
    n = len(paths)
    for i, p in enumerate(paths, 1):
        base = os.path.basename(p)
        bgr_det = load_image_bgr(p, grayscale=det_grayscale)
        with torch.no_grad():
            r = model.predict(source=bgr_det, imgsz=imgsz, conf=conf, iou=iou,
                              max_det=max_det, verbose=False)[0]
        polys = obb_result_to_polygons(r)
        bgr_clf = bgr_det if (det_grayscale == clf_grayscale) \
            else load_image_bgr(p, grayscale=clf_grayscale)
        rgb = cv2.cvtColor(bgr_clf, cv2.COLOR_BGR2RGB)
        by_base[base] = image_predictions(rgb, polys, classifier, reason_engine,
                                          clip=clip, min_area=min_area, stats=stats)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if i % 20 == 0 or i == n:
            print(f"  [{tag}] 推論 {i}/{n}")
    if clip and stats:
        print(f"  [{tag}] clip 統計：超界框 {stats.get('oob_boxes',0)}、"
              f"退化丟棄 {stats.get('dropped',0)}、含超界影像 {stats.get('imgs_with_oob',0)}")
    return by_base


def load_test_keys(csv_path):
    import csv
    with open(csv_path, encoding="utf-8") as f:
        return [row["filename"] for row in csv.DictReader(f)]


# 內部類別 → 新格式類別名(可用 --hotspot-nospace 把 "Hot Spot" 改成 "Hotspot")
def class_map_new(hotspot_nospace=False):
    return {"solar_panel": "Normal", "crack": "Crack",
            "hotspot": "Hotspot" if hotspot_nospace else "Hot Spot"}


def build_old(eo_by_base, ir_by_base, eo_prefix, ir_prefix, test_keys=None,
              reason_field="reason"):
    """舊格式/leaderboard 格式(T1/T2 驗證可過 parser)：
    {影像路徑: [{label, points, (reason_field if 異常)}]}。
    reason_field: 'reason'(舊 sample) 或 'root_cause'(T1 驗證亦可過)。"""
    def to_objs(internal):
        out = []
        for o in internal:
            obj = {"label": o["label"], "points": o["points"]}
            if o["label"] in ANOMALY_LABELS and o["reason"]:
                obj[reason_field] = o["reason"]
            out.append(obj)
        return out

    sub = {}
    if test_keys:
        for key in test_keys:
            base = os.path.basename(key)
            src = eo_by_base if "/EO/" in key else (ir_by_base if "/IR/" in key
                  else {**ir_by_base, **eo_by_base})
            sub[key] = to_objs(src.get(base, []))
    else:
        for base, objs in eo_by_base.items():
            sub[eo_prefix + base] = to_objs(objs)
        for base, objs in ir_by_base.items():
            sub[ir_prefix + base] = to_objs(objs)
    return sub


def build_new(eo_by_base, ir_by_base, *, id_with_ext=False, modality_style="rgb",
              hotspot_nospace=False, outer="list"):
    """新格式(上傳格式說明)：每筆 {image_id, modality, predictions:[{label, polygon, root_cause}]}。
    outer=list → 回傳 list；outer=dict → 回傳 {image_id__modality: record}。"""
    cmap = class_map_new(hotspot_nospace)
    eo_mod = "RGB" if modality_style == "rgb" else "EO"
    ir_mod = "IR"

    def img_id(base):
        return base if id_with_ext else os.path.splitext(base)[0]

    def preds(internal):
        out = []
        for o in internal:
            lab = cmap.get(o["label"], o["label"])
            rc = o["reason"] if (o["label"] in ANOMALY_LABELS and o["reason"]) else None
            out.append({"label": lab, "polygon": o["points"], "root_cause": rc})
        return out

    records = []
    for base, objs in sorted(eo_by_base.items()):
        records.append({"image_id": img_id(base), "modality": eo_mod,
                        "predictions": preds(objs)})
    for base, objs in sorted(ir_by_base.items()):
        records.append({"image_id": img_id(base), "modality": ir_mod,
                        "predictions": preds(objs)})
    if outer == "dict":
        return {f"{r['image_id']}__{r['modality']}": r for r in records}
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo-weights"); ap.add_argument("--eo-images"); ap.add_argument("--eo-classifier")
    ap.add_argument("--ir-weights"); ap.add_argument("--ir-images"); ap.add_argument("--ir-classifier")
    ap.add_argument("--eo-imgsz", type=int, default=1536,
                    help="EO 推論 imgsz，須與訓練一致(本專案 EO 用 1536)")
    ap.add_argument("--ir-imgsz", type=int, default=640)
    ap.add_argument("--eo-prefix", default="test/EO/image/")
    ap.add_argument("--ir-prefix", default="test/IR/image/")
    ap.add_argument("--reason-bank", default=None, help="reason_bank.json(異常回填根因用)")
    ap.add_argument("--reason-mode", default="retrieval",
                    choices=["retrieval", "vlm", "hybrid"],
                    help="根因文字來源：retrieval(代表句) / vlm(看圖生成) / hybrid(VLM+few-shot)")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080",
                    help="llama-server 端點(OpenAI 相容)")
    ap.add_argument("--vlm-model", default="Qwen3-VL-30B-A3B-Instruct")
    ap.add_argument("--vlm-timeout", type=int, default=60)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--conf", type=float, default=0.55,
                    help="信心閾值(官方無 confidence、濫送框扣 Precision)。本專案 val 掃描建議 0.55")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--tta", action="store_true", help="分類器測試時增強(翻轉平均)，較穩健稍慢")
    ap.add_argument("--eo-anomaly-threshold", type=float, default=0.5,
                    help="EO 異常(crack)機率門檻，超過才判異常。壓誤報用，預設 0.5(=argmax)")
    ap.add_argument("--ir-anomaly-threshold", type=float, default=0.5,
                    help="IR 異常(hotspot)機率門檻。IR 在新場域易誤報，建議調高(如 0.9)")
    ap.add_argument("--out", default="submission.json")
    # ---- 輸出格式(新格式各不確定點做成可切換參數，方便對齊/探針) ----
    ap.add_argument("--format", default="leaderboard",
                    choices=["leaderboard", "old", "new"],
                    help="leaderboard=T1/T2 驗證可過 parser 的正式格式(路徑 key、"
                         "solar_panel/crack/hotspot、points、異常用 root_cause)；"
                         "old=舊 sample(reason 欄位)；new=上傳格式說明(實測被拒，debug 用)")
    ap.add_argument("--outer", default="list", choices=["list", "dict"],
                    help="新格式最外層：list(記錄陣列) 或 dict(以 image_id__modality 為 key)")
    ap.add_argument("--id-with-ext", action="store_true",
                    help="新格式 image_id 帶副檔名(test_001.jpg)；預設不帶(test_001)")
    ap.add_argument("--modality-style", default="rgb", choices=["rgb", "eo"],
                    help="新格式 EO 的 modality 填 RGB(預設，官方頁寫 RGB/IR) 或 EO")
    ap.add_argument("--hotspot-nospace", action="store_true",
                    help="新格式 hotspot 類別名用 'Hotspot'；預設 'Hot Spot'(官方頁寫法)")
    ap.add_argument("--no-clip", action="store_true",
                    help="關閉 polygon clipping(預設開啟：把座標夾進影像範圍、丟退化框)")
    ap.add_argument("--min-area", type=float, default=4.0,
                    help="clip 後 polygon 面積小於此值(像素²)則丟棄")
    # 灰階化拆成 detector / classifier 兩個獨立開關(reviewer 建議，實驗較乾淨)
    ap.add_argument("--ir-grayscale", action="store_true",
                    help="IR 的 detector 與 classifier 同時灰階化(= 下兩者皆開的捷徑)")
    ap.add_argument("--ir-detector-grayscale", action="store_true",
                    help="只把 IR 偵測器輸入灰階化")
    ap.add_argument("--ir-classifier-grayscale", action="store_true",
                    help="只把 IR 分類器裁切灰階化(reviewer 最想試的 B：detector 彩色、classifier 灰階)")
    ap.add_argument("--eo-grayscale", action="store_true",
                    help="EO 的 detector 與 classifier 同時灰階化(通常不需要)")
    ap.add_argument("--dump-audit", default=None,
                    help="存 audit JSON(每框 detector_conf/anomaly_prob/polygon)供離線調門檻；"
                         "設定時只產 audit、不產 submission")
    args = ap.parse_args()

    rb = ReasonBank(args.reason_bank) if args.reason_bank else None
    # 建立 reason 引擎：retrieval 直接用 bank；vlm/hybrid 走 reason_vlm(失敗自動退回 bank)
    engine = None
    if rb is not None or args.reason_mode != "retrieval":
        if args.reason_mode == "retrieval":
            engine = rb
        else:
            import reason_vlm
            engine = reason_vlm.ReasonEngine(
                mode=args.reason_mode, reason_bank=rb, vlm_url=args.vlm_url,
                vlm_model=args.vlm_model, timeout=args.vlm_timeout)
    eo_clf = (Classifier(args.eo_classifier, tta=args.tta,
                         anomaly_threshold=args.eo_anomaly_threshold)
              if args.eo_classifier else None)
    ir_clf = (Classifier(args.ir_classifier, tta=args.tta,
                         anomaly_threshold=args.ir_anomaly_threshold)
              if args.ir_classifier else None)

    # 解析 detector/classifier 灰階旗標(--ir-grayscale 是兩者皆開的捷徑)
    eo_det_gray = args.eo_grayscale
    eo_clf_gray = args.eo_grayscale
    ir_det_gray = args.ir_grayscale or args.ir_detector_grayscale
    ir_clf_gray = args.ir_grayscale or args.ir_classifier_grayscale

    # ---- audit 模式：只存每框機率，不產 submission ----
    if args.dump_audit:
        clip = not args.no_clip
        images = {"RGB": [], "IR": []}
        boxes = []
        if args.eo_weights and args.eo_images:
            st, bx = infer_audit(args.eo_weights, args.eo_images, args.eo_imgsz,
                                 args.conf, args.iou, args.max_det, "RGB", eo_clf,
                                 clip=clip, min_area=args.min_area,
                                 det_grayscale=eo_det_gray, clf_grayscale=eo_clf_gray)
            images["RGB"] = st; boxes += bx
        if args.ir_weights and args.ir_images:
            st, bx = infer_audit(args.ir_weights, args.ir_images, args.ir_imgsz,
                                 args.conf, args.iou, args.max_det, "IR", ir_clf,
                                 clip=clip, min_area=args.min_area,
                                 det_grayscale=ir_det_gray, clf_grayscale=ir_clf_gray)
            images["IR"] = st; boxes += bx
        audit = {"images": images, "boxes": boxes,
                 "meta": {"conf": args.conf, "clip": clip,
                          "eo_imgsz": args.eo_imgsz, "ir_imgsz": args.ir_imgsz}}
        with open(args.dump_audit, "w", encoding="utf-8") as f:
            json.dump(audit, f, ensure_ascii=False)
        print(f"已寫出 audit：{args.dump_audit}")
        print(f"  影像 RGB {len(images['RGB'])} / IR {len(images['IR'])}、總框 {len(boxes)}")
        # 異常機率分佈速覽(幫你選門檻)
        import collections
        for mod in ("RGB", "IR"):
            ps = sorted((b["anomaly_prob"] for b in boxes if b["modality"] == mod), reverse=True)
            if ps:
                for th in (0.5, 0.7, 0.9, 0.95, 0.99):
                    print(f"  [{mod}] anomaly_prob>={th}: {sum(1 for p in ps if p>=th)} 框")
        return

    eo_by_base, ir_by_base = {}, {}
    clip = not args.no_clip
    if args.eo_weights and args.eo_images:
        eo_by_base = infer_dir(args.eo_weights, args.eo_images, args.eo_imgsz,
                               args.conf, args.iou, args.max_det, "EO", eo_clf, engine,
                               clip=clip, min_area=args.min_area,
                               det_grayscale=eo_det_gray, clf_grayscale=eo_clf_gray)
    else:
        print("略過 EO")
    if args.ir_weights and args.ir_images:
        ir_by_base = infer_dir(args.ir_weights, args.ir_images, args.ir_imgsz,
                               args.conf, args.iou, args.max_det, "IR", ir_clf, engine,
                               clip=clip, min_area=args.min_area,
                               det_grayscale=ir_det_gray, clf_grayscale=ir_clf_gray)
    else:
        print("略過 IR")

    test_keys = load_test_keys(args.test_csv) if args.test_csv else None

    if args.format in ("old", "leaderboard"):
        rfield = "root_cause" if args.format == "leaderboard" else "reason"
        sub = build_old(eo_by_base, ir_by_base, args.eo_prefix, args.ir_prefix,
                        test_keys, reason_field=rfield)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(sub, f, ensure_ascii=False)
        n_img = len(sub)
        n_obj = sum(len(v) for v in sub.values())
        n_anom = sum(1 for v in sub.values() for o in v if o["label"] in ANOMALY_LABELS)
    else:
        sub = build_new(eo_by_base, ir_by_base, id_with_ext=args.id_with_ext,
                        modality_style=args.modality_style,
                        hotspot_nospace=args.hotspot_nospace, outer=args.outer)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(sub, f, ensure_ascii=False)
        records = sub.values() if isinstance(sub, dict) else sub
        n_img = len(records)
        anomaly_new = set(class_map_new(args.hotspot_nospace)[a] for a in ANOMALY_LABELS)
        n_obj = sum(len(r["predictions"]) for r in records)
        n_anom = sum(1 for r in records for p in r["predictions"]
                     if p["label"] in anomaly_new)
        # 印一筆範例，方便你肉眼核對格式
        first = (list(records)[0] if n_img else None)
        print("範例記錄：", json.dumps(first, ensure_ascii=False)[:300] if first else "(空)")

    print(f"已寫出 {args.out}(format={args.format})："
          f"{n_img} 筆、{n_obj} 物件(異常 {n_anom})")
    print(f"驗證(僅舊格式適用)：python /路徑/make_submission.py --check {args.out}")


if __name__ == "__main__":
    main()
