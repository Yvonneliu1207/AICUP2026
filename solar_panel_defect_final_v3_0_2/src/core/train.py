#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py — 訓練 YOLO11-OBB 單一 class(panel) 偵測器。

EO 與 IR 兩個模態的影像域差異大(RGB vs 熱影像灰階、解析度也不同)，
建議「各自訓練一個模型」，效果比合併訓練好。分兩次跑即可。

範例：
    # EO(1920x1080)：影像大、板子多，imgsz 建議 1280 以上
    python train.py --data yolo_dataset_EO/data_EO.yaml --modality EO \
        --model yolo11s-obb.pt --imgsz 1280 --epochs 150 --batch 8 --device 0

    # IR(640x512)：imgsz 640 即可
    python train.py --data yolo_dataset_IR/data_IR.yaml --modality IR \
        --model yolo11s-obb.pt --imgsz 640 --epochs 150 --batch 16 --device 0

輸出：runs/obb/<modality>_<model>/weights/best.pt
"""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data_*.yaml 路徑")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--model", default="yolo11s-obb.pt",
                    help="預訓練權重：yolo11n/s/m/l/x-obb.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4,
                    help="實際 batch(受 VRAM 限制)。8GB VRAM：EO 用 4(不行降 2)、IR 用 16")
    ap.add_argument("--nbs", type=int, default=64,
                    help="等效 batch(梯度累積目標)。real batch 小也能靠這個維持訓練穩定")
    ap.add_argument("--cache", default="ram",
                    help="'ram'/'disk'/False。64GB 系統記憶體建議 ram，消除 I/O 瓶頸")
    ap.add_argument("--workers", type=int, default=8, help="dataloader 執行緒數")
    ap.add_argument("--device", default="0", help="'0' / '0,1' / 'cpu'")
    ap.add_argument("--patience", type=int, default=30, help="early stop 容忍 epoch")
    ap.add_argument("--project", default="runs/obb")
    args = ap.parse_args()

    # 'ram'/'disk' 用字串，False 用布林
    cache = args.cache
    if isinstance(cache, str) and cache.lower() in ("false", "0", "none"):
        cache = False

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        nbs=args.nbs,           # 梯度累積：等效 batch = nbs，小 VRAM 也能穩定訓練
        cache=cache,            # 用 64GB RAM 快取影像，把 GPU 餵滿
        workers=args.workers,
        amp=True,               # 混合精度：activation 記憶體約砍半(8GB 必開)
        device=args.device,
        patience=args.patience,
        project=args.project,
        name=f"{args.modality}_{args.model.replace('.pt','')}",
        # ---- 針對「擁擠場景 + 旋轉矩形」的設定 ----
        # 板子是硬性剛體、方向任意 → 開旋轉/翻轉增強有幫助
        degrees=180.0,      # OBB 適合大角度旋轉增強
        fliplr=0.5,
        flipud=0.5,
        mosaic=1.0,         # 增加每張圖的物件密度與多樣性
        close_mosaic=15,    # 最後 15 個 epoch 關掉 mosaic 收斂更穩
        translate=0.1,
        scale=0.5,
        # 一張圖最多物件可達 ~100，放寬上限避免被截斷
        max_det=300,
        # 影像多為深色背景 + 高細節，hsv 增強溫和一點
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        cos_lr=True,
        seed=42,
        verbose=True,
    )
    # 訓練後在 val 上驗證
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device,
                        max_det=300)
    print("=== VAL metrics ===")
    print("mAP50-95(box):", metrics.box.map)
    print("mAP50(box):   ", metrics.box.map50)
    print("Precision:    ", metrics.box.mp)
    print("Recall:       ", metrics.box.mr)
    seg = getattr(metrics, "seg", None)
    if seg is not None:
        print("mAP50-95(mask):", seg.map, " mAP50(mask):", seg.map50)


if __name__ == "__main__":
    main()
