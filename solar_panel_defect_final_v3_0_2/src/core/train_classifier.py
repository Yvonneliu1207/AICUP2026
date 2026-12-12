#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_classifier.py — 訓練 Stage 2 模組分類器(timm)。

EO：分 {solar_panel, crack}；IR：分 {solar_panel, hotspot}。各訓一個。
普通 shuffle + 普通 CrossEntropyLoss；不平衡靠 train 下採樣(20:1)處理，val 保留自然分佈。

輸出 checkpoint 內含權重、類別名稱、模型名、影像尺寸，供 predict_submit.py 直接載入。

範例(8GB VRAM 友善)：
    python train_classifier.py --data crops_EO --out clf_EO.pt \
        --model efficientnet_b0 --imgsz 224 --epochs 30 --batch 64 --device cuda
    python train_classifier.py --data crops_IR --out clf_IR.pt \
        --model efficientnet_b0 --imgsz 224 --epochs 30 --batch 64 --device cuda
"""
import argparse, os, collections, json
import torch, torch.nn as nn
from torch.utils.data import DataLoader
import timm
from torchvision import datasets, transforms


def build_loaders(data_dir, imgsz, batch, workers, erasing=0.25):
    # erasing=0 關閉 RandomErasing(reviewer 建議：異常可能是局部小塊，
    # RandomErasing 有機會剛好把 hotspot/crack 擦掉；IR 尤其建議設 0)
    aug = [
        transforms.Resize((imgsz, imgsz)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    if erasing and erasing > 0:
        aug.append(transforms.RandomErasing(p=erasing))
    train_tf = transforms.Compose(aug)
    val_tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), val_tf)

    # P0 修正：取消 WeightedRandomSampler(避免與 loss 加權「雙重平衡」導致機率嚴重失真，
    # 進而造成 test 大量 FP)。改普通 shuffle；類別不平衡由「20:1 下採樣 + 之後校準」處理。
    counts = collections.Counter(train_ds.targets)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False,
                            num_workers=workers, pin_memory=True)
    return train_ds, val_ds, train_loader, val_loader, counts


@torch.no_grad()
def _average_precision(scores, is_pos):
    """手算 PR-AUC(Average Precision)：依分數排序，取每個 recall 點的 precision。"""
    import numpy as np
    order = np.argsort(-np.asarray(scores))
    y = np.asarray(is_pos)[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    P = tp / np.maximum(tp + fp, 1)
    total_pos = max(int(y.sum()), 1)
    R = tp / total_pos
    # AP = sum over recall increments of precision
    ap = 0.0; prev_r = 0.0
    for p, r in zip(P, R):
        ap += p * (r - prev_r); prev_r = r
    return float(ap)


def evaluate(model, loader, device, classes):
    import torch
    anomaly_idx = [i for i, c in enumerate(classes) if c != "solar_panel"]
    ai = anomaly_idx[0] if anomaly_idx else 0
    model.eval()
    n = collections.Counter(); correct = collections.Counter()
    tp = collections.Counter(); fp = collections.Counter(); fn = collections.Counter()
    scores = []; is_pos = []
    for x, y in loader:
        x = x.to(device); logits = model(x)
        prob = logits.softmax(1).cpu()
        pred = prob.argmax(1)
        for p, t, pr in zip(pred.tolist(), y.tolist(), prob):
            n[t] += 1
            if p == t: correct[t] += 1; tp[t] += 1
            else: fp[p] += 1; fn[t] += 1
            scores.append(float(pr[ai])); is_pos.append(1 if t == ai else 0)
    lines = []
    anomaly_f1 = 0.0
    for i, c in enumerate(classes):
        rec = correct[i] / n[i] if n[i] else 0.0
        prec = tp[i] / (tp[i] + fp[i]) if (tp[i] + fp[i]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        lines.append(f"    {c:12s} n={n[i]:4d}  P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
        if c != "solar_panel":
            anomaly_f1 = f1
    acc = sum(correct.values()) / max(1, sum(n.values()))
    pr_auc = _average_precision(scores, is_pos) if any(is_pos) else 0.0
    return acc, "\n".join(lines), anomaly_f1, pr_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="ImageFolder 根目錄(含 train/ val/)")
    ap.add_argument("--out", required=True, help="輸出 checkpoint .pt")
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--select", default="anomaly_f1", choices=["anomaly_f1","pr_auc"],
                    help="選 best model 的指標;pr_auc 對極端不平衡較合理")
    ap.add_argument("--erasing", type=float, default=0.25,
                    help="RandomErasing 機率；IR/crack 建議設 0(避免擦掉局部異常)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pretrained", action="store_true", default=True)
    args = ap.parse_args()

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    train_ds, val_ds, train_loader, val_loader, counts = build_loaders(
        args.data, args.imgsz, args.batch, args.workers, erasing=args.erasing)
    classes = train_ds.classes
    print(f"類別: {classes} | 訓練樣本分佈: "
          f"{ {classes[c]: n for c, n in counts.items()} }")

    model = timm.create_model(args.model, pretrained=args.pretrained,
                              num_classes=len(classes)).to(device)
    # 讀裁切 pad(build_crops 寫的 meta.json)，存進 checkpoint 供推論對齊
    pad = 0.0
    meta_p = os.path.join(args.data, "meta.json")
    if os.path.exists(meta_p):
        try:
            pad = float(json.load(open(meta_p, encoding="utf-8")).get("pad", 0.0))
        except Exception:
            pad = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # P0 修正：普通 CrossEntropyLoss(不再對異常加權，避免與採樣「雙重平衡」)
    crit = nn.CrossEntropyLoss()
    use_amp = (device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()
        acc, report, anomaly_f1, pr_auc = evaluate(model, val_loader, device, classes)
        metric = pr_auc if args.select == "pr_auc" else anomaly_f1
        print(f"[ep {ep:3d}] val_acc={acc:.4f} anomaly_F1={anomaly_f1:.4f} "
              f"PR_AUC={pr_auc:.4f}\n{report}")
        # 以 --select 指定的指標選 best(pr_auc 對極端不平衡的 ranking 更合理)
        if metric > best:
            best = metric
            torch.save({"model_name": args.model, "imgsz": args.imgsz,
                        "classes": classes, "pad": pad,
                        "state_dict": model.state_dict()}, args.out)
            print(f"  ✓ 存檔 best → {args.out} ({args.select}={metric:.4f})")

    print(f"完成。最佳 {args.select}={best:.4f}，checkpoint: {args.out}")


if __name__ == "__main__":
    main()
