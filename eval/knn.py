"""Weighted k-NN evaluation of a frozen backbone on ImageNet-100 (single GPU).

python eval/knn.py --ckpt logs/ijepa_r50/last.pth --out results/knn.json
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.common import (accuracy, eval_transform, extract_features, in100_samples, load_backbone,  # noqa: E402
                         load_in100_wnids, make_loader, write_result)


def knn_predict(train_f, train_y, test_f, k=20, T=0.07, num_classes=100, chunk=2048):
    """DINO-style weighted k-NN on L2-normalised features. Returns logits-like class scores (N_test, C)."""
    scores = []
    train_f_t = train_f.t().contiguous()
    for i in range(0, test_f.shape[0], chunk):
        sim = test_f[i:i + chunk] @ train_f_t  # (b, N_train)
        topv, topi = sim.topk(k, dim=1)
        w = (topv / T).exp()
        onehot = F.one_hot(train_y[topi], num_classes).float()  # (b,k,C)
        scores.append((onehot * w.unsqueeze(-1)).sum(1))
    return torch.cat(scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--key", default="target_encoder")
    p.add_argument("--arch", default="resnet50")
    p.add_argument("--train-root", default="/dataset/imagenet/train")
    p.add_argument("--val-root", default="/dataset/imagenet/val")
    p.add_argument("--classes-json", default=None)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--k", type=int, nargs="+", default=[10, 20, 100])
    p.add_argument("--T", type=float, default=0.07)
    p.add_argument("--out", default="results/knn.json")
    p.add_argument("--limit", type=int, default=0, help="debug: limit #train images")
    a = p.parse_args()

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    wnids = load_in100_wnids(a.classes_json) if a.classes_json else load_in100_wnids()
    tr = in100_samples(a.train_root, wnids)
    va = in100_samples(a.val_root, wnids)
    if a.limit:
        tr = tr[:: max(1, len(tr) // a.limit)]
    net, src = load_backbone(a.ckpt, a.arch, a.key)
    net = net.to(dev).to(memory_format=torch.channels_last)
    print(f"[knn] backbone: {src} | train {len(tr)} | val {len(va)}", flush=True)

    t0 = time.time()
    ftr, ytr = extract_features(net, make_loader(tr, eval_transform(), a.bs, a.workers), dev)
    fva, yva = extract_features(net, make_loader(va, eval_transform(), a.bs, a.workers), dev)
    print(f"[knn] features extracted in {time.time()-t0:.0f}s | dim {ftr.shape[1]}", flush=True)
    ftr, fva = F.normalize(ftr, dim=1).to(dev), F.normalize(fva, dim=1).to(dev)
    ytr, yva = ytr.to(dev), yva.to(dev)

    res = {"ckpt": a.ckpt, "backbone": src, "n_train": len(tr), "n_val": len(va), "T": a.T}
    for k in a.k:
        sc = knn_predict(ftr, ytr, fva, k=k, T=a.T, num_classes=len(wnids))
        top1, top5 = accuracy(sc, yva)
        res[f"knn{k}_top1"] = 100.0 * top1 / len(yva)
        res[f"knn{k}_top5"] = 100.0 * top5 / len(yva)
        print(f"[knn] k={k:3d}  top1 {res[f'knn{k}_top1']:.2f}  top5 {res[f'knn{k}_top5']:.2f}", flush=True)
    write_result(a.out, res)


if __name__ == "__main__":
    main()
