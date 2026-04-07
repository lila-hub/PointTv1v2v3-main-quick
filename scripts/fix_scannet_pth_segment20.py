#!/usr/bin/env python3
"""将已有 .pth 中全为 -1 的 semantic_gt20 用同目录 scene 子文件夹里的 segment20.npy 修正（原地覆盖）。"""
import glob
import os
import sys

import numpy as np
import torch

_PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT = os.path.join(_PROJECT, "data", "scannet_processed")


def main():
    root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else _DEFAULT)
    n_fix = 0
    for split in ("train", "val", "test"):
        sp = os.path.join(root, split)
        if not os.path.isdir(sp):
            continue
        for pth in glob.glob(os.path.join(sp, "*.pth")):
            name = os.path.splitext(os.path.basename(pth))[0]
            seg_npy = os.path.join(sp, name, "segment20.npy")
            if not os.path.isfile(seg_npy):
                continue
            data = torch.load(pth)
            sem_new = np.load(seg_npy).reshape(-1).astype(np.int64)
            n = data["coord"].shape[0]
            if sem_new.shape[0] != n:
                print(f"skip {pth}: len mismatch {sem_new.shape[0]} vs coord {n}")
                continue
            old = data.get("semantic_gt20")
            if old is not None:
                old = np.asarray(old).reshape(-1)
                if old.shape[0] == n and np.array_equal(old, sem_new):
                    continue
            data["semantic_gt20"] = sem_new
            torch.save(data, pth)
            n_fix += 1
    print(f"Updated {n_fix} .pth files under {root}")


if __name__ == "__main__":
    main()
