#!/usr/bin/env python3
"""从 ScanNet val 划分中取子集，在 val_sub10 目录下建立指向 .pth 的符号链接。

子集大小：n = min(max(1, len(val)//10), cap)，默认 cap=10，与「约 1/10 且约 10 张可视化」对齐。
"""
import argparse
import glob
import os
import sys

_PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT_DATA = os.path.join(_PROJECT, "data", "scannet_processed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "data_root",
        nargs="?",
        default=_DEFAULT_DATA,
        help="scannet_processed 根目录",
    )
    ap.add_argument(
        "--cap",
        type=int,
        default=10,
        help="最多链接多少个场景（默认 10）",
    )
    args = ap.parse_args()

    data_root = os.path.expanduser(args.data_root)
    val_dir = os.path.join(data_root, "val")
    out_dir = os.path.join(data_root, "val_sub10")

    files = sorted(glob.glob(os.path.join(val_dir, "*.pth")))
    if not files:
        print(f"FAILED: no .pth in {val_dir}", file=sys.stderr)
        sys.exit(1)

    n_frac = max(1, len(files) // 10)
    n = min(n_frac, args.cap)
    sel = files[:n]

    os.makedirs(out_dir, exist_ok=True)
    for f in sel:
        base = os.path.basename(f)
        dst = os.path.join(out_dir, base)
        try:
            if os.path.lexists(dst):
                os.remove(dst)
        except OSError:
            pass
        os.symlink(os.path.abspath(f), dst)

    print(f"val total={len(files)}, n_frac(1/10)={n_frac}, cap={args.cap} -> linked={len(sel)} -> {out_dir}")
    for s in sel:
        print(" ", os.path.basename(s))


if __name__ == "__main__":
    main()
