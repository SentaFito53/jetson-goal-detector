#!/usr/bin/env python3
"""
prepare_dataset.py - Siapkan dataset YOLO dari hasil export Label Studio ("YOLO with Images").

Input  : folder hasil unzip export (berisi images/, labels/, classes.txt)
Output : struktur train/val + data.yaml, siap untuk Ultralytics / YOLOv5

Contoh:
  python dataset-tools/prepare_dataset.py --export labels/export_ls --out data/autolabel
  python dataset-tools/prepare_dataset.py --export labels/export_ls --out data/autolabel --val 0.2 --seed 0

Catatan: split di sini ACAK per gambar - cukup untuk model bantu auto-label.
Untuk eksperimen paper, split per SESI (prefix nama file) agar tidak bocor.
"""

import argparse
import os
import random
import shutil
import sys

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="Split export Label Studio ke train/val + data.yaml")
    p.add_argument("--export", required=True, help="Folder hasil unzip export Label Studio")
    p.add_argument("--out", default="data/autolabel", help="Folder output (default data/autolabel)")
    p.add_argument("--val", type=float, default=0.2, help="Proporsi validasi (default 0.2)")
    p.add_argument("--seed", type=int, default=0, help="Seed acak (default 0)")
    return p.parse_args()


def read_names(export_dir):
    path = os.path.join(export_dir, "classes.txt")
    if os.path.isfile(path):
        with open(path) as f:
            names = [line.strip() for line in f if line.strip()]
        if names:
            return names
    print("[WARN] classes.txt tidak ditemukan, memakai nama kelas default: ['ball']")
    return ["ball"]


def main():
    args = parse_args()
    img_dir = os.path.join(args.export, "images")
    lbl_dir = os.path.join(args.export, "labels")
    if not os.path.isdir(img_dir):
        sys.exit(f"[ERROR] Folder {img_dir} tidak ada. Pastikan export memakai 'YOLO with Images' dan sudah di-unzip.")

    names = read_names(args.export)
    images = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT))
    if not images:
        sys.exit(f"[ERROR] Tidak ada gambar di {img_dir}")

    random.Random(args.seed).shuffle(images)
    n_val = max(1, int(round(len(images) * args.val)))
    splits = {"val": images[:n_val], "train": images[n_val:]}

    out = os.path.abspath(args.out)
    if os.path.exists(out):
        shutil.rmtree(out)

    stats = {}
    for split, files in splits.items():
        os.makedirs(os.path.join(out, "images", split))
        os.makedirs(os.path.join(out, "labels", split))
        n_obj = n_neg = 0
        for fname in files:
            shutil.copy2(os.path.join(img_dir, fname), os.path.join(out, "images", split, fname))
            stem = os.path.splitext(fname)[0]
            src_lbl = os.path.join(lbl_dir, stem + ".txt")
            dst_lbl = os.path.join(out, "labels", split, stem + ".txt")
            lines = []
            if os.path.isfile(src_lbl):
                with open(src_lbl) as f:
                    lines = [l for l in f.read().splitlines() if l.strip()]
            # Tulis file label (kosong = negative sample, tanpa bola)
            with open(dst_lbl, "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            if lines:
                n_obj += len(lines)
            else:
                n_neg += 1
        stats[split] = (len(files), n_obj, n_neg)

    yaml_path = os.path.join(out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {out}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("names:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")

    print(f"[INFO] Kelas: {names}")
    for split, (n_img, n_obj, n_neg) in stats.items():
        print(f"[INFO] {split:5s}: {n_img} gambar, {n_obj} objek, {n_neg} gambar tanpa objek")
    print(f"[INFO] data.yaml: {yaml_path}")


if __name__ == "__main__":
    main()
