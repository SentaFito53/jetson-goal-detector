#!/usr/bin/env python3
"""
make_preannotations.py - Jalankan model YOLO pada gambar yang BELUM dilabel, lalu buat
file JSON pre-annotation untuk diimpor ke Label Studio (tinggal dikoreksi, bukan dari nol).

Contoh:
  python dataset-tools/make_preannotations.py \
      --model runs/detect/autolabel/weights/best.pt \
      --images dataset/raw \
      --doc-root . \
      --labeled-export labels/export_ls \
      --out labels/preannotations.json

--doc-root harus SAMA dengan LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT saat Label Studio dijalankan.
--labeled-export (opsional): folder export Label Studio; gambar yang sudah dilabel akan dilewati.
"""

import argparse
import json
import os
import re
import sys

from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# Label Studio kadang menambahkan prefix hash 8 karakter pada nama file export, mis. "1a2b3c4d-img_00001.jpg"
HASH_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def parse_args():
    p = argparse.ArgumentParser(description="Buat pre-annotation Label Studio dari model YOLO")
    p.add_argument("--model", required=True, help="Path bobot model (best.pt)")
    p.add_argument("--images", required=True, help="Folder gambar mentah (mis. dataset/raw)")
    p.add_argument("--doc-root", required=True,
                   help="Sama dengan LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT")
    p.add_argument("--labeled-export", default=None,
                   help="Folder export Label Studio untuk melewati gambar yang sudah dilabel")
    p.add_argument("--out", default="labels/preannotations.json", help="File JSON output")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence minimum (default 0.25)")
    p.add_argument("--imgsz", type=int, default=640, help="Ukuran input inferensi (default 640)")
    p.add_argument("--device", default="mps", help="mps / cpu / 0 (default mps)")
    p.add_argument("--label", default="ball", help="Nama label di Label Studio (default ball)")
    p.add_argument("--from-name", default="label", help="name pada <RectangleLabels> (default label)")
    p.add_argument("--to-name", default="image", help="name pada <Image> (default image)")
    p.add_argument("--model-version", default="autolabel-v1", help="Penanda versi model")
    return p.parse_args()


def labeled_names(export_dir):
    names = set()
    if not export_dir:
        return names
    img_dir = os.path.join(export_dir, "images")
    if not os.path.isdir(img_dir):
        print(f"[WARN] {img_dir} tidak ada, tidak ada gambar yang dilewati.")
        return names
    for f in os.listdir(img_dir):
        names.add(f)
        names.add(HASH_PREFIX.sub("", f))
    return names


def main():
    args = parse_args()
    images_dir = os.path.abspath(args.images)
    doc_root = os.path.abspath(args.doc_root)
    if not images_dir.startswith(doc_root):
        sys.exit("[ERROR] --images harus berada di dalam --doc-root (aturan local files Label Studio).")

    skip = labeled_names(args.labeled_export)
    files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith(IMG_EXT))
    # Nama file di export bisa diberi awalan apa pun oleh Label Studio (hash, path, dll.),
    # jadi dianggap "sudah dilabel" jika nama export DIAKHIRI nama file asli.
    todo = [f for f in files if f not in skip and not any(s.endswith(f) for s in skip)]
    print(f"[INFO] {len(files)} gambar, {len(files) - len(todo)} sudah dilabel, {len(todo)} akan diprediksi.")
    if not todo:
        sys.exit("[INFO] Tidak ada gambar yang perlu diprediksi.")

    model = YOLO(args.model)
    tasks = []
    n_with_pred = 0

    bad_files = []
    for i, fname in enumerate(todo, 1):
        path = os.path.join(images_dir, fname)
        try:
            preds = model.predict(path, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)
        except Exception as e:  # file rusak / tidak terbaca
            preds = []
            print(f"[WARN] Gagal memproses {fname}: {e}")
        if not preds:
            bad_files.append(fname)
            continue
        res = preds[0]
        h, w = res.orig_shape
        rel = os.path.relpath(path, doc_root)

        result, scores = [], []
        for box, score in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            x1, y1, x2, y2 = box
            result.append({
                "from_name": args.from_name,
                "to_name": args.to_name,
                "type": "rectanglelabels",
                "original_width": w,
                "original_height": h,
                "image_rotation": 0,
                "value": {
                    "x": 100.0 * x1 / w,
                    "y": 100.0 * y1 / h,
                    "width": 100.0 * (x2 - x1) / w,
                    "height": 100.0 * (y2 - y1) / h,
                    "rotation": 0,
                    "rectanglelabels": [args.label],
                },
                "score": float(score),
            })
            scores.append(float(score))

        task = {"data": {args.to_name: "/data/local-files/?d=" + rel}}
        # Gambar tanpa deteksi tetap diimpor (tanpa prediksi) supaya bisa dicek manual
        task["predictions"] = [{
            "model_version": args.model_version,
            "score": max(scores) if scores else 0.0,
            "result": result,
        }]
        if result:
            n_with_pred += 1
        tasks.append(task)

        if i % 50 == 0 or i == len(todo):
            print(f"[INFO] {i}/{len(todo)} diproses")

    with open(args.out, "w") as f:
        json.dump(tasks, f, indent=1)
    print(f"[INFO] {len(tasks)} task ditulis ke {args.out} ({n_with_pred} dengan prediksi, "
          f"{len(tasks) - n_with_pred} tanpa deteksi).")
    if bad_files:
        print(f"[WARN] {len(bad_files)} file tidak terbaca dan dilewati (kemungkinan rusak):")
        for f in bad_files:
            print("       -", f)


if __name__ == "__main__":
    main()
