#!/usr/bin/env python3
"""Lab PC: turn Label Studio exports ("YOLO with Images", unzipped) into one benchmark dataset.

  python make_dataset.py --name match1 --train incoming/trainA incoming/trainB --test incoming/test

Train and validation are split by capture burst (a pause of 4 s starts a new burst), never image by image.
Pass a separate recording with --test. Without it, test bursts are taken from the training recordings.
Training images also get 3 changed copies each (light, colour, shadow, blur, noise); val and test stay original.
"""
import argparse, json, os, random, re, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from augment import augment

ROOT = Path(__file__).resolve().parent.parent


def items(folders):
    out, seen = [], set()
    for folder in folders:
        folder = Path(folder)
        found = [p for p in sorted(folder.glob("**/*.*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                 and "images" in p.parts and "_aug" not in p.stem]
        if not found:
            sys.exit(f"No images found in {folder}/images")
        for p in found:
            m = re.search(r"img_\d+_(\d{8}-\d{6}-\d{3})", p.name)
            key = m.group(0) if m else p.name
            if key in seen:
                continue
            seen.add(key)
            parts = list(p.parts); i = len(parts) - 1 - parts[::-1].index("images"); parts[i] = "labels"
            t = datetime.strptime(m.group(1) + "000", "%Y%m%d-%H%M%S-%f").timestamp() if m else None
            out.append(dict(img=p, lbl=Path(*parts).with_suffix(".txt"), key=key, t=t))
    return out


def bursts(its):
    timed = sorted((i for i in its if i["t"] is not None), key=lambda i: i["t"])
    groups = []
    for i in timed:
        if not groups or i["t"] - groups[-1][-1]["t"] > 4:
            groups.append([])
        groups[-1].append(i)
    return groups + [[i] for i in its if i["t"] is None]


def take(groups, share, rng):
    """Remove random bursts until about `share` of the images is taken."""
    total, picked = sum(map(len, groups)), []
    order = groups[:]; rng.shuffle(order)
    for g in order:
        if sum(map(len, picked)) >= share * total or len(groups) < 2:
            break
        picked.append(g); groups.remove(g)
    return picked


def changed_copy(job):
    src, dst, seed = job
    cv2.setNumThreads(1)
    cv2.imwrite(dst, augment(cv2.imread(src), np.random.default_rng(seed)), [1, 92])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True); a.add_argument("--train", nargs="+", required=True)
    a.add_argument("--test", nargs="*", default=[]); a.add_argument("--copies", type=int, default=3)
    a.add_argument("--val-share", type=float, default=0.15); a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    out = ROOT / "datasets" / a.name
    if out.exists():
        sys.exit(f"{out} already exists. Use another --name.")
    rng, jobs = random.Random(a.seed), []
    groups = bursts(items(a.train))
    if a.test:
        test = items(a.test)
        train_keys = {i["key"] for g in groups for i in g}
        if any(i["key"] in train_keys for i in test):
            sys.exit("Some images are in both --train and --test.")
    else:
        print("WARNING: no --test recording, so the test images come from the training recordings.")
        test = [i for g in take(groups, 0.15, rng) for i in g]
    val = [i for g in take(groups, a.val_share, rng) for i in g]
    splits = dict(train=[i for g in groups for i in g], val=val, test=test)
    for split, its in splits.items():
        (out / "images" / split).mkdir(parents=True); (out / "labels" / split).mkdir(parents=True)
        coco = dict(info={}, images=[], annotations=[], categories=[dict(id=1, name="ball")])
        empty = nolabel = 0
        for it in its:
            img = cv2.imread(str(it["img"]))
            if img is None:
                print("WARNING: unreadable image skipped:", it["img"]); continue
            h, w = img.shape[:2]
            if it["lbl"].is_file():
                rows = [list(map(float, l.split()[1:5])) for l in it["lbl"].read_text().splitlines() if l.strip()]
            else:
                rows = []; nolabel += 1
            empty += not rows
            text = "".join("0 " + " ".join(f"{v:.6f}" for v in r) + "\n" for r in rows)
            n = a.copies if split == "train" else 0
            for k in range(-1, n):
                stem = it["key"].rsplit(".", 1)[0] if it["key"].endswith((".jpg", ".png")) else it["key"]
                name = stem + (f"_aug{k}" if k >= 0 else "")
                dst = out / "images" / split / (name + ".jpg")
                if k >= 0:
                    jobs.append((str(it["img"]), str(dst), [a.seed, len(jobs)]))
                elif it["img"].suffix.lower() in (".jpg", ".jpeg"):
                    shutil.copy2(it["img"], dst)
                else:
                    cv2.imwrite(str(dst), img, [1, 98])
                (out / "labels" / split / (name + ".txt")).write_text(text)
                iid = len(coco["images"]) + 1
                coco["images"].append(dict(id=iid, file_name=dst.name, width=w, height=h))
                for x, y, bw, bh in rows:
                    coco["annotations"].append(dict(id=len(coco["annotations"]) + 1, image_id=iid, category_id=1, iscrowd=0,
                                                    bbox=[(x - bw/2) * w, (y - bh/2) * h, bw * w, bh * h], area=bw * w * bh * h))
        (out / f"{split}.json").write_text(json.dumps(coco))
        print(f"{split:5s}: {len(its)} images, {empty} without a ball, {len(coco['images'])} files after augmentation")
        if nolabel:
            print(f"WARNING: {nolabel} {split} images have no label file and count as 'no ball'. Check that this is right.")
        if not its:
            sys.exit(f"The {split} set is empty. Record more separate bursts.")
    with ProcessPoolExecutor(min(8, os.cpu_count())) as pool:
        list(pool.map(changed_copy, jobs, chunksize=8))
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ball\n")
    (ROOT / "datasets/CURRENT").write_text(a.name)
    print("Ready:", out)


if __name__ == "__main__":
    main()
