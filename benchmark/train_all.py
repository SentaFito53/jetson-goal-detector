#!/usr/bin/env python3
"""Lab PC: train every enabled model in models.json, one after another. Finished models are skipped on a rerun.

  python train_all.py [--only yolov5n yolo26n] [--epochs 100] [--seeds 0 1 2] [--data name]
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def nanodet_config(data, out, m, size, epochs):
    import yaml
    c = yaml.safe_load((ROOT / "repos/nanodet/config/nanodet-plus-m_416.yml").read_text())
    arch = c["model"]["arch"]
    c["save_dir"], c["class_names"] = str(out), ["ball"]
    c["model"]["weight_averager"]["decay"] = 0.999
    arch["backbone"]["pretrain"] = False
    arch["head"]["num_classes"] = arch["aux_head"]["num_classes"] = 1
    for s in ("train", "val"):
        c["data"][s].update(img_path=f"{data}/images/{s}", ann_path=f"{data}/{s}.json", input_size=list(size))
    c["device"].update(batchsize_per_gpu=m["batch"], workers_per_gpu=6)
    sch = c["schedule"]
    sch["load_model"] = str(ROOT / "weights" / m["weights"])
    sch["optimizer"]["lr"], sch["warmup"]["steps"] = 0.0005, 100
    sch["total_epochs"] = sch["lr_schedule"]["T_max"] = epochs
    sch["val_intervals"], c["log"]["interval"] = min(5, epochs), 10
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yml").write_text(yaml.safe_dump(c, sort_keys=False))
    return out / "config.yml"


def command(name, m, data, out, size, epochs, seed):
    py, e, b, s = sys.executable, str(epochs), str(m["batch"]), str(seed)
    if m["type"] == "ultralytics":
        code = (f"from ultralytics import YOLO; YOLO({str(ROOT/'weights'/m['weights'])!r}).train(data={str(data/'data.yaml')!r}, epochs={e}, "
                f"patience={e}, imgsz={size[0]}, batch={b}, seed={s}, workers=6, device=0, project={str(out.parent)!r}, name={out.name!r}, exist_ok=True)")
        return [py, "-c", code], ROOT / "weights", out / "weights/best.pt"
    if m["type"] == "yolov5":
        c = [py, "train.py", "--data", str(data/"data.yaml"), "--weights", str(ROOT/"weights"/m["weights"]), "--img", str(size[0]), "--epochs", e,
             "--patience", e, "--batch", b, "--seed", s, "--workers", "6", "--project", str(out.parent), "--name", out.name, "--exist-ok"]
        return c + (["--cfg", m["cfg"]] if m.get("cfg") else []), ROOT / "repos/yolov5", out / "weights/best.pt"
    if m["type"] == "nanodet":
        cfg = nanodet_config(data, out, m, size, epochs)
        return [str(ROOT/".venv-nanodet/bin/python"), "tools/train.py", str(cfg), "--seed", s], ROOT / "repos/nanodet", out / "model_best/nanodet_model_best.pth"
    if m["type"] == "ssd":
        return [py, str(HERE/"ssd_mobilenetv2.py"), "--data", str(data), "--out", str(out), "--width", str(size[0]), "--height", str(size[1]),
                "--epochs", e, "--batch", b, "--seed", s], ROOT, out / "best.pt"
    raise SystemExit(f"unknown type {m['type']}")


def main():
    conf = json.loads((HERE / "models.json").read_text())
    a = argparse.ArgumentParser(); a.add_argument("--only", nargs="*"); a.add_argument("--data")
    a.add_argument("--epochs", type=int, default=conf["epochs"]); a.add_argument("--seeds", type=int, nargs="*", default=conf["seeds"])
    a = a.parse_args()
    name = a.data or (ROOT / "datasets/CURRENT").read_text().strip()
    data = ROOT / "datasets" / name
    todo = [(n, m, s) for s in a.seeds for n, m in conf["models"].items() if (n in a.only if a.only else m.get("enabled", True))]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "repos/nanodet"), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONWARNINGS="ignore", WANDB_MODE="disabled")
    status = []
    for k, (n, m, s) in enumerate(todo, 1):
        out = ROOT / "runs/bench" / name / f"{n}_s{s}"
        done = out / "DONE.json"
        title = f"[{k}/{len(todo)}] {n} seed {s}"
        if done.exists() and json.loads(done.read_text())["epochs"] == a.epochs:
            print(title, "already trained, skipped", flush=True); status.append((n, s, "already done")); continue
        if out.exists():
            shutil.rmtree(out)                       # unfinished run of this same model
        cmd, cwd, best = command(n, m, data, out, conf["input"], a.epochs, s)
        print(f"\n{'='*100}\n{title}: {a.epochs} epochs on {name}\n{'='*100}", flush=True)
        t = time.time(); code = subprocess.run(cmd, cwd=cwd, env=env).returncode
        ok = code == 0 and best.exists()
        if ok:
            done.write_text(json.dumps(dict(model=n, seed=s, type=m["type"], epochs=a.epochs, input=conf["input"], weights=str(best), minutes=round((time.time()-t)/60, 1))))
        status.append((n, s, f"done in {(time.time()-t)/60:.1f} min" if ok else f"FAILED (exit code {code})"))
    print("\n" + "="*100)
    for n, s, r in status:
        print(f"{n:18s} seed {s}  {r}")
    bad = any("FAILED" in r for *_, r in status)
    print("TRAINING FINISHED, WITH FAILURES" if bad else "ALL MODELS TRAINED", flush=True)
    sys.exit(bad)


if __name__ == "__main__":
    main()
