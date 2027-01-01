# models/

Model yang dipakai v0.0.1:

- `yolov5n_s0.fp16.engine` — engine TensorRT yang dipakai saat jalan (dibuat di Jetson ini, TensorRT 8.2.1).
- `yolov5n_s0.onnx` — sumber engine di atas. Input 512×288, hanya bola, output `boxes` dan `scores`.

Keduanya disalin dari goal detector lama di Jetson yang sama.

File engine hanya cocok untuk device + versi TensorRT tempat ia dibuat. Kalau hilang atau tidak cocok,
buat ulang di Jetson dengan `./tools/build_engine.sh`.

Memakai model lain? Ubah `model.onnx`, `model.engine`, dan `model.ball_class_id` di `config/config.json`.
