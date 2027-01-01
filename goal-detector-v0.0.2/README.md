# Goal Detector v0.0.2 — build uji untuk Jetson Nano

## Perubahan dari v0.0.1

- Model bola `yolov5n_s0` (YOLOv5n, dilatih dengan foto day2, 512x288, FP16). Engine-nya disalin dari `~/goal-benchmark/engines`.
- Kamera dibaca langsung lewat V4L2 (`goal_detector/v4l2cam.py`): YUYV 640x360, 30 fps tetap. `camera.reader: "opencv"` memakai cara lama.
- Setiap bola diikuti sendiri-sendiri. Dua bola dalam gambar tidak lagi menghasilkan gol palsu.
- Bola yang diikuti dari luar ke dalam zona dihitung setelah 2 frame (`goal.confirm_tracked`); bola yang pertama kali terlihat di dalam zona setelah 3 frame (`goal.confirm_frames`).
- Gambar kamera berbeda dari v0.0.1 (640x360), jadi **zona gol harus dikalibrasi lagi**.
- Belum diuji di Jetson dengan kamera (31-12-2026).

## Perubahan dari v0.0.0

- Kamera bisa dibuka di OpenCV 3.2 bawaan JetPack 4.6 (`camera.source` sekarang `0`).
- Memakai model bola RoboCup `yolov8n_robocup15k` (bola = kelas `0`).
- Tidak lagi crash saat bola terdeteksi (`cv2.dnn` tidak ada di OpenCV 3.2).
- Tanpa model, alat tidak lagi memakai detektor warna palsu: kamera tetap tampil, tetapi gol tidak dihitung.
- Bola yang diam di gawang lalu tertutup sebentar tidak dihitung dua kali.
- `gc.bind`: pilih jaringan untuk mengirim gol (kosong = otomatis, `eth0`, `wlan0`, atau IP alat ini).
- Tes logika tanpa kamera: `python3 tests/test_core.py`.

Versi uji untuk melihat performa Jetson Nano sebagai goal detector RoboCup:
**kamera USB → YOLOv8n (TensorRT) → logika gol → GUI web + kirim ke GameController.**

Tidak ada layar sentuh. GUI berjalan **di browser**, jadi bisa dibuka dari laptop
(`http://<ip-jetson>:8080`) dengan ukuran jendela apa pun, atau dari browser di dalam remote desktop.
Saat tidak ada yang membuka GUI, Jetson berhenti meng-encode video sehingga hemat daya,
sementara deteksi tetap berjalan.

---

## 1. Isi folder

```
goal-detector-v0.0.2/
├── install.sh              # setup sekali di Jetson (cek sistem, build engine TensorRT, service)
├── run.sh                  # jalankan (foreground)
├── config/config.json      # semua pengaturan (bisa juga diubah dari GUI → Settings)
├── models/                 # model bola (.onnx dan .engine)
├── goal_detector/          # source code (Python 3.6, tanpa pip install)
│   └── static/             # GUI web (HTML/CSS/JS, tanpa internet)
├── tools/
│   ├── export_yolov5_onnx.sh   # (di LAPTOP) export YOLOv5 .pt → .onnx
│   ├── build_engine.sh         # (di Jetson) .onnx → TensorRT FP16 engine
│   ├── benchmark.py            # ukur FPS model
│   ├── test_camera.py          # cek kamera
│   ├── fake_gc_receiver.py     # pengganti GameController untuk tes kirim gol
│   └── make_demo_video.py      # video sintetis untuk tes tanpa kamera
├── systemd/goal-detector.service
└── data/events/            # foto setiap gol, satu folder per start
```

Dependensi hanya **python3, numpy, OpenCV, dan TensorRT**, yang sudah ada di JetPack 4.6.x.
Tidak perlu `pip install` dan tidak perlu internet di Jetson.

## 2. Langkah deploy

### a. Siapkan model (opsional, hanya kalau ingin mengganti model bawaan; di laptop / Google Colab)

```bash
bash tools/export_yolov5_onnx.sh                  # YOLOv5n COCO (bola = kelas 32 "sports ball")
bash tools/export_yolov5_onnx.sh best.pt 640      # atau model YOLOv5 hasil training sendiri
```

Hasilnya `yolov5n.onnx` (opset 12, input 640×640, cocok untuk TensorRT 8.2). Salin ke `models/`.
Lalu ubah `model.onnx` dan `model.engine` di `config/config.json`, serta **Ball class ID** di GUI → Settings
(`32` untuk COCO, biasanya `0` untuk model sendiri).

### b. Pindahkan folder ke Jetson

```bash
scp -r goal-detector-v0.0.2 <user>@<ip-jetson>:~/
# atau lewat flashdisk
```

### c. Setup sekali

```bash
cd ~/goal-detector-v0.0.2
./install.sh
```

Skrip ini mengecek modul Python dan kamera, menambahkan user ke grup `video`, lalu
**membangun engine TensorRT** (10–25 menit di Nano). Engine harus dibuat di Jetson itu sendiri,
jangan disalin dari tempat lain.

> **Nano 2 GB:** build engine butuh swap. Kalau `install.sh` memperingatkan soal swap:
> ```bash
> sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
> echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
> ```

### d. Jalankan

```bash
./run.sh
```

Lalu buka **`http://<ip-jetson>:8080`** dari browser laptop. IP Jetson tercetak di log saat start.

### e. Kalibrasi zona gol (wajib, sekali per posisi kamera)

GUI → **Calibrate** → *Start marking*. Klik 4 sudut area lantai **di belakang garis gawang**:
1. pangkal tiang kiri → 2. pangkal tiang kanan → 3. sudut belakang kanan → 4. sudut belakang kiri.
Lalu tekan *Save zone*. Zona tersimpan di `config/calibration.json`.

### f. Jalan otomatis saat boot (opsional)

```bash
./install.sh --service          # memasang & menyalakan systemd service
sudo systemctl status goal-detector
journalctl -u goal-detector -f  # lihat log
```

## 3. Tes tanpa kamera / tanpa model

```bash
python3 tools/make_demo_video.py                     # membuat data/demo.avi
./run.sh --source data/demo.avi --backend mock       # detektor warna sederhana, tanpa model
```

Kalibrasi di area lantai di belakang garis gawang pada video. Tiap ~6 detik akan terdeteksi satu gol.

## 4. Tes kirim gol ke GameController

Format kirim sama dengan `GoalFootageReceiver` di GameController hasil modifikasi Anda
(TCP port 3737: team_id, seq, timestamp, 5 frame JPEG).

- **Tanpa GameController:** jalankan `python3 tools/fake_gc_receiver.py` di laptop, lalu di GUI →
  Settings → GameController isi IP laptop, centang *Send goals to GameController*, dan Save.
- **Dengan GameController asli:** isi IP PC GameController, lalu pilih tim yang mencetak gol di gawang ini.
- Tombol *Test connection* hanya membuka koneksi TCP tanpa mengirim gol, jadi aman dipakai saat pertandingan.

## 5. Hemat daya

| Langkah | Perintah |
|---|---|
| Matikan desktop (GUI tetap bisa dibuka dari browser laptop) | `sudo systemctl set-default multi-user.target` lalu reboot |
| Mode daya 5 W (lebih hemat, FPS turun) | `sudo nvpmodel -m 1` |
| Mode daya 10 W / MAXN (FPS maksimal) | `sudo nvpmodel -m 0 && sudo jetson_clocks` |
| Video di GUI | tombol *Pause video*; video juga berhenti otomatis saat tab browser disembunyikan |

Remote desktop tidak wajib. Membuka GUI langsung dari browser laptop jauh lebih ringan untuk Jetson.

## 6. Yang perlu diamati selama uji (bahan untuk v0.1)

Semua angka ini tampil di GUI (tab **Status** dan baris di bawah video):

- **Detection FPS & Inference ms.** Apakah cukup cepat untuk bola yang ditendang? (target ≥ 20 fps)
- **Suhu CPU/GPU & memori.** Apakah ada throttling setelah 10–20 menit?
- **Ball confidence.** Pada jarak berapa bola mulai tidak terdeteksi? 
- **False positive / false negative.** Catat kasus gol terlewat atau gol palsu (robot, kaki, kiper menutupi bola).
- **Latency.** Waktu dari bola masuk sampai GameController menerima gol.
- **Posisi kamera.** Sudut mana yang paling jelas memperlihatkan garis gawang?

Setiap gol tersimpan sebagai `data/events/<tanggal_jam start>/<jam gol>.jpg` dan bisa dilihat di tab **Events**.

## 7. Pengaturan utama (`config/config.json`)

| Kunci | Arti |
|---|---|
| `camera.source` | `0` = /dev/video0, atau path video / URL RTSP |
| `model.backend` | `auto` (TensorRT → OpenCV CPU, butuh OpenCV 4), `tensorrt`, `opencv`, `mock` |
| `model.ball_class_id` | 32 untuk COCO, 0 untuk kebanyakan model RoboCup custom |
| `model.output_format` | `auto` mengenali YOLOv5 / YOLOv8 / output NMS sendiri |
| `goal.method` | `full` (seluruh kotak bola di zona), `center` (titik bawah bola), `overlap` (sebagian) |
| `goal.confirm_frames` | jumlah frame berturut-turut bola di zona sebelum gol dihitung |
| `goal.release_frames` | jumlah frame bola harus TERLIHAT di luar zona sebelum gol berikutnya bisa dihitung |
| `goal.absent_release_s` | atau: sekian detik bola tidak terlihat di zona (misalnya sudah diambil) |
| `gc.enabled / host / port / team_id` | pengiriman ke GameController |
| `gc.bind` | jaringan asal pengiriman: kosong = otomatis, `eth0`, `wlan0`, atau IP alat ini |
| `web.port / stream_fps` | port GUI dan FPS video di browser |

Pengaturan bertanda *restart* di GUI (kamera, backend, port) baru berlaku setelah *Restart service*.

## 8. Troubleshooting

| Gejala | Solusi |
|---|---|
| `Illegal instruction (core dumped)` | jalankan lewat `./run.sh`, yang sudah mengatur `OPENBLAS_CORETYPE=ARMV8` |
| GUI memperingatkan "Running the ONNX model on the CPU" | engine belum ada atau gagal dibuat → `./tools/build_engine.sh` |
| "could not load engine" | engine dibuat di device/TensorRT lain → hapus file `.engine`, build ulang |
| Build engine terhenti / killed | swap kurang (lihat bagian 2c) |
| "Camera not connected" | cek `ls /dev/video*`, lalu `python3 tools/test_camera.py` |
| Port 8080 dipakai | ubah `web.port` di `config/config.json` |

## 9. Batasan v0.0.1

- Deteksi sekitar 12 fps, jadi bola yang sangat cepat bisa terlewat (gol butuh 3 frame berturut-turut).
- Bola yang tertutup lebih dari 10 detik lalu muncul di tempat lain di dalam zona dihitung sebagai gol baru.
- Logika gol berbasis zona pada gambar 2D, bukan posisi 3D bola terhadap garis gawang.
- Belum ada autentikasi di GUI maupun di pengiriman ke GameController. Gunakan hanya di jaringan lapangan.
- Belum membaca status pertandingan dari GameController (PLAYING/READY). Gunakan tombol Start/Stop monitoring.
- Satu kamera per alat.

## Update of 2027-01-01

- **One ball.** Only the box with the highest confidence is the ball, if its confidence was at least `goal.ball_conf`
  (0.6) and on average at least `goal.ball_look` (20%) of it is white or orange. Everything else is shown as "other" in orange and
  can't score. Feet, hands and legs are refused this way; a shoe with white parts is not. A second real ball that is
  seen better hides the first one.
- **Recorded or not.** `goal_link.py` writes the GameController's answer next to the data of the goal (`data/events/.goals/NNNN/gc.json`).
  `data/goals.csv` gets one line per goal: number, date, time, recorded (yes/no), reason, confidence, photo, device.
- **Evidence.** One photo per goal, for example `data/events/2027-01-01_22-16-05/22-17-31.jpg`: a folder for each start of the
  detector (date and time of the start) and the time of the goal as name. 640x360, about 40 KB, date and time at the top left. It is the
  first picture with the whole ball behind the line. The newest `events.keep` (1000) goals keep their photo, about 40 MB.
