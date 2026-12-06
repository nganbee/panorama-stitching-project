# Ghép ảnh Panorama với CUDA — Đồ án cuối kỳ CSC14120 (Nhóm 08)

Đồ án song song hóa và tối ưu hóa pipeline ghép ảnh panorama 6 giai đoạn (**S1–S6**) bằng CUDA trên GPU NVIDIA, phát triển từ phiên bản tuần tự trên CPU (**V0**) đến phiên bản tối ưu trên GPU (**V7**).

- **Môn học:** CSC14120 — Lập trình song song (FIT@HCMUS)
- **Nhóm thực hiện (Nhóm 08):** Nguyễn Duy Khánh (23120051), Trần Kim Ngân (23120060), Đỗ Quốc Thịnh (23120089), Vũ Duy Thụ (23120093)
- **Video trình bày:** [YouTube](https://youtu.be/yKBPaM9GKcs)
- **Báo cáo Notebook:** [`Group08_Finalterm.ipynb`](Group08_Finalterm.ipynb)
- **Dataset:** [Google Drive](https://drive.google.com/file/d/1U8YsthezBj-pAJBeNSGpoXhrFheX2KGa/view?usp=sharing)

---

## 1. Hướng dẫn cài đặt (Setup Instructions)

### Phụ thuộc & Công cụ
- **Hệ điều hành:** Linux (Ubuntu 20.04/22.04 hoặc Google Colab GPU runtime).
- **CUDA Toolkit:** CUDA 11.8+ / 12.x (`nvcc` hỗ trợ chuẩn C++17).
- **Trình biên dịch C++:** `g++` hỗ trợ C++17 (GCC 9 trở lên).
- **Công cụ profiling (tùy chọn, dùng khi tái lập báo cáo):**
  - NVIDIA Nsight Systems (`nsys`) — đo chi tiết kernel, memcpy và CUDA API trên GPU.
  - GNU `gprof` — đo profile hàm CPU cho phiên bản V0.
- **Python (tùy chọn, dùng để chạy notebook báo cáo):** Python 3.10+ cùng các thư viện `numpy`, `pandas`, `matplotlib`, `Pillow`, `ipython`.

### Thư viện sử dụng
- **Tích hợp sẵn trong repo (không cần cài đặt thêm):**
  - `stb_image.h` & `stb_image_write.h` (`src/libraries/`) — đọc ảnh và xuất ảnh PNG/JPEG.
- **Thư viện chuẩn:** C++17 STL và CUDA Runtime API (`cuda_runtime.h`). Không yêu cầu OpenCV hay thư viện GPU bên thứ ba.

### Tải mã nguồn
```bash
git clone --branch main https://github.com/nganbee/panorama-stitching-project.git
cd panorama-stitching-project
```

---

## 2. Yêu cầu phần cứng (Hardware Requirements)

- **GPU:** GPU NVIDIA hỗ trợ CUDA có Compute Capability $\ge 7.0$ (đã kiểm thử và benchmark trên **NVIDIA Tesla T4**, kiến trúc Turing `sm_75`, driver `580.82.07` trên Google Colab).
- **Bộ nhớ GPU (VRAM):** Tối thiểu **4 GB** (khuyến nghị **$\ge 8$ GB** cho cặp ảnh 4K; Tesla T4 có **15 GB** VRAM).
- **RAM hệ thống:** Tối thiểu **8 GB** (khuyến nghị **12 GB+** khi chạy bộ ảnh 4K và toàn bộ benchmark).
- **Dung lượng ổ đĩa:** ~500 MB cho mã nguồn, bộ dữ liệu, file thực thi và kết quả ảnh/profile.

---

## 3. Lệnh biên dịch

Tạo thư mục lưu file biên dịch và kết quả:
```bash
mkdir -p build out
```

### Biên dịch đầy đủ V0–V7 (CUDA)
Biên dịch file thực thi `build/stitch` tích hợp toàn bộ các phiên bản từ `V0` đến `V7`:
```bash
nvcc -O2 -std=c++17 --fmad=false \
  -DPANORAMA_WITH_CUDA -DPANORAMA_WITH_V2 -DPANORAMA_WITH_V3 \
  -DPANORAMA_WITH_V4 -DPANORAMA_WITH_V5 -DPANORAMA_WITH_V6 -DPANORAMA_WITH_V7 \
  -I. -Isrc/core_headers -Isrc/libraries \
  src/integration/main.cpp \
  src/integration/v0_pipeline.cpp \
  src/stage_implementations/v0_stage12.cpp \
  src/stage_implementations/v0_stage34.cpp \
  src/stage_implementations/v0_stage5.cpp \
  src/stage_implementations/v0_stage6.cpp \
  src/stage_implementations/v1_stage12.cu \
  src/stage_implementations/v1_stage34.cu \
  src/stage_implementations/v1_stage5.cu \
  src/stage_implementations/v1_stage6.cu \
  src/stage_implementations/v2_stage4.cu \
  src/stage_implementations/v3_stage6.cu \
  src/stage_implementations/v4_stage6.cu \
  src/stage_implementations/v5_stage4.cu \
  src/stage_implementations/v5_stage6.cu \
  src/stage_implementations/v6_stage6.cu \
  src/stage_implementations/v7_stage5.cu \
  src/cuda/cuda_pipeline.cu \
  src/cuda/v2_pipeline.cu \
  src/cuda/v3_pipeline.cu \
  src/cuda/v4_pipeline.cu \
  src/cuda/v5_pipeline.cu \
  src/cuda/v6_pipeline.cu \
  src/cuda/v7_pipeline.cu \
  src/libraries/stb_impl.cpp \
  -o build/stitch
```

### Biên dịch chỉ CPU (chỉ V0)
Trong trường hợp máy không có GPU/CUDA Toolkit:
```bash
g++ -O2 -std=c++17 -ffp-contract=off \
  -I. -Isrc/core_headers -Isrc/libraries \
  src/integration/main.cpp \
  src/integration/v0_pipeline.cpp \
  src/stage_implementations/v0_stage12.cpp \
  src/stage_implementations/v0_stage34.cpp \
  src/stage_implementations/v0_stage5.cpp \
  src/stage_implementations/v0_stage6.cpp \
  src/libraries/stb_impl.cpp \
  -o build/stitch_cpu
```

---

## 4. Hướng dẫn chạy & Lệnh mẫu

### Cú pháp dòng lệnh
```text
./build/stitch <ảnh_trái> <ảnh_phải> <ảnh_đầu_ra> --version N [--runs N] [--debug-prefix PREFIX] [--json FILE]
./build/stitch --list-versions | --dump-params | --help
./build/stitch --selftest --version N   (N = 1, 3, 4, 5, 6 hoặc 7)
```

### Các lệnh mẫu

1. **Liệt kê các phiên bản có sẵn và in bộ tham số pipeline:**
```bash
./build/stitch --list-versions
./build/stitch --dump-params
```

2. **Chạy tự kiểm chứng (self-test) cho các phiên bản CUDA:**
```bash
./build/stitch --selftest --version 1
./build/stitch --selftest --version 6
./build/stitch --selftest --version 7
```

3. **Ghép một cặp ảnh bằng V0 (CPU) hoặc V7 (CUDA tối ưu nhất):**
```bash
# Bản tuần tự CPU (V0)
./build/stitch dataset/location1/small_720p/1.jpg dataset/location1/small_720p/2.jpg out/pano_v0.png --version 0 --runs 5 --json out/report_v0.json

# Bản GPU tốt nhất (V7) trên 720p, 1080p và 4K
./build/stitch dataset/location1/small_720p/1.jpg dataset/location1/small_720p/2.jpg out/pano_v7_720p.png --version 7 --runs 5 --json out/report_v7_720p.json
./build/stitch dataset/location1/medium_1080p/1.jpg dataset/location1/medium_1080p/2.jpg out/pano_v7_1080p.png --version 7 --runs 5 --json out/report_v7_1080p.json
./build/stitch dataset/location1/large_4k/1.jpg dataset/location1/large_4k/2.jpg out/pano_v7_4k.png --version 7 --runs 5 --json out/report_v7_4k.json
```

4. **Xuất ảnh debug keypoint và match (tùy chọn):**
```bash
./build/stitch dataset/location1/small_720p/1.jpg dataset/location1/small_720p/2.jpg out/pano.png --version 7 --debug-prefix out/debug_loc1
```

5. **Chạy lại toàn bộ benchmark & báo cáo V0–V7 trên Google Colab:**
- Mở [`Group08_Finalterm.ipynb`](Group08_Finalterm.ipynb) trên Google Colab.
- Chọn **Runtime → Change runtime type → T4 GPU**.
- Chọn **Runtime → Run all** (tự động build, benchmark 12 ca trên V0–V7, kiểm chứng với V0, thu thập Nsight Systems và vẽ biểu đồ/gallery).

---

## 5. Kết quả đầu ra kỳ vọng

### Các file sinh ra sau mỗi lần chạy CLI
- **Ảnh panorama (`<ảnh_đầu_ra>`):** Ảnh RGB đã cắt viền đen ở định dạng `.png` hoặc `.jpg`.
- **File báo cáo JSON (`--json FILE`):** Ghi thời gian từng giai đoạn (`gray`, `blur`, `harris`, `nms_topk`, `describe`, `match`, `ransac`, `warp_blend`), `h2d`, `d2h`, `kernel_total`, `end_to_end`, số lượng keypoint (`nKpA`, `nKpB`), số match (`nMatches`), số inlier (`nInliers`) và ma trận homography `H`.
- **Ảnh debug (`--debug-prefix PREFIX`, tùy chọn):** Ảnh minh họa vị trí keypoint và các cặp ghép điểm.
- **Mã thoát (exit code):** `0` khi ghép thành công; khác `0` (`1` hoặc `2`) khi sai tham số, thiếu file ảnh hoặc ảnh không đủ đặc trưng/match để ước lượng homography (ví dụ ảnh màu phẳng).

### Bảng kết quả hiện có ở notebook (Tesla T4, 12/12 ca đạt kiểm chứng)
Thời gian **End-to-End (E2E)** tính theo trung bình nhân trên đủ 12 ca đo (4 cảnh × 3 độ phân giải: `720p`, `1080p`, `4K`; mỗi ca 1 warm-up + 5 lượt đo; đối chiếu với `V0` đạt sai số chiếu tối đa `0.00000 px` và sai lệch RGB tối đa $\le 1.0$):

| Phiên bản | Tối ưu chính | E2E 720p (ms) | E2E 1080p (ms) | E2E 4K (ms) | Speedup so với V0 (720p / 1080p / 4K) |
| --- | --- | ---: | ---: | ---: | --- |
| **V0** | CPU tuần tự (C++17) | 961.213 | 2137.321 | 6986.638 | 1.000× / 1.000× / 1.000× |
| **V1** | CUDA cơ bản (đưa S1–S6 lên GPU) | 58.916 | 108.041 | 410.801 | 16.315× / 19.783× / 17.007× |
| **V2** | S4 dùng shared memory tiling cho descriptor | 58.940 | 106.194 | 410.024 | 16.308× / 20.127× / 17.040× |
| **V3** | S6 nén stack đơn điệu khi tìm crop | 52.783 | 97.768 | 386.241 | 18.211× / 21.861× / 18.089× |
| **V4** | S6 `uchar4` + `__ldg` + FP32 warp/blend | 50.449 | 91.728 | 371.602 | 19.053× / 23.301× / 18.801× |
| **V5** | Giữ buffer trung gian trên GPU (giảm H2D/D2H) | 22.568 | 36.452 | 104.516 | 42.591× / 58.633× / 66.847× |
| **V6** | S6 phân loại tile (bỏ chiếu ngược ngoài ảnh B) | 21.784 | 34.903 | 95.860 | 44.125× / 61.236× / 72.884× |
| **V7** | S5 chấm điểm & tinh chỉnh RANSAC theo warp | **20.773** | **34.166** | **92.558** | **46.272× / 62.556× / 75.484×** |

- **Speedup E2E trung bình nhân toàn bộ (V0 → V7):** **60.230×** trên 12/12 ca chung.

---

## 6. Cấu trúc thư mục

- `src/core_headers/`: Tham số chung (`common.h`), giao diện từng stage (`v*_stages.h`), registry phiên bản (`versions.h`), xuất JSON (`report_io.h`).
- `src/stage_implementations/`: Cài đặt từng stage S1–S6 từ `v0_stage12.cpp`–`v0_stage6.cpp` đến `v7_stage5.cu`.
- `src/cuda/`: Điều phối pipeline CUDA (`cuda_pipeline.cu`, `v2_pipeline.cu`–`v7_pipeline.cu`).
- `src/integration/`: Điểm vào CLI (`main.cpp`) và pipeline tuần tự (`v0_pipeline.cpp`).
- `src/libraries/`: Thư viện đọc/ghi ảnh `stb_image` và `stb_image_write`.
- `src/tools/`: Trình benchmark tổng hợp (`summary/benchmark_all.cpp`), workflow notebook (`summary/workflow.py`) và các bài kiểm thử.
- `dataset/`: 12 cặp ảnh (4 cảnh `location1`, `location2`, `location3`, `challenge` × 3 độ phân giải `small_720p`, `medium_1080p`, `large_4k`).
- `Group08_Finalterm.ipynb`: Notebook báo cáo cuối kỳ có sẵn toàn bộ output, chạy được trên Colab.
