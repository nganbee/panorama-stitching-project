# Panorama Stitching Project (CUDA)

Đồ án song song hoá và tối ưu pipeline ghép ảnh panorama 6 giai đoạn (**S1–S6**) bằng CUDA trên GPU.

## Các version đã hoàn thiện (V0–V7)

| Version | Tối ưu chính | Source chính | Notebook kiểm chứng |
|---|---|---|---|
| **V0** | CPU tuần tự (C++17), chuẩn correctness & baseline | `src/integration/v0_pipeline.cpp`, `src/stage_implementations/v0_*.cpp` | `test_v0.ipynb` |
| **V1** | Basic CUDA toàn bộ S1–S6 trên GPU | `src/cuda/cuda_pipeline.cu`, `src/stage_implementations/v1_*.cu` | `test_v1.ipynb` |
| **V2** | S4 shared-memory descriptor tiling | `src/cuda/v2_pipeline.cu`, `src/stage_implementations/v2_stage4.cu` | `test_v2.ipynb` |
| **V3** | S6 nén stack đơn điệu (compressed monotonic-stack) cho crop | `src/cuda/v3_pipeline.cu`, `src/stage_implementations/v3_stage6.cu` | `test_v3.ipynb` |
| **V4** | S6 tối ưu `warp_blend` (`uchar4` + `__ldg`, FP32 bilinear/feather, block 32×8) | `src/cuda/v4_pipeline.cu`, `src/stage_implementations/v4_stage6.cu` | `test_v4_1.ipynb` |
| **V5** | GPU Data Residency (giữ buffer trung gian trên GPU, giảm H2D/D2H) | `src/cuda/v5_pipeline.cu`, `src/stage_implementations/v5_stage4.cu`, `src/stage_implementations/v5_stage6.cu` | `test_v5.ipynb` |
| **V6** | S6 phân loại tile 32×8 trên GPU, bỏ phép chiếu ngược ở tile ngoài ảnh B (kế thừa V5) | `src/cuda/v6_pipeline.cu`, `src/stage_implementations/v6_stage6.cu` | `test_v6.ipynb` |
| **V7** | S5 RANSAC một warp / hypothesis (`__ballot_sync` + `__popc`, warp argmax/compaction, kế thừa V6) | `src/cuda/v7_pipeline.cu`, `src/stage_implementations/v7_stage5.cu` | `test_v7.ipynb` |

- **Notebook tổng hợp toàn bộ V0–V7** (benchmark xen kẽ cùng process, parity 12/12 case và Nsight Systems profiling): `test_v0_v7_summary.ipynb`.

## Kết quả tổng hợp V0–V7 (Tesla T4, 12/12 case PASS)

Thời gian **End-to-End (E2E)** tính bằng trung bình nhân (geometric mean) trên đủ 12 cặp ảnh (4 scene × 3 độ phân giải: 720p, 1080p, 4K; mỗi ca 1 warm-up + 5 lượt đo):

| Version | Thay đổi | 720p (ms) | 1080p (ms) | 4K (ms) | E2E toàn bộ (ms) | Speedup V0/Vn | Speedup V(n−1)/Vn |
|---|---|---:|---:|---:|---:|---:|---:|
| **V0** | CPU tuần tự | 958.5 | 2031.6 | 6393.8 | 2317.8 | 1.00× | — |
| **V1** | CUDA cơ bản cho S1–S6 | 51.9 | 100.6 | 378.3 | 125.5 | 18.47× | 18.47× |
| **V2** | S4 descriptor tiling | 51.7 | 97.8 | 377.9 | 124.1 | 18.68× | 1.011× |
| **V3** | S6 nén stack crop | 45.6 | 89.8 | 358.0 | 113.6 | 20.41× | 1.093× |
| **V4** | S6 tối ưu `warp_blend` | 43.6 | 82.2 | 339.4 | 106.7 | 21.72× | 1.064× |
| **V5** | GPU data residency | 20.4 | 33.5 | 96.9 | 40.5 | 57.28× | 2.638× |
| **V6** | S6 bỏ chiếu ngược theo tile | 19.3 | 32.1 | 89.0 | 38.0 | 60.98× | 1.064× |
| **V7** | S5 chấm RANSAC theo warp | **18.4** | **31.1** | **83.2** | **36.2** | **63.97×** | **1.049×** |

- Speedup cuối cùng **V0 → V7** theo độ phân giải: **52.14× (720p)**, **65.36× (1080p)**, **76.81× (4K)**.

## Cấu trúc thư mục

- `src/core_headers/`: tham số chung (`common.h`), interface từng stage (`v*_stages.h`), registry (`versions.h`), JSON I/O (`report_io.h`).
- `src/stage_implementations/`: cài đặt S1–S6 cho từng version (`v0_*` → `v7_stage5.cu`).
- `src/cuda/`: điều phối pipeline CUDA (`cuda_pipeline.cu`, `v2_pipeline.cu` → `v7_pipeline.cu`).
- `src/integration/`: CLI entrypoint (`main.cpp`) và `v0_pipeline.cpp`.
- `src/tools/`: unit/parity test, benchmark và profiler theo từng version (`v2/` → `v7/`) và pipeline tổng hợp (`summary/`).
- `dataset/`: 12 cặp ảnh (4 scene `location1`, `location2`, `location3`, `challenge` × 3 độ phân giải `720p`, `1080p`, `4K`).
- `docs/`: `PLAN.md` và tài liệu thiết kế từng version (`docs/pipeline/`).

## Build & chạy nhanh (Linux / Google Colab GPU)

```bash
mkdir -p build out
nvcc -O2 -std=c++17 --fmad=false \
  -DPANORAMA_WITH_CUDA -DPANORAMA_WITH_V2 -DPANORAMA_WITH_V3 -DPANORAMA_WITH_V4 -DPANORAMA_WITH_V5 -DPANORAMA_WITH_V6 -DPANORAMA_WITH_V7 \
  -Isrc/core_headers -Isrc/libraries \
  src/integration/main.cpp src/integration/v0_pipeline.cpp \
  src/stage_implementations/v0_stage12.cpp src/stage_implementations/v0_stage34.cpp \
  src/stage_implementations/v0_stage5.cpp src/stage_implementations/v0_stage6.cpp \
  src/stage_implementations/v1_stage12.cu src/stage_implementations/v1_stage34.cu \
  src/stage_implementations/v1_stage5.cu src/stage_implementations/v1_stage6.cu \
  src/stage_implementations/v2_stage4.cu src/stage_implementations/v3_stage6.cu \
  src/stage_implementations/v4_stage6.cu src/stage_implementations/v5_stage4.cu \
  src/stage_implementations/v5_stage6.cu src/stage_implementations/v6_stage6.cu src/stage_implementations/v7_stage5.cu \
  src/cuda/cuda_pipeline.cu src/cuda/v2_pipeline.cu src/cuda/v3_pipeline.cu \
  src/cuda/v4_pipeline.cu src/cuda/v5_pipeline.cu src/cuda/v6_pipeline.cu src/cuda/v7_pipeline.cu \
  src/libraries/stb_impl.cpp -o build/stitch
```

```bash
./build/stitch --list-versions
./build/stitch --selftest --version 6
./build/stitch --selftest --version 7
./build/stitch dataset/location1/small_720p/1.jpg dataset/location1/small_720p/2.jpg out/pano.png --version 7 --runs 5 --json out/report.json
```

Để chạy đầy đủ parity tests, Compute Sanitizer, benchmark 12 cặp ảnh và Nsight Systems profiling:
- Từng version riêng: mở `test_v0.ipynb` → `test_v7.ipynb` trên Colab GPU và chọn **Run all**.
- Tổng hợp toàn bộ V0–V7: mở `test_v0_v7_summary.ipynb` trên Colab/Kaggle GPU và chọn **Run all**.
