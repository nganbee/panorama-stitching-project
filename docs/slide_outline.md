# Outline Slide & Video — Panorama Stitching (CUDA)

> **Cấu trúc 4 phần khớp Video (20–30 phút):**
> 1. **Problem overview & approach (4–6 phút):** Slide 1–6 *(Bài toán, Dataset, Kiến trúc S1–S6, Lộ trình tiến hóa V0–V7 theo bottleneck)*
> 2. **Live demonstration (6–9 phút):** Slide 7 *(Demo CLI + Notebook Colab)*
> 3. **Performance results & analysis (6–9 phút):** Slide 8–14 *(Số liệu V0–V7, Phân tích 3 chặng, Breakdown V7 & Scaling, Gallery & Failure case)*
> 4. **Key optimizations & lessons learned (4–6 phút):** Slide 15–17 *(Nguyên lý cốt lõi, Bài học thực chiến, Hướng phát triển)*

## Bảng phân công (14 Slides)

| Thành viên | Slide phụ trách | Nhiệm vụ chính |
|---|---|---|
| **Thịnh** | Slide 1, 2, 3 & Slide 9 | Mở đầu, bài toán, kiến trúc `S1–S6`, phân tích `V0 → V1 → V4` & chốt layout slide chung |
| **Khánh** | Slide 4, 5, 6 & Slide 11, 12 | Phương pháp & tham số, quy trình đo/parity, lộ trình `V0 → V7`, phân tích `V5 → V7` & Parity/Gallery |
| **Ngân** | Slide 7 & Slide 8 | Live Demo (CLI + Notebook tổng hợp `test_v0_v7_summary.ipynb`) & bảng kết quả tổng thể `V0–V7` |
| **Thụ** | Slide 10 & Slide 13, 14 | Phân tích `V4 → V5` (Data Residency), tổng kết kỹ thuật tối ưu & bài học rút ra *(hỗ trợ demo CLI nếu cần)* |

---

## PHẦN 1 · PROBLEM OVERVIEW & APPROACH (4–6 phút)

### Slide 1 — Trang bìa & Thông tin thành viên *(Thịnh · 0.5p)*
- Đề tài: **Song song hóa & Tối ưu Pipeline Ghép ảnh Panorama bằng CUDA (`V0–V7`)**
- Môn học: CSC14120 — Lập trình song song · Nhóm 08
- Bảng thành viên (Họ tên, MSSV) & phân công theo Stage (`S1–S6`) / Version (`V0–V7`)
- *[Hình: Logo FIT@HCMUS + ảnh panorama minh họa]*

### Slide 2 — Tổng quan bài toán & Dataset *(Thịnh · 1p)*
- **Bài toán:** Ghép 2 ảnh RGB (`A`, `B`) chụp xoay tại chỗ (overlap 30–50%) thành 1 panorama cắt viền sạch
- **Dataset tự chụp (12 cặp ảnh):**
  - 4 cảnh: `location1`, `location2`, `location3` (chuẩn) + `challenge` (ca khó)
  - 3 độ phân giải: `720p` (1280×720), `1080p` (1920×1080), `4K` (3840×2160)
- *[Hình: Cặp input 1.jpg / 2.jpg minh họa overlap + bảng dataset]*

### Slide 3 — Kiến trúc Pipeline 6 giai đoạn (`S1–S6`) *(Thịnh · 1p)*
- **Độc lập từng ảnh (`S1–S3` cho A & B):**
  - `S1` Preprocessing: RGB → Grayscale + Separable Gaussian Blur
  - `S2` Keypoint Detection: Sobel + Harris + NMS 5×5 + Top-K
  - `S3` Description: Descriptor nhị phân BRIEF 256-bit
- **Kết hợp hai ảnh (`S4–S6`):**
  - `S4` Matching: Hamming + Lowe's ratio test + 2-way cross-check
  - `S5` Homography: RANSAC 2.000 vòng (4-pt DLT) + refinement
  - `S6` Warp, Blend & Crop: Inverse warp + Bilinear + Feather blending + Largest valid rectangle crop
- *[Hình: Sơ đồ luồng 6 stage tách nhánh A/B và nhánh ghép chung]*

### Slide 4 — Lựa chọn thuật toán & Tham số cố định *(Khánh · 0.8p)*
- **Lý do chọn thuật toán thân thiện GPU:**
  - Gaussian tách 2 lượt (`r=4`): giảm $k^2 \to 2k$ phép tính/pixel
  - Harris + Top-K (`K=3000`): giới hạn kích thước bài toán cho `S3–S4`
  - BRIEF 256-bit (`uint64_t[4]`): tính Hamming nhanh bằng `XOR` + popcount
  - RANSAC: các giả thuyết độc lập, dễ song song hóa
- **Tham số cố định ở mọi version (`common.h`):** `kGaussSigma=1.4`, `kHarrisK=0.04`, `kTopK=3000`, `kRatio=0.8`, `kRansacIters=2000`, `kRansacThresh=3.0 px`

### Slide 5 — Quy trình đo, Profiling & Tiêu chí kiểm chứng *(Khánh · 0.8p)*
- **Thiết lập đo:** GPU NVIDIA Tesla T4; 1 warm-up + 5 timed runs; tổng hợp 12 case bằng Geometric Mean; loại trừ Disk I/O
- **Vòng lặp cải tiến:** Timing & Nsight Systems → Chốt bottleneck → Đổi **1 ý tối ưu chính** → Parity check với `V0` → Đo lại Speedup
- **Tiêu chí Parity:** Khớp keypoints/matches/inliers; sai số chiếu `H` ≤ `1e-3 px`; crop khớp tuyệt đối; sai lệch RGB ≤ 1 mức

### Slide 6 — Lộ trình tiến hóa `V0 → V7` theo Bottleneck *(Khánh · 1.5p)*
*(Slide xương sống giải thích **tại sao chọn từng cải tiến tiếp theo** — chưa đi sâu bảng số)*
- **`V0` (CPU) → `V1` (Basic CUDA):** Baseline CPU quá chậm → đưa toàn bộ `S1–S6` lên GPU (1 thread/pixel, keypoint, query, hypothesis)
- **`V1` → `V2` (`S4` Shared-memory tiling):** Do thấy `V0` chậm chủ yếu ở `S4` và `S6` nên nhóm chọn thử tối ưu `S4` trước (tránh đọc lặp descriptor đích từ global memory) → tile 128 descriptor (4 KB) vào shared memory (`nearest_tiled_kernel`)
- **`V2` → `V3` (`S6` Nén stack crop):** `S6` chiếm tỷ trọng lớn → gộp cột + chiều cao vào 1 phần tử stack (`find_crop_rows_compressed_stack_kernel`)
- **`V3` → `V4` (`S6` `warp_blend`):** Nsight `V3` cho thấy `warp_blend` chiếm tới ~73% kernel ở 4K → đóng gói `uchar4` + `__ldg`, bilinear/feather FP32, block `32×8`
- **`V4` → `V5` (GPU Data Residency):** Nsight `V4` lộ `memcpy` H2D/D2H chiếm phần lớn E2E → giữ toàn bộ buffer trung gian trên GPU
- **`V5` → `V6` (`S6` Tile rejection):** Nsight `V5` thấy `warp_blend` vẫn chiếm **44.1% kernel** ở 4K → phân loại tile `32×8`, bỏ chiếu ngược ở tile ngoài ảnh `B`
- **`V6` → `V7` (`S5` Warp RANSAC):** `S5` thành bottleneck kernel kế tiếp (~**25.2% kernel** ở 4K) → dùng 1 warp/hypothesis (`__ballot_sync` + `__popc`) giữ kết quả bit-exact
- *[Hình: Sơ đồ mũi tên `V0 → V1 → ... → V7` gắn nhãn ngắn "Bottleneck → Giải pháp"]*

---

## PHẦN 2 · LIVE DEMONSTRATION (6–9 phút)

### Slide 7 — Kịch bản Live Demo *(Ngân · 6–9p)*

---

## PHẦN 3 · PERFORMANCE RESULTS & ANALYSIS (6–9 phút)

### Slide 8 — Kết quả tổng thể `V0 → V7` (Tesla T4 · 12/12 PASS) *(Ngân · 1.2p)*
- **Bảng GeoMean E2E (ms) & Speedup (`README.md`):**

- *[Hình: Bảng số liệu + Biểu đồ Speedup `V0–V7` theo 3 độ phân giải]*

### Slide 9 — Phân tích Chặng 1: `V0 → V1 → V4` (Tối ưu Kernel sơ khởi) *(Thịnh · 1.2p)*
- **`V0 → V1` (18.47×):** Song song hóa toàn `S1–S6` rút 4K từ `6.39s → 378.3 ms`, nhưng lộ chi phí copy `H2D/D2H` và `S6`
- **Vì sao `V2` chỉ tăng `1.011×` E2E?** `S4` nhanh hơn nhờ shared memory, nhưng theo Amdahl's Law phần `S4` đã nhỏ so với `S6` và `H2D/D2H`
- **`V3` (`1.093×`) & `V4` (`1.064×`):** `V3` giảm `crop_scan` (`~5.1–5.4×`) và `S6` (`1.612×`); `V4` rút ngắn `warp_blend` (vốn chiếm `73.08%` kernel ở `location1_4k` V3), nhưng làm lộ rõ `memcpy` là nút thắt lớn nhất
- *[Hình: Biểu đồ so `S4` (`V1→V2`), `S6` (`V2→V4`) và tỷ trọng `H2D/D2H` ở `V4`]*

### Slide 10 — Phân tích Chặng 2: `V4 → V5` (Bước nhảy Data Residency · `2.638×`) *(Thụ · 1.2p)*
- **Tác động trực tiếp lên băng thông PCIe (`test_v5.ipynb`):**
  - `H2D` bytes giảm **~7.35×** (4K: `~365.3 MB → 49.8 MB`)
  - `D2H` bytes giảm **~4.5–4.8×** (4K: `~258–260 MB → 51–60 MB`)
  - Thời gian copy giảm **~5.3–5.9×**, kéo E2E toàn bộ từ **106.7 → 40.5 ms** (4K: `339.4 → 96.9 ms`)
- **Dịch chuyển bottleneck (Nsight `V5` ở `location1_4k`):** `warp_blend_v5_kernel` (**44.1%** kernel) và `S5` RANSAC (**25.2%** kernel: `refine_best` 13.3%, `generate_samples` 8.1%, `score_hypotheses` 3.8%)
- *[Hình: Biểu đồ `H2D/D2H` MB `V4 vs V5` + Nsight kernel summary `V5`]*

### Slide 11 — Phân tích Chặng 3: `V5 → V6 → V7` (Tối ưu Kernel trọng tâm) *(Khánh · 1p)*
- **`V5 → V6` (`1.064×`, 4K: `96.9 → 89.0 ms`):** `classify_warp_tiles_kernel` loại sớm tile ngoài ảnh `B`; hiệu quả tỷ lệ thuận với phần canvas trống ngoài `B`
- **`V6 → V7` (`1.049×`, 4K: `89.0 → 83.2 ms`):** Chuyển `S5` từ 2.000 threads lên 64.000 threads (1 warp/hypothesis); tăng occupancy mà vẫn giữ cộng sai số đúng thứ tự bit
- *[Hình: Minh họa tile `32×8` (`V6`) + 1 warp/hypothesis (`V7`) + so sánh riêng `S6` và `S5`]*

### Slide 12 — Kiểm chứng Parity & Results Gallery *(Khánh · 0.8p)*
- **Parity:** **12/12 case PASS** so với `V0` (khớp keypoints/matches/inliers, kích thước crop tuyệt đối, max RGB diff ≤ 1)
- **Gallery 3 cảnh chuẩn:** Hiển thị ảnh ghép panorama thực tế của `location1`, `location2`, `location3` (kèm số matches/inliers & kích thước output)
- *[Hình: Ảnh panorama `location1`, `location2`, `location3`]*

---

## PHẦN 4 · KEY OPTIMIZATIONS & LESSONS LEARNED (4–6 phút)

### Slide 13 — Tổng kết các kỹ thuật tối ưu cốt lõi *(Thụ · 1.5p)*
- **System / Dataflow (`V5`):** GPU Data Residency loại bỏ copy trung gian qua PCIe → cú nhảy **2.638×**
- **Memory & Work Efficiency (`V2, V3, V4, V6`):** Shared-memory tiling (`V2`), nén stack (`V3`), `uchar4` + `__ldg` + FP32 (`V4`), tile early rejection (`V6`)
- **Warp-level & Determinism (`V7`):** `__ballot_sync` + `__popc` + `__shfl_*_sync` tăng occupancy nhưng vẫn giữ thứ tự cộng bit-exact
- *[Hình: Bảng tóm tắt 3 trụ cột ↔ Version ↔ Tác động E2E]*

### Slide 14 — Bài học rút ra (Lessons Learned) *(Thụ · 1.5p)*
- **Profile dẫn đường, không đoán mò:** `PLAN.md` ban đầu dự kiến Texture cache (`V3`) / Blur tiling (`V4`), nhưng số liệu Nsight thực tế giúp đổi hướng đúng sang `crop stack` (`V3`) & `warp_blend` (`V4`)
- **Nhìn E2E theo Amdahl's Law:** Tối ưu cục bộ (`V2` ở `S4`) chỉ tăng E2E `1.011×` khi `H2D/D2H` và `S6` còn chi phối
- **Kỷ luật Benchmark & Parity:** Tách warm-up, lặp ≥ 5 lượt xen kẽ trên cùng GPU, giữ tham số/seed cố định và test parity sau từng thay đổi

---
