# V6 — S6 warp/blend theo tile

V6 dùng S1–S5 của V5, bao gồm matcher dùng shared-memory tiling. `src/stage_implementations/v6_stage6.cu` cài đặt S6 riêng với buffer ảnh và kết quả RANSAC trên GPU. Profiling location1/4K trong `test_v5.ipynb` ghi warp/blend chiếm 44,1% tổng thời gian kernel V5.

## Triển khai

Kernel phân loại xét khoảng giá trị của ba biểu thức tuyến tính trong phép chiếu ngược cho từng tile 32×8. Cận được làm tròn ra ngoài và dùng cùng dung sai lấy mẫu của S6. Nếu mẫu số có thể đổi dấu hoặc cận vẫn có thể lấy mẫu được, tile chạy xử lý pixel như bình thường.

Warp/blend đọc một cờ cho mỗi tile. Tile ngoài B copy A hoặc ghi đen và cập nhật mask. Tile còn lại dùng inverse warp, bilinear và feather blend. Crop GPU dùng bộ quét stack nén của V3.

## Kiểm chứng và đo

```bash
bash src/tools/v6/build.sh
build/test_v6_pipeline
build/stitch_v6 --selftest --version 6
```

Test S6 so canvas, valid mask, crop và RGB giữa chế độ có phân loại tile và chế độ chạy đủ pixel với cùng homography. Verifier ảnh thật kiểm tra thêm parity đầu ra pipeline với V5 và dung sai với V0. Hai pipeline cùng thất bại có trạng thái riêng.

`test_v6.ipynb` chạy 12 ca. V5/V6 đo xen kẽ trong cùng process với một warm-up và năm mẫu mỗi bản. Bảng báo S6 và end-to-end cho mỗi ca và theo độ phân giải. Dùng Nsight để đọc riêng thời gian `classify_warp_tiles_kernel` và `warp_blend_v6_kernel`. Kết quả hiệu năng S6 được lấy từ lượt chạy mới của notebook.
