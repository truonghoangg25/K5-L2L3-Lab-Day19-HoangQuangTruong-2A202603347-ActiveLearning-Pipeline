# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` pretrained COCO, SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. Các vòng huấn luyện trên RTX 3050 Laptop trong Ubuntu WSL, dùng PyTorch 2.11.0+cu128 và Ultralytics 8.4.215.
- **Bộ test** gồm 30 ảnh từ R04, R05, R06, với 85 box `car`, 8 box `truck` và 12 box `pedestrian`. Pool có 258 ảnh từ 7 đoạn ghi khác. Tất cả 288 ảnh khớp SHA-256 gốc và có kích thước 480 × 300. File nguồn và giấy phép được giữ theo [data/ATTRIBUTION.md](data/ATTRIBUTION.md).
- **Chốt test** trước baseline và mọi lượt train. SHA-256 nhãn test là `1f5ce4aae781ea2e616ec4aa125c367b8f6d6c72ab5282c6c114206f83cac595`, khớp với cả bốn phase. Các lượt train chỉ đọc ảnh và nhãn tích lũy từ pool.
- **Chọn 20 ảnh vòng 0** từ gợi ý chính thức seed 42. Giữ chỉ tiêu 3 ảnh ở mỗi recording R01, R02, R03, R07, R08, R09 và 2 ảnh ở R10. Sau khi chạy hai detector độc lập trên cả 258 ảnh pool, xếp hạng trong mỗi recording theo độ khác biệt của ảnh thu nhỏ so với ảnh đã chọn, tín hiệu của lớp hiếm và số đối tượng sát mép hoặc cao 16–25 px. Khoảng cách ngắn nhất trong mỗi recording là 5,5 giây. Nhãn sau rà soát gồm 57 `car`, 7 `truck` và 16 `pedestrian`. Giữ `d19_039` với 0 box làm ví dụ mặt đường, loại dự đoán nhầm lên capo. Các cảnh khó có chói sáng (`d19_138`), người đi bộ trong bóng râm (`d19_206`) và nhiều đối tượng cạnh xe thùng (`d19_249`).
- **Phương pháp dùng AI theo quyền giảng viên đã cấp.** AI dùng YOLOv8m và Faster R-CNN ResNet50-FPN v2 để đề xuất và đối chiếu nhãn. Với test và Round 0, AI rà trực quan ảnh, tìm đối tượng sót, kiểm lớp, chỉnh cạnh box và kiểm trùng. Vòng 1–2 dùng thêm pre-label do pipeline YOLO26n sinh ra. AI xem ảnh gốc và các vùng khó ở độ phóng đại đến 4×, rồi kiểm XML bằng công cụ chính thức. Các cờ duyệt trong XML đầu vào ghi nhận lượt kiểm của AI. Nhật ký QC, các quyết định theo ID và ảnh phóng to được lưu cục bộ trong `out/qc/`.
- **Quy ước nhất quán.** Pickup thùng thấp có giá chở đồ là `car` (`d19_037`, `d19_220`), pickup có thùng chuyên dụng cao là `truck` (`d19_070`). Box dừng ở phần nhìn thấy, bỏ rơ-moóc và tài xế ngồi trong xe. Xe buýt (`d19_084`), người đang đạp xe (`d19_253`), vật dưới 16 px và phản chiếu trên capo nằm ngoài phạm vi nhãn.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.716 | 0.837 | 0.781 | 0.808 | 0.869 | 0.407 | 0.873 |
| round0 | 20 | 0.811 | 0.850 | 0.867 | 0.858 | 0.936 | 0.694 | 0.805 |
| round1 | 35 | 0.831 | 0.892 | 0.867 | 0.879 | 0.935 | 0.749 | 0.808 |
| round2 | 50 | 0.795 | 0.860 | 0.876 | 0.868 | 0.936 | 0.691 | 0.759 |

**AP50** dùng ngưỡng IoU 0,50 và xếp hạng dự đoán, kể cả các dự đoán có confidence dưới 0,25. **mAP50** là trung bình AP50 của ba lớp có nhãn test. Precision, recall, F1 và số TP/FP/FN dùng confidence từ 0,25 và IoU từ 0,50.

| Phase | TP / FP / FN car | TP / FP / FN truck | TP / FP / FN pedestrian |
|---|---:|---:|---:|
| baseline | 69 / 6 / 16 | 6 / 9 / 2 | 7 / 1 / 5 |
| round0 | 76 / 7 / 9 | 6 / 4 / 2 | 9 / 5 / 3 |
| round1 | 76 / 4 / 9 | 6 / 4 / 2 | 9 / 3 / 3 |
| round2 | 78 / 9 / 7 | 6 / 3 / 2 | 8 / 3 / 4 |

| So với phase liền trước | Δ mAP50 | Δ Precision | Δ Recall | Δ F1 |
|---|---:|---:|---:|---:|
| baseline → round0 | +0,0950 | +0,0137 | +0,0857 | +0,0506 |
| round0 → round1 | +0,0194 | +0,0417 | 0,0000 | +0,0207 |
| round1 → round2 | −0,0355 | −0,0323 | +0,0095 | −0,0113 |

Các vòng đều chạy `TransferTrainer` từ cùng weight COCO với 50 epoch, ảnh 640, batch 8, `freeze=23`, AdamW, `lr0=0.001`, `lrf=0.1`, warmup 2, `nbs=8`, mosaic 0,5, `close_mosaic=10`, scale 0,3, lật ngang 0,5, seed 19, `deterministic=True` và `val=False`. Bước kiểm nội bộ của Ultralytics dùng danh sách train làm `val` theo công cụ chính thức. Điểm trong các bảng đến từ lượt đo riêng trên test khóa. Model nộp lấy từ `last.pt` của vòng 2.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và quan sát trực quan |
|---|---:|---|---|
| round1 | 15 / 15 | 55 / 4 / 0 / 15 / 15 | `d19_258` có bất định 0,9593 với 10 box ở ngưỡng 0,05. Ba confidence gần 0,5 nhất là 0,5045, 0,4851 và 0,4583. Khung lưới rơ-moóc nằm ngay trước camera và chồng lên các xe thật trong giao lộ. |
| round2 | 15 / 15 | 28 / 3 / 0 / 11 / 6 | `d19_093` có bất định 0,7566 với 9 box. Ba confidence gần 0,5 nhất là 0,5087, 0,3532 và 0,7096. Xe bị cắt hai bên, có xe buýt ngoài phạm vi nhãn và một mặt nhà sát xe bên trái. |

- Model gán điểm bất định từng box `1 − |2c − 1|`, lớn nhất khi confidence `c = 0,5`. Điểm ảnh bằng tổng của tối đa ba box bất định nhất chia ba. Ảnh không có box nhận 0,5 vì model có thể bỏ sót toàn bộ đối tượng. Tối đa hai ảnh loại này được chọn mỗi vòng vì có thể là cảnh trống. Ví dụ `d19_036` được chọn vào Round 2 với 0 box ở ngưỡng 0,05. Ảnh bị chói và lượt rà ở độ phóng đại cao chỉ thấy xe xa dưới 16 px, nên nhãn duyệt có 0 box.
- Temporal diversity dùng khoảng cách ít nhất 3 giây trong cùng recording, kể cả so với danh sách các vòng trước. Visual diversity loại những ảnh quá giống các ảnh đã chọn trong vòng theo sai khác xám trung bình trên ảnh thu nhỏ 32 × 20. Hai ràng buộc giúp giảm lặp khung hình nhưng cảnh cùng loại vẫn có thể xuất hiện.
- Vòng 0 phủ đủ 7 recording và ưu tiên cả lớp hiếm. Mỗi vòng chủ động phủ 6 recording. Round 1 tập trung 9/15 ảnh ở R03 và R07 và sinh 65 `car`, 6 `truck`, 3 `pedestrian` sau QC. Round 2 có 5/15 ảnh từ R01, thêm 38 `car`, 3 `truck` và 1 `pedestrian`. Điểm bất định trung vị trong danh sách được chọn giảm từ 0,8225 xuống 0,5565. Các điểm này phụ thuộc vào từng checkpoint, vì vậy thay đổi về confidence giữa model cũng có thể làm thay đổi điểm. Việc thêm 26 box qua hai vòng cho thấy chỉ rà pre-label sẽ bỏ qua một phần đối tượng.
- Toàn bộ điểm gốc nằm trong `results/roundN/scores.csv`. Confidence của các ví dụ lấy từ dự đoán pool độc lập bằng đúng checkpoint và cấu hình tính điểm. Số box và điểm bất định tái tính khớp với `scores.csv`.

## 4. Phân tích

- **So với COCO.** AP50 `truck` cải thiện nhiều nhất, từ 0,407 lên 0,691 ở Round 2. FP của lớp này giảm từ 9 xuống 3 ở confidence 0,25 trong khi vẫn nhận đúng 6/8 truck. Một nguyên nhân hợp lý là quá trình fine-tune giúp model học taxonomy của lab, trong đó nhiều pickup thông thường thuộc `car`. AP50 `car` tăng từ 0,869 lên 0,936, và TP từ 69 lên 78. AP50 `pedestrian` giảm từ 0,873 xuống 0,759 dù TP tăng từ 7 lên 8 ở cùng ngưỡng. AP50 phản ánh thứ tự confidence trên cả đường precision–recall. Các giá trị tại một ngưỡng riêng lẻ có thể chuyển động khác hướng.
- **Vòng 1 → vòng 2.** AP50 `car` gần như giữ nguyên, trong khi `truck` giảm 0,0584 và `pedestrian` giảm 0,0492. Vì mAP50 lấy trung bình đều ba lớp, hai mức giảm vượt phần tăng của `car`. Số TP toàn bộ tăng 1 và FP tăng 4 nên recall tăng, còn precision giảm. Round 2 bổ sung 38 box `car` và chỉ 4 box thuộc hai lớp còn lại. Mất cân bằng bổ sung là một giả thuyết có căn cứ cho khác biệt giữa các lớp. Số mẫu test nhỏ và các lớp khác nhau về che khuất cũng giới hạn kết luận.
- **FP do sai taxonomy ở `d19_037`.** Round 2 dự đoán pickup trắng là `truck` với confidence 0,9172. Box có IoU 0,906 với ground truth `car` nên lỗi nằm ở lớp. Giá trên thùng cùng với rơ-moóc phía sau có thể khiến hình dạng xe trông giống xe chuyên dụng. Dự đoán tạo một FP `truck` và đồng thời để sót một `car`.
- **FP ngoài phạm vi ở `d19_253`.** Dự đoán `pedestrian` có confidence 0,6763 ở mép phải nằm trên người đang đạp xe. Thân người hiện rõ, nhưng xe đạp bị cắt ở mép ảnh và lẫn với vùng tối. Chi tiết này có thể khiến model nhận ra người mà thiếu ngữ cảnh để áp quy ước của lab.
- **FN do che khuất ở `d19_170`.** Xe đỏ sau bụi cây giữa bên phải có box nhãn `[262, 144, 319, 165]` và không giao với dự đoán nào từ ngưỡng 0,25 của Round 2. Phần thân và một bánh còn thấy, nhưng phần lớn biên hòa vào hàng cây. Đây là một giả thuyết trực quan cho lỗi bỏ sót. Ở `d19_266`, một dự đoán người có confidence 0,3926 chỉ đạt IoU 0,424 vì box kéo xuống vùng bị che cạnh hành lý.
- Các lỗi được ghép theo từng lớp, từng ảnh và confidence giảm dần. Mỗi box ground truth chỉ ghép một lần ở IoU tối thiểu 0,50. TP/FP/FN tính lại từ CSV khớp metrics chính thức ở cả bốn phase.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi, với 8 `truck` và 12 `pedestrian`. Một vài lỗi hoặc thay đổi thứ tự confidence có thể ảnh hưởng đáng kể tới AP50 của lớp hiếm. Nhiều khung hình cùng recording chia sẻ bối cảnh, nên kết quả khó khái quát sang camera, địa điểm hoặc ánh sáng mới.
- Nhãn được AI tạo và rà theo guideline. Xe bị che nhiều, ảnh chói và vật quanh ngưỡng 16 px có bất định nhãn dù đã xem phóng to. Hai detector đề xuất cùng dùng dữ liệu COCO, nên có thể mắc lỗi tương quan. Bộ test đã chốt trước khi xem dự đoán của model được đánh giá.
- Thiếu nhóm đối chứng random sampling với cùng ngân sách nhãn và seed. Kết quả theo vòng phản ánh cả số lượng nhãn và cách chọn ảnh, vì vậy chưa tách được lợi ích riêng của uncertainty sampling.
- Dừng sau Round 2 theo phạm vi rubric. Giữ danh sách 15 ảnh và pre-label Round 3 do công cụ sinh ra. Với thêm hai giờ, ưu tiên xây một lượt random sampling đối chứng cùng ngân sách và seed, dùng bộ test giữ nguyên. Đồng thời đo số lỗi trên truck và người bị che khuất ở một tập đánh giá độc lập để tránh chọn cấu hình dựa vào test hiện tại.
