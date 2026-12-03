# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO; huấn luyện 50 epoch, `imgsz = 640`, `batch = 8`, `freeze = 23`, `optimizer = AdamW`, `seed = 19`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (`labels/test.xml`), gồm `car`: 80, `truck`: 9, `pedestrian`: 10 (tổng 99 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Chạy `python tools/al.py init --seed 42` để chọn ngẫu nhiên có kiểm soát 20 ảnh trải đều qua các đoạn ghi trong pool (đảm bảo các ảnh cùng đoạn cách nhau tối thiểu 3 giây). Cách này giúp tập train khởi đầu bao phủ nhiều bối cảnh đường và ánh sáng khác nhau trước khi để model tự chọn ảnh bất định.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ [hướng dẫn gán nhãn](docs/GUIDELINE.md), loại bỏ toàn bộ các vật có chiều cao dưới 16 px trên ảnh gốc 480 × 300 (ví dụ các xe quá xa ở `d19_024.jpg`, `d19_042.jpg`, `d19_068.jpg`, `d19_253.jpg`); không gán xe buýt, rơ-moóc đứng riêng, nắp capo xe ghi hình và bóng phản chiếu trên kính lái.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.593 | 0.755 | 0.747 | 0.751 | 0.815 | 0.224 | 0.741 |
| round0 | 20 | 0.721 | 0.790 | 0.798 | 0.794 | 0.814 | 0.568 | 0.782 |
| round1 | 35 | 0.836 | 0.840 | 0.848 | 0.844 | 0.900 | 0.723 | 0.884 |
| round2 | 50 | 0.805 | 0.808 | 0.848 | 0.828 | 0.905 | 0.757 | 0.753 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 44 / 25 / 2 / 5 / 6 | `d19_190.jpg` (uncertainty `0.9391`): ngã tư có nhiều xe đỗ chồng lấn ở phía xa bên phải (SUV, xe tải thùng hở) và người đi bộ đứng khuất sau cột đèn giao thông nên model phân vân cả vị trí box lẫn phân biệt lớp. |
| round2 | 15 / 15 | 25 / 7 / 4 / 2 / 0 | `d19_207.jpg` (uncertainty `0.7770`): ánh sáng chiều ngược nắng gắt, có xe bị cắt một phần ở mép trái và dãy xe đỗ phía sau cây, cột đèn bên phải làm giảm độ rõ của biên vật thể. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với baseline (`mAP50 = 0.593`), cả ba vòng fine-tune đều tăng mạnh: `round0` đạt `0.721` (+0.128), `round1` đạt đỉnh `0.836` (+0.243), và `round2` đạt `0.805` (+0.212). Recall tổng thể tăng từ `0.747` lên `0.848`, cho thấy model giảm đáng kể tình trạng bỏ sót vật thể trong góc nhìn camera hành trình.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` tăng từ `0.224` (baseline) lên `0.568` (`round0`), `0.723` (`round1`) và `0.757` (`round2`, +0.533). Lý do là định nghĩa `truck` của bài lab (bao gồm xe tải, van kín hàng, pickup lắp thùng chuyên dụng) khác với phân bố mặc định của COCO, nên chỉ cần 20–50 ảnh đúng chuẩn đã giúp model học lại ranh giới `car` ↔ `truck` rất rõ (thể hiện qua 2 box đổi lớp ở `round1` và 4 box đổi lớp ở `round2`). `car` cũng tăng ổn định từ `0.815` lên `0.905`.
  - **Kém ổn định / cải thiện ít nhất ở vòng cuối:** `pedestrian` tăng từ `0.741` (baseline) lên `0.884` (`round1`), nhưng giảm xuống `0.753` ở `round2` (`TP = 5, FP = 3, FN = 5`), khiến `mAP50` chung giảm nhẹ từ `0.836` xuống `0.805`. Nguyên nhân chính là dữ liệu chọn ở `round1` chỉ có 1 box `pedestrian` và `round2` chỉ có 4 box `pedestrian`, nên model ít được bổ sung mẫu người đi bộ mới trong khi số lượng box `car` tăng áp đảo.
- **Lỗi theo ID ảnh (trên `round2`):**
  - **Ví dụ bỏ sót (FN):** `d19_035.jpg` (nhãn test có 1 `car`, nhưng `round2/test_predictions.csv` không có dự đoán nào ở ngưỡng `conf >= 0.25`). *Giả thuyết:* Chiếc xe trắng nằm khá xa tại ngã tư, kích thước nhỏ và nằm sát nền tán cây tối màu nên độ tin cậy của model rơi dưới ngưỡng 0,25.
  - **Ví dụ nhận nhầm (FP):** `d19_267.jpg` (nhãn test có 0 box, nhưng `round2` dự đoán 1 `truck` ở ngưỡng `conf >= 0.25`). *Giả thuyết:* Dãy thùng rác lớn màu tối và hộp thư/vật thể bên lề phải có hình khối chữ nhật đứng gần nhau giống phần thân xe tải hoặc xe chuyên dụng.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 được chọn rải đều theo đoạn ghi nên nhiều khung hình tương đối thoáng. Ngược lại, các ảnh model chọn ở vòng 1–2 tập trung vào những tình huống khó hơn: xe đỗ thành dãy chồng lấn, ánh sáng ngược/bóng râm đậm, xe bị cắt ở mép ảnh hoặc bị cột đèn/cây che khuất. Độ bất định cao nhất giảm từ `0.9391` (chọn cho `round1`) xuống `0.7770` (chọn cho `round2`), đồng thời tỷ lệ box giữ nguyên tăng và số box phải xóa giảm từ 6 (`round1`) xuống 0 (`round2`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?** Số mẫu của hai lớp thiểu số rất nhỏ (`truck`: 9 box, `pedestrian`: 10 box). Chỉ cần thêm hoặc bớt 1–2 dự đoán đúng/nhầm ở lớp `pedestrian` là `AP50 pedestrian` có thể dao động hơn 0,10 điểm, kéo theo `mAP50` thay đổi rõ rệt. Ngoài ra, 3 đoạn ghi chưa đại diện cho điều kiện ban đêm, mưa lớn hay đường cao tốc đông đúc.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở `round2` (đã hoàn thành đủ 2 vòng active learning chính thức với 50 ảnh train). Nếu có thêm hai giờ, tôi sẽ thực hiện tiếp `round3`, ưu tiên bổ sung thêm các khung hình chứa `pedestrian` và các cảnh có vật thể dễ gây nhận nhầm ven đường (thùng rác, biển báo) để cân bằng lại lớp và giảm False Positive cho cả `pedestrian` lẫn `truck`.
