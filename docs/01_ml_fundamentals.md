# Kiến thức nền tảng Machine Learning: Pipeline, Thuật toán & Kiểm soát chất lượng

## 1. Quy trình xử lý dữ liệu và xây dựng mô hình (ML Pipeline)

Thứ tự các bước trong ML cực kỳ quan trọng; chỉ cần đảo sai vị trí (như chuẩn hóa dữ liệu trước khi chia tập) sẽ gây ra **Data Leakage** (rò rỉ thông tin từ tập kiểm thử sang tập huấn luyện), khiến điểm đánh giá ảo cao hơn thực tế.

### Bước 1: Xác định bài toán và khám phá dữ liệu (EDA)
- Chốt rõ loại bài toán (`Classification`, `Regression`, `Clustering` hay `Ranking`) và chỉ số đánh giá (`metric`) gắn với mục tiêu thực tế.
- Kiểm tra cấu trúc dữ liệu: phân phối từng biến, tỷ lệ thiếu dữ liệu (`missing values`), giá trị ngoại lai (`outliers`), mức độ mất cân bằng nhãn (`class imbalance`) và tương quan giữa các cột.

### Bước 2: Chia tập dữ liệu (Train / Validation / Test Split)
- **Bắt buộc làm trước khi `fit` mọi bộ biến đổi** để tránh Data Leakage.
- Tách riêng tập **Test** ngay từ đầu và khóa lại cho đến bước đánh giá cuối cùng.
- **Dữ liệu phân loại mất cân bằng:** Dùng **Stratified Split** để giữ nguyên tỷ lệ nhãn giữa các tập.
- **Dữ liệu chuỗi thời gian (Time Series):** Chia theo mốc thời gian (quá khứ làm Train, tương lai làm Test), tuyệt đối không chia ngẫu nhiên.
- **Dữ liệu ít:** Dùng **K-Fold Cross-Validation** trên tập Train thay vì tách cứng một tập Validation.

### Bước 3: Làm sạch và tiền xử lý dữ liệu (Preprocessing)
> **Nguyên tắc vàng:** Chỉ `fit()` trên tập **Train**, sau đó `transform()` trên **Validation** và **Test**.

- **Missing values:** Xóa nếu tỷ lệ nhỏ và thiếu ngẫu nhiên; điền bằng `Mean`/`Median`/`Mode` hoặc `KNN Imputer`. Nếu bản thân việc "bị thiếu" có ý nghĩa nghiệp vụ, tạo thêm cột cờ nhị phân `is_missing`.
- **Outliers:** Kiểm tra xem là lỗi nhập liệu hay tín hiệu thật (như giao dịch gian lận). Có thể xử lý bằng cắt ngưỡng (**Winsorization / Capping**) hoặc biến đổi **Log**.
- **Encoding biến phân loại:**
  - **One-Hot Encoding:** ít nhóm, không thứ tự.
  - **Ordinal Encoding:** có thứ tự.
  - **Target Encoding:** nhiều nhóm (cần tính trong từng fold để tránh leakage).
- **Feature Scaling:** Dùng **Standardization (Z-score)** hoặc **Min-Max Scaling**.
  - *Bắt buộc* cho mô hình tính khoảng cách/gradient: KNN, SVM, Linear/Logistic Regression, Neural Network.
  - *Không cần thiết* cho mô hình dạng cây: Decision Tree, Random Forest, XGBoost, LightGBM.

### Bước 4: Tạo và chọn lọc đặc trưng (Feature Engineering & Selection)
Đây thường là bước tạo ra bước nhảy vọt về độ chính xác hơn là đổi thuật toán.
- **Tạo đặc trưng:** Tạo tỷ lệ/hiệu số giữa các biến, tách thuộc tính thời gian (thứ, giờ cao điểm, ngày lễ), biến đổi phi tuyến (log, đa thức), hoặc trích xuất từ văn bản (`TF-IDF`, `embeddings`).
- **Chọn đặc trưng:** Loại bỏ cột phương sai gần bằng 0, xử lý đa cộng tuyến (với mô hình tuyến tính), và lọc dựa trên `Feature Importance`, `SHAP` hoặc `Regularization (L1 Lasso)`.

### Bước 5: Huấn luyện mô hình cơ sở và tinh chỉnh (Baseline & Tuning)
- Luôn dựng một **Baseline model** đơn giản trước (ví dụ: Logistic Regression hoặc LightGBM với tham số mặc định) để lấy mốc so sánh.
- Sau đó thử các họ thuật toán phức tạp hơn và tối ưu siêu tham số (**Hyperparameter Tuning**) qua `Grid Search`, `Random Search` hoặc `Bayesian Optimization (Optuna)` dựa trên điểm Cross-Validation.

### Bước 6: Đánh giá cuối cùng và phân tích lỗi (Evaluation & Error Analysis)
- Chạy mô hình tốt nhất **đúng một lần** trên tập Test để đo khả năng tổng quát hóa.
- Thực hiện **Error Analysis**: lọc ra các mẫu mô hình dự đoán sai nặng nhất để tìm nguyên nhân gốc (nhiễu nhãn, thiếu đặc trưng quan trọng hay lệch phân phối) rồi quay lại cải thiện dữ liệu ở Bước 3 và 4.

---

## 2. Bản đồ các thuật toán Machine Learning cốt lõi

### Học có giám sát (Supervised Learning) — Dữ liệu có nhãn

| Thuật toán | Bài toán | Bản chất & Cơ chế | Ưu điểm nổi bật | Hạn chế / Lưu ý |
| :--- | :--- | :--- | :--- | :--- |
| **Linear / Ridge / Lasso** | Regression | Tìm đường/siêu phẳng tối thiểu hóa sai số bình phương. Ridge thêm phạt L2 (thu nhỏ trọng số), Lasso thêm L1 (đẩy trọng số biến yếu về 0). | Nhanh, dễ giải thích tác động từng biến, làm baseline rất tốt. | Không bắt được quan hệ phi tuyến phức tạp; nhạy với outliers và đa cộng tuyến. |
| **Logistic Regression** | Classification | Đưa tổ hợp tuyến tính qua hàm Sigmoid để dự đoán xác suất thuộc lớp (từ 0 đến 1). | Trả về xác suất có độ tin cậy cao, nhanh, dễ giải thích. | Ranh giới quyết định tuyến tính; phụ thuộc nhiều vào Feature Engineering. |
| **KNN** | Cả hai | Không học trọng số; dự đoán dựa trên nhãn của $K$ điểm gần nhất trong không gian đặc trưng. | Đơn giản, bắt được ranh giới phi tuyến tự nhiên. | Dự đoán chậm khi dữ liệu lớn; bắt buộc Scaling; yếu khi số chiều quá lớn. |
| **SVM** | Cả hai | Tìm siêu phẳng có lề (margin) rộng nhất tách biệt các lớp; dùng Kernel Trick (RBF, Poly) để tách dữ liệu phi tuyến. | Hiệu quả trên không gian nhiều chiều và tập dữ liệu vừa/nhỏ. | Chậm khi số lượng dòng lớn; khó tinh chỉnh ($C, \gamma$); bắt buộc Scaling. |
| **Decision Tree** | Cả hai | Chia nhánh dữ liệu theo ngưỡng để tối đa hóa độ thuần khiết của nút lá (Gini, Entropy, MSE). | Dễ hình dung, không cần Scaling, bắt tốt quan hệ phi tuyến. | Rất dễ bị Overfitting nếu không giới hạn độ sâu hoặc cắt tỉa (pruning). |
| **Random Forest (Bagging)** | Cả hai | Huấn luyện nhiều cây độc lập trên các tập mẫu và tập đặc trưng ngẫu nhiên, sau đó bỏ phiếu/lấy trung bình. | Giảm mạnh Variance, ổn định, ít cần tinh chỉnh siêu tham số. | Tốn bộ nhớ hơn cây đơn; tốc độ dự đoán chậm hơn; khó giải thích trực tiếp. |
| **XGBoost / LightGBM / CatBoost (Boosting)** | Cả hai | Xây dựng các cây tuần tự, mỗi cây mới học cách sửa phần sai số (residuals) của các cây trước để giảm Bias. | Mạnh nhất cho dữ liệu dạng bảng (Tabular). LightGBM rất nhanh; CatBoost xử lý biến phân loại cực tốt. | Dễ Overfitting nếu không kiểm soát `learning_rate`, `max_depth` và `Early Stopping`. |

### Học không giám sát (Unsupervised Learning) — Dữ liệu không có nhãn

| Thuật toán | Nhóm bài toán | Bản chất & Cơ chế | Ưu điểm nổi bật | Hạn chế / Lưu ý |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means** | Phân cụm (Clustering) | Chia dữ liệu vào $K$ cụm sao cho tổng bình phương khoảng cách từ các điểm đến tâm cụm (centroid) nhỏ nhất. | Nhanh, dễ áp dụng trên dữ liệu lớn. | Phải chọn trước $K$ (dùng Elbow/Silhouette); nhạy với outliers; giả định cụm có dạng cầu. |
| **DBSCAN** | Phân cụm (Clustering) | Gom các điểm nằm sát nhau theo mật độ thành cụm; các điểm đứng riêng lẻ bị gắn nhãn nhiễu (noise). | Không cần chọn trước $K$, tìm được cụm hình dạng bất kỳ, tự lọc outliers. | Kém hiệu quả khi các cụm có mật độ chênh lệch lớn; nhạy với tham số bán kính `eps`. |
| **PCA** | Giảm chiều (Dim. Reduction) | Chiếu dữ liệu sang hệ trục tọa độ mới trực giao sao cho giữ lại lượng phương sai (thông tin) lớn nhất. | Giảm nhiễu, tăng tốc huấn luyện, hỗ trợ vẽ đồ thị trực quan hóa. | Các chiều mới mất ý nghĩa nghiệp vụ gốc; chỉ nắm bắt quan hệ tuyến tính; bắt buộc Scaling. |

---

## 3. Ba trụ cột khi kiểm soát chất lượng mô hình

### 1. Bias – Variance Tradeoff (Underfitting vs. Overfitting)
- **Underfitting (High Bias):** Mô hình quá đơn giản, học chưa tới — điểm kém trên cả tập Train lẫn Validation.
  - *Hướng xử lý:* Tăng độ phức tạp mô hình, bổ sung thêm đặc trưng có ý nghĩa, giảm hệ số phạt regularization.
- **Overfitting (High Variance):** Mô hình "học thuộc lòng" cả nhiễu — điểm rất cao trên Train nhưng tụt dốc trên Validation.
  - *Hướng xử lý:* Tăng dữ liệu huấn luyện, giảm độ phức tạp (giới hạn `max_depth`, tăng L1/L2 regularization), dùng Cross-Validation và Early Stopping.

### 2. Chọn đúng Metric đánh giá
- **Classification:** Đừng chỉ nhìn vào Accuracy khi dữ liệu mất cân bằng (ví dụ: 99% giao dịch thường, 1% gian lận thì mô hình đoán toàn bộ là "thường" vẫn đạt 99% Accuracy).
  - Ưu tiên **Precision** khi báo động giả (*False Positive*) gây tốn kém hoặc phiền toái lớn (ví dụ: gắn nhầm email quan trọng vào mục Spam).
  - Ưu tiên **Recall** khi bỏ sót (*False Negative*) gây hậu quả nghiêm trọng (ví dụ: sàng lọc bệnh lý, phát hiện gian lận).
  - Dùng **F1-Score** để cân bằng cả hai; dùng **ROC-AUC** hoặc **PR-AUC** (chuẩn hơn khi dữ liệu lệch nặng) để đánh giá khả năng xếp hạng xác suất tổng thể.
- **Regression:**
  - **MAE (Mean Absolute Error):** Giữ nguyên đơn vị gốc, dễ giải thích, ít bị kéo lệch bởi outliers.
  - **RMSE (Root Mean Squared Error):** Phạt nặng các điểm dự đoán sai số lớn.
  - **$R^2$:** Cho biết mô hình giải thích được bao nhiêu phần trăm biến thiên của biến mục tiêu.

### 3. Xử lý dữ liệu mất cân bằng (Imbalanced Data)
Thay vì vội vàng dùng kỹ thuật sinh mẫu nhân tạo (như SMOTE — dễ tạo nhiễu ở vùng biên nếu dữ liệu nhiều chiều), thứ tự ưu tiên hiệu quả thường là:
1. Đổi sang metric phù hợp (`PR-AUC`, `F1`).
2. Điều chỉnh trọng số phạt cho lớp thiểu số (`class_weight='balanced'`).
3. Tinh chỉnh ngưỡng phân loại (`Decision Threshold` thay vì giữ mặc định `0.5`).
4. Cuối cùng mới cân nhắc **Resampling** (và *chỉ thực hiện bên trong từng fold của tập Train*).
