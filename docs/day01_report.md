# Báo cáo Tổng quan Ngày 01 — Thực tập (Day 01 Intern Report)

- **Người thực hiện:** Phạm Thị Hồng Ngọc
- **Repository:** `Day01-Intern-PhamThiHongNgoc`
- **Ngày thực hiện:** 18/12/2026

---

## Mục tiêu công việc Ngày 01

1. Khởi tạo cấu trúc repository chuẩn dự án Data Science / Machine Learning (`docs/`, `notebooks/`, `src/`, `sample_data/`, `pyproject.toml`, `README.md`).
2. Hệ thống hóa kiến thức nền tảng Machine Learning: quy trình ML Pipeline chống Data Leakage, bản đồ thuật toán Supervised/Unsupervised và 3 trụ cột kiểm soát chất lượng mô hình.
3. Tìm hiểu tổng quan Tập đoàn **Vingroup**, các công ty thành viên trọng điểm (**Vinhomes, VinFast, Vinpearl, Vinmec, GSM, Vinschool**) và các đơn vị công nghệ – hạ tầng mở rộng (**VinSmart Future, VinRobotics, VinMotion, VinBigData, VinHMS, VinCSS, V-Green, VinUni, Vincom Retail**).
4. Xây dựng ví dụ thực hành end-to-end (EDA → Preprocessing → Modeling → Evaluation → Error Analysis) trên bài toán dự đoán rời bỏ khách hàng (**Customer Churn**) trong hệ sinh thái Vingroup.

---

## Phần 1. Cấu trúc Repository

| Thành phần | Đường dẫn | Nội dung chính |
| :--- | :--- | :--- |
| Báo cáo tổng quan | `docs/day01_report.md` | Tổng hợp toàn bộ lý thuyết ML, nghiên cứu hệ sinh thái Vingroup và kết quả thực nghiệm. |
| Dữ liệu mẫu | `sample_data/vingroup_customer_churn.csv` | 400 bản ghi mô phỏng khách hàng hệ sinh thái Vingroup (`is_churn` mất cân bằng 10.8%, ~5% missing, ~2% outlier). |
| Mã nguồn core | `src/pipeline.py` | Pipeline `scikit-learn` chống Data Leakage (`Stratified Split`, `ColumnTransformer`, 5-Fold CV, Test Evaluation, Error Analysis). |
| Notebook EDA | `notebooks/01_eda_and_ml_pipeline.ipynb` | Phân tích khám phá, trực quan hóa phân phối & tỷ lệ churn, chạy thử mô hình và phân tích lỗi. |
| Cấu hình dự án | `pyproject.toml`, `README.md`, `.gitignore` | Khai báo dependencies chuẩn PEP 621 và hướng dẫn cài đặt. |

---

## Phần 2. Kiến thức nền tảng Machine Learning

### 2.1. Quy trình xử lý dữ liệu và xây dựng mô hình (ML Pipeline)

Thứ tự các bước trong ML cực kỳ quan trọng; chỉ cần đảo sai vị trí (như chuẩn hóa dữ liệu trước khi chia tập) sẽ gây ra **Data Leakage** (rò rỉ thông tin từ tập kiểm thử sang tập huấn luyện), khiến điểm đánh giá ảo cao hơn thực tế.

1. **Xác định bài toán và khám phá dữ liệu (EDA):**
   - Chốt rõ loại bài toán (`Classification`, `Regression`, `Clustering` hay `Ranking`) và chỉ số đánh giá (`metric`) gắn với mục tiêu thực tế.
   - Kiểm tra cấu trúc dữ liệu: phân phối từng biến, tỷ lệ thiếu dữ liệu (`missing values`), giá trị ngoại lai (`outliers`), mức độ mất cân bằng nhãn (`class imbalance`) và tương quan giữa các cột.
2. **Chia tập dữ liệu (Train / Validation / Test Split):**
   - **Bắt buộc làm trước khi `fit` mọi bộ biến đổi** để tránh Data Leakage; tách riêng tập **Test** ngay từ đầu và khóa lại cho đến bước đánh giá cuối cùng.
   - Dữ liệu phân loại mất cân bằng: dùng **Stratified Split** để giữ nguyên tỷ lệ nhãn giữa các tập.
   - Dữ liệu chuỗi thời gian (Time Series): chia theo mốc thời gian (quá khứ làm Train, tương lai làm Test), tuyệt đối không chia ngẫu nhiên.
   - Dữ liệu ít: dùng **K-Fold Cross-Validation** trên tập Train thay vì tách cứng một tập Validation.
3. **Làm sạch và tiền xử lý dữ liệu (Preprocessing):**
   - *Nguyên tắc vàng:* Chỉ `fit()` trên tập **Train**, sau đó `transform()` trên **Validation** và **Test**.
   - **Missing values:** Xóa nếu tỷ lệ nhỏ và thiếu ngẫu nhiên; điền bằng `Mean`/`Median`/`Mode` hoặc `KNN Imputer`. Nếu bản thân việc "bị thiếu" có ý nghĩa nghiệp vụ, tạo thêm cột cờ nhị phân `is_missing`.
   - **Outliers:** Kiểm tra xem là lỗi nhập liệu hay tín hiệu thật (như giao dịch gian lận). Có thể xử lý bằng cắt ngưỡng (**Winsorization / Capping**) hoặc biến đổi **Log**.
   - **Encoding biến phân loại:** `One-Hot Encoding` (ít nhóm, không thứ tự), `Ordinal Encoding` (có thứ tự), `Target Encoding` (nhiều nhóm, cần tính trong từng fold để tránh leakage).
   - **Feature Scaling:** `Standardization (Z-score)` hoặc `Min-Max Scaling`. Bắt buộc cho mô hình tính khoảng cách/gradient (KNN, SVM, Linear/Logistic Regression, Neural Net); không cần thiết cho mô hình dạng cây (Decision Tree, Random Forest, XGBoost, LightGBM).
4. **Tạo và chọn lọc đặc trưng (Feature Engineering & Selection):**
   - *Tạo đặc trưng:* tỷ lệ/hiệu số giữa các biến, tách thuộc tính thời gian (thứ, giờ cao điểm, ngày lễ), biến đổi phi tuyến (log, đa thức), trích xuất từ văn bản (`TF-IDF`, `embeddings`).
   - *Chọn đặc trưng:* loại bỏ cột phương sai gần bằng 0, xử lý đa cộng tuyến (với mô hình tuyến tính), lọc dựa trên `Feature Importance`, `SHAP` hoặc `Regularization (L1 Lasso)`.
5. **Huấn luyện mô hình cơ sở và tinh chỉnh (Baseline & Tuning):**
   - Luôn dựng một **Baseline model** đơn giản trước (ví dụ: Logistic Regression hoặc LightGBM mặc định) để lấy mốc so sánh.
   - Sau đó thử các họ thuật toán phức tạp hơn và tối ưu siêu tham số (**Hyperparameter Tuning**) qua `Grid Search`, `Random Search` hoặc `Bayesian Optimization (Optuna)` dựa trên điểm Cross-Validation.
6. **Đánh giá cuối cùng và phân tích lỗi (Evaluation & Error Analysis):**
   - Chạy mô hình tốt nhất **đúng một lần** trên tập Test để đo khả năng tổng quát hóa.
   - Thực hiện **Error Analysis**: lọc ra các mẫu mô hình dự đoán sai nặng nhất để tìm nguyên nhân gốc (nhiễu nhãn, thiếu đặc trưng quan trọng hay lệch phân phối) rồi quay lại cải thiện dữ liệu ở Bước 3 và 4.

### 2.2. Bản đồ các thuật toán Machine Learning cốt lõi

#### Học có giám sát (Supervised Learning) — Dữ liệu có nhãn

| Thuật toán | Bài toán | Bản chất & Cơ chế | Ưu điểm nổi bật | Hạn chế / Lưu ý |
| :--- | :--- | :--- | :--- | :--- |
| **Linear / Ridge / Lasso** | Regression | Tìm đường/siêu phẳng tối thiểu hóa sai số bình phương. Ridge thêm phạt L2 (thu nhỏ trọng số), Lasso thêm L1 (đẩy trọng số biến yếu về 0). | Nhanh, dễ giải thích tác động từng biến, làm baseline rất tốt. | Không bắt được quan hệ phi tuyến phức tạp; nhạy với outliers và đa cộng tuyến. |
| **Logistic Regression** | Classification | Đưa tổ hợp tuyến tính qua hàm Sigmoid để dự đoán xác suất thuộc lớp (từ 0 đến 1). | Trả về xác suất có độ tin cậy cao, nhanh, dễ giải thích. | Ranh giới quyết định tuyến tính; phụ thuộc nhiều vào Feature Engineering. |
| **KNN** | Classification & Regression | Không học trọng số; dự đoán dựa trên nhãn của $K$ điểm gần nhất trong không gian đặc trưng. | Đơn giản, bắt được ranh giới phi tuyến tự nhiên. | Dự đoán chậm khi dữ liệu lớn; bắt buộc Scaling; yếu khi số chiều quá lớn. |
| **SVM** | Classification & Regression | Tìm siêu phẳng có lề (margin) rộng nhất tách biệt các lớp; dùng Kernel Trick (RBF, Poly) để tách dữ liệu phi tuyến. | Hiệu quả trên không gian nhiều chiều và tập dữ liệu vừa/nhỏ. | Chậm khi số lượng dòng lớn; khó tinh chỉnh ($C, \gamma$); bắt buộc Scaling. |
| **Decision Tree** | Classification & Regression | Chia nhánh dữ liệu theo ngưỡng để tối đa hóa độ thuần khiết của nút lá (Gini, Entropy, MSE). | Dễ hình dung, không cần Scaling, bắt tốt quan hệ phi tuyến. | Rất dễ bị Overfitting nếu không giới hạn độ sâu hoặc cắt tỉa (pruning). |
| **Random Forest (Bagging)** | Classification & Regression | Huấn luyện nhiều cây độc lập trên các tập mẫu và tập đặc trưng ngẫu nhiên, sau đó bỏ phiếu/lấy trung bình. | Giảm mạnh Variance, ổn định, ít cần tinh chỉnh siêu tham số. | Tốn bộ nhớ hơn cây đơn; tốc độ dự đoán chậm hơn; khó giải thích trực tiếp. |
| **XGBoost / LightGBM / CatBoost (Boosting)** | Classification & Regression | Xây dựng các cây tuần tự, mỗi cây mới học cách sửa phần sai số (residuals) của các cây trước để giảm Bias. | Mạnh nhất cho dữ liệu dạng bảng (Tabular). LightGBM rất nhanh; CatBoost xử lý biến phân loại cực tốt. | Dễ Overfitting nếu không kiểm soát `learning_rate`, `max_depth` và `Early Stopping`. |

#### Học không giám sát (Unsupervised Learning) — Dữ liệu không có nhãn

| Thuật toán | Nhóm bài toán | Bản chất & Cơ chế | Ưu điểm nổi bật | Hạn chế / Lưu ý |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means** | Phân cụm (Clustering) | Chia dữ liệu vào $K$ cụm sao cho tổng bình phương khoảng cách từ các điểm đến tâm cụm (centroid) nhỏ nhất. | Nhanh, dễ áp dụng trên dữ liệu lớn. | Phải chọn trước $K$ (dùng Elbow/Silhouette); nhạy với outliers; giả định cụm có dạng cầu. |
| **DBSCAN** | Phân cụm (Clustering) | Gom các điểm nằm sát nhau theo mật độ thành cụm; các điểm đứng riêng lẻ bị gắn nhãn nhiễu (noise). | Không cần chọn trước $K$, tìm được cụm hình dạng bất kỳ, tự lọc outliers. | Kém hiệu quả khi các cụm có mật độ chênh lệch lớn; nhạy với tham số bán kính `eps`. |
| **PCA** | Giảm chiều (Dim. Reduction) | Chiếu dữ liệu sang hệ trục tọa độ mới trực giao sao cho giữ lại lượng phương sai (thông tin) lớn nhất. | Giảm nhiễu, tăng tốc huấn luyện, hỗ trợ vẽ đồ thị trực quan hóa. | Các chiều mới mất ý nghĩa nghiệp vụ gốc; chỉ nắm bắt quan hệ tuyến tính; bắt buộc Scaling. |

### 2.3. Ba trụ cột khi kiểm soát chất lượng mô hình

1. **Bias – Variance Tradeoff (Underfitting vs. Overfitting):**
   - **Underfitting (High Bias):** Mô hình quá đơn giản, điểm kém trên cả Train lẫn Validation → tăng độ phức tạp mô hình, bổ sung đặc trưng, giảm regularization.
   - **Overfitting (High Variance):** Mô hình "học thuộc lòng" nhiễu, điểm cao trên Train nhưng tụt mạnh trên Validation → tăng dữ liệu, giới hạn `max_depth`, tăng L1/L2 regularization, dùng Cross-Validation và Early Stopping.
2. **Chọn đúng Metric đánh giá:**
   - **Classification:** Tránh chỉ dùng Accuracy khi lệch nhãn. Ưu tiên **Precision** khi báo động giả (*False Positive*) tốn kém (lọc Spam); ưu tiên **Recall** khi bỏ sót (*False Negative*) nguy hiểm (chẩn đoán bệnh, phát hiện gian lận, dự đoán churn); dùng **F1-Score**, **ROC-AUC** và **PR-AUC** (chuẩn nhất khi lệch nhãn nặng).
   - **Regression:** **MAE** (cùng đơn vị gốc, ít nhạy outlier), **RMSE** (phạt nặng sai số lớn), **$R^2$** (% biến thiên được giải thích).
3. **Xử lý dữ liệu mất cân bằng (Imbalanced Data):**
   - Thứ tự ưu tiên: (1) đổi metric phù hợp (`PR-AUC`, `F1`), (2) điều chỉnh trọng số lớp (`class_weight='balanced'`), (3) tinh chỉnh ngưỡng phân loại (`Decision Threshold`), và cuối cùng mới cân nhắc **Resampling** (chỉ thực hiện trong từng fold của tập Train).

---

## Phần 3. Tìm hiểu Tập đoàn Vingroup & Hệ sinh thái Công ty thành viên

**Tập đoàn Vingroup – Công ty Cổ phần** (`VIC`) là tập đoàn kinh tế tư nhân đa ngành hàng đầu Việt Nam (tiền thân Technocom, thành lập 1993 tại Ukraine, đầu tư về Việt Nam từ năm 2000), vận hành theo mô hình hệ sinh thái khép kín (**All-in-One**) gồm **3 trụ cột chiến lược**: *Công nghệ – Công nghiệp*, *Thương mại – Dịch vụ*, và *Thiện nguyện xã hội*.

### 3.1. Các công ty thành viên trọng điểm

| Công ty / Đơn vị | Kinh doanh gì (Hoạt động chính) | Sản phẩm / Dịch vụ chính |
| :--- | :--- | :--- |
| **Vinhomes** | Đầu tư, phát triển, mở bán/chuyển nhượng và quản lý vận hành bất động sản nhà ở phức hợp quy mô đại đô thị trên toàn quốc. | - **Đại đô thị phức hợp:** Vinhomes Ocean Park (1, 2, 3), Vinhomes Smart City, Vinhomes Grand Park, Vinhomes Royal Island...<br>- **Bất động sản nhà ở:** Căn hộ chung cư (Sapphire, Ruby, Diamond), biệt thự, nhà liền kề, shophouse.<br>- **Dịch vụ vận hành:** Quản lý khu đô thị thông minh, an ninh, tiện ích cư dân (ứng dụng *Vinhomes Resident*). |
| **VinFast** | Nghiên cứu, thiết kế, sản xuất và kinh doanh các phương tiện giao thông thuần điện tại Việt Nam và thị trường quốc tế (Bắc Mỹ, châu Âu, châu Á). | - **Ô tô điện:** VF 3 (mini-SUV), VF 5, VF 6, VF 7, VF 8, VF 9, VF e34 và dòng xe dịch vụ *Green* (Minio/Herio/Nerio/Limo Green).<br>- **Xe máy điện:** Evo 200, Feliz S, Klara S, Vento S, Theon S, Motio...<br>- **Phương tiện & giải pháp khác:** Xe buýt điện (`VinBus`), xe đạp điện trợ lực (`VF DrgnFly`), giải pháp pin & hạ tầng trạm sạc. |
| **Vinpearl** | Kinh doanh dịch vụ du lịch, lưu trú nghỉ dưỡng, tổ chức hội nghị và vận hành khu vui chơi giải trí tiêu chuẩn 5 sao tại các điểm du lịch trọng điểm. | - **Khách sạn & Resort:** Hệ thống *Vinpearl Resort, Vinpearl Luxury, Vinpearl Wonderworld* (Phú Quốc, Nha Trang, Đà Nẵng – Nam Hội An, Hạ Long...).<br>- **Vui chơi giải trí:** Công viên chủ đề **VinWonders**, công viên bảo tồn động vật bán hoang dã **Vinpearl Safari**.<br>- **Dịch vụ cao cấp khác:** Sân golf (**Vinpearl Golf**), trung tâm hội nghị (**Vinpearl Convention Center**), **Akoya Spa**. |
| **Vinmec** | Cung cấp dịch vụ y tế, khám chữa bệnh chất lượng cao theo chuẩn quốc tế (JCI), kết hợp nghiên cứu y học và đào tạo (hoạt động theo định hướng không vì lợi nhuận). | - **Cơ sở y tế:** Hệ thống Bệnh viện Đa khoa Quốc tế Vinmec và phòng khám đa khoa quốc tế tại các thành phố lớn.<br>- **Khám chữa bệnh chuyên sâu:** Tim mạch, Ung bướu, Sản phụ khoa – Thai sản trọn gói, Nhi khoa, Chấn thương chỉnh hình & Y học thể thao.<br>- **Y học công nghệ cao:** Lưu trữ & trị liệu tế bào gốc, giải mã gen, các gói khám sức khỏe tổng quát. |
| **GSM (*Xanh SM / Green SM*)** | Kinh doanh dịch vụ vận tải hành khách, giao nhận hàng hóa và cho thuê phương tiện thuần điện 100% xe VinFast (do Chủ tịch Phạm Nhật Vượng sáng lập, gắn kết trực tiếp với hệ sinh thái Vingroup). | - **Vận tải hành khách:** **Xanh SM Taxi** (ô tô điện tiêu chuẩn & Luxury), **Xanh SM Bike** (xe ôm công nghệ bằng xe máy điện).<br>- **Giao nhận hàng hóa:** **Xanh Express** (giao hàng nhanh bằng xe máy điện).<br>- **Nền tảng & cho thuê:** **Green SM Platform** (kết nối đối tác tài xế sở hữu xe VinFast), cho thuê xe điện tự lái/có lái, đưa đón sân bay & gói doanh nghiệp. |
| **Vinschool** | Cung cấp dịch vụ giáo dục phổ thông liên cấp từ Mầm non đến THPT (K-12) theo mô hình không vì lợi nhuận, kết hợp chuẩn quốc tế và bản sắc Việt Nam. | - **Bậc đào tạo:** Mầm non, Tiểu học, THCS và THPT.<br>- **Chương trình học:** Hệ Chuẩn Vinschool và Hệ Nâng cao (tích hợp chương trình quốc tế Cambridge).<br>- **Chương trình bổ trợ:** Chương trình phát triển tài năng (GATE), giáo dục công dân số, câu lạc bộ ngoại khóa và tư vấn du học. |

### 3.2. Các công ty con công nghệ & đơn vị mở rộng tiêu biểu khác

| Công ty / Đơn vị | Kinh doanh gì (Hoạt động chính) | Sản phẩm / Dịch vụ chính |
| :--- | :--- | :--- |
| **VinSmart Future (VSF)** *(thành lập 09/2025)* | Đơn vị công nghệ chiến lược xây dựng nền tảng công nghệ hợp nhất (hạ tầng, dữ liệu, AI, ứng dụng) cho toàn bộ hệ sinh thái Vingroup và đối tác. | - **Siêu ứng dụng V-App** (tích hợp "một chạm" Vinhomes, VinFast, Xanh SM, Vinpearl, Vinmec, Vinschool, tích điểm VPoint và trợ lý AI).<br>- Hạ tầng trung tâm dữ liệu, bảo mật, hệ thống định danh chung (SSO) và nền tảng AI/Big Data dùng chung. |
| **VinRobotics** | Nghiên cứu, phát triển, sản xuất và chuyển giao robot công nghiệp, robot thông minh và giải pháp tự động hóa quy trình sản xuất. | - Robot công nghiệp & nền tảng người máy thông minh phục vụ nhà máy, kho xưởng (ứng dụng tại VinFast và doanh nghiệp bên ngoài).<br>- Giải pháp tự động hóa tối ưu dây chuyền sản xuất. |
| **VinMotion** | Nghiên cứu và phát triển thế hệ robot hình người (Humanoid Robot) tích hợp **Physical AI** (AI vật lý). | - Dòng robot hình người đa năng thế hệ mới (*general-purpose humanoid robot*) định hướng ứng dụng trong dịch vụ, đời sống và sản xuất. |
| **VinBigData** | Nghiên cứu và cung cấp các giải pháp Trí tuệ nhân tạo (AI) và Dữ liệu lớn (Big Data) cho doanh nghiệp và người dùng cuối. | - Trợ lý ảo tiếng Việt **ViVi** (tích hợp trên xe VinFast), nền tảng AI đa nhận thức **VinBase**, giải pháp phân tích hình ảnh y tế thông minh. |
| **VinHMS** | Cung cấp giải pháp công nghệ và phần mềm chuyển đổi số chuyên sâu cho ngành khách sạn, du lịch và lưu trú. | - Hệ thống quản trị khách sạn toàn diện (**CiHMS** – PMS, quản lý đặt phòng, vận hành khách sạn/resort). |
| **VinCSS** | Nghiên cứu và cung cấp sản phẩm, dịch vụ an ninh mạng và xác thực mạnh cho doanh nghiệp. | - Giải pháp xác thực không mật khẩu (**Passwordless / FIDO2**), dịch vụ giám sát & bảo mật an ninh mạng cho doanh nghiệp và thiết bị IoT/ô tô. |
| **V-Green** | Đầu tư, xây dựng và vận hành mạng lưới hạ tầng trạm sạc xe điện công cộng tại Việt Nam và quốc tế. | - Hệ thống trạm sạc xe điện công cộng, mô hình nhượng quyền trạm sạc phục vụ xe VinFast và hạ tầng giao thông xanh. |
| **VinUni** | Giáo dục đại học tư thục tinh hoa, hoạt động không vì lợi nhuận (hợp tác chiến lược với ĐH Cornell & ĐH Pennsylvania). | - Chương trình đào tạo Đại học & Sau đại học (Kinh doanh & Quản trị, Kỹ thuật & Khoa học Máy tính, Khoa học Sức khỏe, Khoa học & Giáo dục Khai phóng). |
| **Vincom Retail** | Đầu tư, phát triển và quản lý vận hành hệ thống trung tâm thương mại bán lẻ lớn nhất Việt Nam. | - Hệ thống trung tâm thương mại: **Vincom Center, Vincom Mega Mall, Vincom Plaza, Vincom+** (cho thuê mặt bằng bán lẻ, ẩm thực, giải trí). |

### 3.3. Điểm đặc trưng của Hệ sinh thái Vingroup
- **Vòng đời khách hàng trọn vẹn:** Cư dân sống tại **Vinhomes**, di chuyển bằng **VinFast / Xanh SM**, con học tại **Vinschool / VinUni**, khám bệnh tại **Vinmec**, mua sắm tại **Vincom**, nghỉ dưỡng tại **Vinpearl** và kết nối số xuyên suốt qua **V-App (VinSmart Future)**.
- **Tối ưu dữ liệu & bán chéo (Cross-selling):** Tập khách hàng dùng chung định danh giúp cá nhân hóa trải nghiệm và giảm chi phí thu hút khách hàng mới (CAC).
- **Chuyển đổi Xanh (Green Transition):** **VinFast** (sản xuất xe) + **V-Green** (trạm sạc) + **GSM** (vận tải xanh) tạo vòng khép kín thúc đẩy giao thông thuần điện.

---

## Phần 4. Kết quả thực hành EDA, ML Pipeline & Error Analysis

### 4.1. Phát hiện chính từ EDA (`sample_data/vingroup_customer_churn.csv`)
- **Mất cân bằng nhãn:** Chỉ **10.8%** khách hàng rời bỏ (`is_churn = 1`) → ưu tiên `PR-AUC`, `ROC-AUC`, `Recall` và `F1-Score`.
- **Dữ liệu thiếu (Missing values):** ~5% ở `age` và `satisfaction_score` → xử lý bằng `SimpleImputer(strategy="median", add_indicator=True)`.
- **Outliers ở chi tiêu hằng tháng (`monthly_spend_vnd_m`):** Trung vị **17.0 triệu VND**, IQR từ **12.0–22.3 triệu**, có **7 outlier** trải từ **41.7 đến 130.4 triệu VND**.
- **Hiệu ứng gắn kết hệ sinh thái:** Khách hàng dùng **1–3 dịch vụ** có tỷ lệ churn **11.7% – 15.7%**, trong khi khách hàng dùng **≥ 4 dịch vụ** giảm mạnh xuống **0% – 2.1%**.

### 4.2. So sánh mô hình bằng 5-Fold Stratified Cross-Validation (Tập Train — 320 mẫu)

| Mô hình | CV ROC-AUC | CV PR-AUC | CV F1 | CV Recall | CV Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.866 | **0.526** | 0.436 | 0.648 | 0.330 |
| **Random Forest** | **0.879** | 0.514 | **0.456** | **0.733** | **0.335** |

> Mô hình **Logistic Regression (Baseline)** được chọn theo tiêu chí `CV PR-AUC` cao nhất để đánh giá cuối cùng trên tập Test.

### 4.3. Kết quả đánh giá cuối cùng trên tập Test (80 mẫu — 9 ca Churn)

- **ROC-AUC:** `0.941` | **PR-AUC:** `0.588`
- **Lớp 1 (Churn):** Precision = `0.467` | Recall = `0.778` (bắt đúng 7/9 khách rời bỏ) | F1 = `0.583`
- **Lớp 0 (Không Churn):** Precision = `0.969` | Recall = `0.887` | F1 = `0.926`

### 4.4. Phân tích lỗi (Error Analysis) & Hướng cải thiện
- **Nguyên nhân sai số chính:** Cả 5 trường hợp sai nặng nhất trên tập Test đều là **False Positive** (`y_true = 0`, `y_pred = 1` với xác suất `0.758 – 0.993`):
  1. `class_weight="balanced"` kết hợp ngưỡng `0.5` ưu tiên **Recall** cao nên đánh đổi bằng việc báo nhầm nhiều hơn.
  2. Các khách bị báo nhầm thực tế đều có hồ sơ rủi ro cao (chỉ dùng `1–2` dịch vụ, phát sinh `2–5` ticket khiếu nại trong 90 ngày, điểm hài lòng `2.8–3.6`), nhưng tại thời điểm chụp dữ liệu họ vẫn ở lại.
  3. Cỡ mẫu tập Test còn nhỏ (80 mẫu, chỉ có 9 ca churn) nên `Precision` biến động mạnh theo từng mẫu.
- **Hướng cải thiện tiếp theo:**
  1. Tinh chỉnh **Decision Threshold** (ví dụ nâng lên `0.65–0.70`) và hiệu chỉnh xác suất (**Probability Calibration**).
  2. Biến đổi `log1p` hoặc Winsorization cho cột `monthly_spend_vnd_m` để giảm ảnh hưởng outlier lên mô hình tuyến tính.
  3. Thu thập thêm dữ liệu và đặc trưng hành vi gần nhất (xu hướng giảm tần suất sử dụng trong 30 ngày qua).
