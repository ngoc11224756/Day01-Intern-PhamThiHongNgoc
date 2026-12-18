# Báo cáo Ngày 01 — Thực tập (Day 01 Intern Report)

- **Người thực hiện:** Phạm Thị Hồng Ngọc
- **Repository:** `Day01-Intern-PhamThiHongNgoc`
- **Ngày thực hiện:** 18/12/2026

---

## 1. Mục tiêu công việc Ngày 01

1. Khởi tạo cấu trúc repository chuẩn dự án Data Science / Machine Learning (`docs/`, `notebooks/`, `src/`, `sample_data/`, `pyproject.toml`, `README.md`).
2. Ôn tập và hệ thống hóa kiến thức nền tảng Machine Learning: quy trình ML Pipeline chống Data Leakage, bản đồ thuật toán Supervised/Unsupervised và 3 trụ cột kiểm soát chất lượng mô hình.
3. Tìm hiểu tổng quan Tập đoàn **Vingroup** và 6 đơn vị thành viên trọng điểm (**Vinhomes, VinFast, Vinpearl, Vinmec, GSM, Vinschool**).
4. Xây dựng ví dụ thực hành end-to-end (EDA → Preprocessing → Modeling → Evaluation → Error Analysis) trên bài toán dự đoán rời bỏ khách hàng (**Customer Churn**) trong hệ sinh thái Vingroup.

---

## 2. Kết quả triển khai Repository

| Thành phần | Đường dẫn | Nội dung chính |
| :--- | :--- | :--- |
| Tài liệu lý thuyết ML | `docs/01_ml_fundamentals.md` | 6 bước ML Pipeline, bảng so sánh thuật toán, Bias–Variance, Metrics & Imbalanced Data. |
| Tài liệu tìm hiểu Vingroup | `docs/02_vingroup_overview.md` | 3 trụ cột chiến lược Vingroup, sản phẩm/dịch vụ của 6 đơn vị thành viên và tính liên kết hệ sinh thái. |
| Dữ liệu mẫu | `sample_data/vingroup_customer_churn.csv` | 400 bản ghi mô phỏng khách hàng hệ sinh thái Vingroup (`is_churn` mất cân bằng 10.8%, ~5% missing, ~2% outlier). |
| Mã nguồn core | `src/pipeline.py` | Pipeline `scikit-learn` chống Data Leakage (`Stratified Split`, `ColumnTransformer`, 5-Fold CV, Test Evaluation, Error Analysis). |
| Notebook EDA | `notebooks/01_eda_and_ml_pipeline.ipynb` | Phân tích khám phá, trực quan hóa phân phối & tỷ lệ churn, chạy thử mô hình và phân tích lỗi. |
| Cấu hình dự án | `pyproject.toml`, `README.md`, `.gitignore` | Khai báo dependencies chuẩn PEP 621 và hướng dẫn cài đặt. |

---

## 3. Tóm tắt kết quả tìm hiểu hệ sinh thái Vingroup

**Vingroup (`VIC`)** vận hành theo mô hình hệ sinh thái khép kín (**All-in-One**) gồm 3 trụ cột (*Công nghệ – Công nghiệp*, *Thương mại – Dịch vụ*, *Thiện nguyện xã hội*):

| Công ty / Đơn vị | Kinh doanh gì (Hoạt động chính) | Sản phẩm / Dịch vụ chính |
| :--- | :--- | :--- |
| **Vinhomes** | Đầu tư, phát triển, mở bán/chuyển nhượng và quản lý vận hành bất động sản nhà ở phức hợp quy mô đại đô thị trên toàn quốc. | - **Đại đô thị phức hợp:** Vinhomes Ocean Park (1, 2, 3), Vinhomes Smart City, Vinhomes Grand Park, Vinhomes Royal Island...<br>- **Bất động sản nhà ở:** Căn hộ chung cư (Sapphire, Ruby, Diamond), biệt thự, nhà liền kề, shophouse.<br>- **Dịch vụ vận hành:** Quản lý khu đô thị thông minh, an ninh, tiện ích cư dân (ứng dụng *Vinhomes Resident*). |
| **VinFast** | Nghiên cứu, thiết kế, sản xuất và kinh doanh các phương tiện giao thông thuần điện tại Việt Nam và thị trường quốc tế (Bắc Mỹ, châu Âu, châu Á). | - **Ô tô điện:** VF 3 (mini-SUV), VF 5, VF 6, VF 7, VF 8, VF 9, VF e34 và dòng xe dịch vụ *Green* (Minio/Herio/Nerio/Limo Green).<br>- **Xe máy điện:** Evo 200, Feliz S, Klara S, Vento S, Theon S, Motio...<br>- **Phương tiện & giải pháp khác:** Xe buýt điện (`VinBus`), xe đạp điện trợ lực (`VF DrgnFly`), giải pháp pin & hạ tầng trạm sạc. |
| **Vinpearl** | Kinh doanh dịch vụ du lịch, lưu trú nghỉ dưỡng, tổ chức hội nghị và vận hành khu vui chơi giải trí tiêu chuẩn 5 sao tại các điểm du lịch trọng điểm. | - **Khách sạn & Resort:** Hệ thống *Vinpearl Resort, Vinpearl Luxury, Vinpearl Wonderworld* (Phú Quốc, Nha Trang, Đà Nẵng – Nam Hội An, Hạ Long...).<br>- **Vui chơi giải trí:** Công viên chủ đề **VinWonders**, công viên bảo tồn động vật bán hoang dã **Vinpearl Safari**.<br>- **Dịch vụ cao cấp khác:** Sân golf (**Vinpearl Golf**), trung tâm hội nghị (**Vinpearl Convention Center**), **Akoya Spa**. |
| **Vinmec** | Cung cấp dịch vụ y tế, khám chữa bệnh chất lượng cao theo chuẩn quốc tế (JCI), kết hợp nghiên cứu y học và đào tạo (hoạt động theo định hướng không vì lợi nhuận). | - **Cơ sở y tế:** Hệ thống Bệnh viện Đa khoa Quốc tế Vinmec và phòng khám đa khoa quốc tế tại các thành phố lớn.<br>- **Khám chữa bệnh chuyên sâu:** Tim mạch, Ung bướu, Sản phụ khoa – Thai sản trọn gói, Nhi khoa, Chấn thương chỉnh hình & Y học thể thao.<br>- **Y học công nghệ cao:** Lưu trữ & trị liệu tế bào gốc, giải mã gen, các gói khám sức khỏe tổng quát. |
| **GSM (*Xanh SM / Green SM*)** | Kinh doanh dịch vụ vận tải hành khách, giao nhận hàng hóa và cho thuê phương tiện thuần điện 100% xe VinFast (do Chủ tịch Phạm Nhật Vượng sáng lập, gắn kết trực tiếp với hệ sinh thái Vingroup). | - **Vận tải hành khách:** **Xanh SM Taxi** (ô tô điện tiêu chuẩn & Luxury), **Xanh SM Bike** (xe ôm công nghệ bằng xe máy điện).<br>- **Giao nhận hàng hóa:** **Xanh Express** (giao hàng nhanh bằng xe máy điện).<br>- **Nền tảng & cho thuê:** **Green SM Platform** (kết nối đối tác tài xế sở hữu xe VinFast), cho thuê xe điện tự lái/có lái, đưa đón sân bay & gói doanh nghiệp. |
| **Vinschool** | Kinh doanh/cung cấp dịch vụ giáo dục phổ thông liên cấp từ Mầm non đến THPT (K-12) theo mô hình không vì lợi nhuận, kết hợp chuẩn quốc tế và bản sắc Việt Nam. | - **Bậc đào tạo:** Mầm non, Tiểu học, THCS và THPT.<br>- **Chương trình học:** Hệ Chuẩn Vinschool và Hệ Nâng cao (tích hợp chương trình quốc tế Cambridge).<br>- **Chương trình bổ trợ:** Chương trình phát triển tài năng (GATE), giáo dục công dân số, câu lạc bộ ngoại khóa và tư vấn du học. |

### 3.1. Các công ty con công nghệ & đơn vị mở rộng tiêu biểu khác

Bên cạnh 6 đơn vị trọng điểm theo yêu cầu ban đầu, hệ sinh thái Vingroup còn mở rộng mạnh sang mảng công nghệ lõi, robot, hạ tầng xanh và thương mại – giáo dục đại học:

| Công ty / Đơn vị | Kinh doanh gì (Hoạt động chính) | Sản phẩm / Dịch vụ chính |
| :--- | :--- | :--- |
| **VinSmart Future (VSF)** | Đơn vị công nghệ chiến lược xây dựng nền tảng công nghệ hợp nhất (hạ tầng, dữ liệu, AI, ứng dụng) cho toàn bộ hệ sinh thái Vingroup và đối tác. | - **Siêu ứng dụng V-App** (tích hợp "một chạm" Vinhomes, VinFast, Xanh SM, Vinpearl, Vinmec, Vinschool, tích điểm VPoint và trợ lý AI).<br>- Hạ tầng trung tâm dữ liệu, bảo mật, hệ thống định danh chung (SSO) và nền tảng AI/Big Data dùng chung. |
| **VinRobotics** | Nghiên cứu, phát triển, sản xuất và chuyển giao robot công nghiệp, robot thông minh và giải pháp tự động hóa quy trình sản xuất. | - Robot công nghiệp & nền tảng người máy thông minh phục vụ nhà máy, kho xưởng (ứng dụng tại VinFast và doanh nghiệp bên ngoài).<br>- Giải pháp tự động hóa tối ưu dây chuyền sản xuất. |
| **VinMotion** | Nghiên cứu và phát triển thế hệ robot hình người (Humanoid Robot) tích hợp **Physical AI** (AI vật lý). | - Dòng robot hình người đa năng thế hệ mới (*general-purpose humanoid robot*) định hướng ứng dụng trong dịch vụ, đời sống và sản xuất. |
| **VinBigData** | Nghiên cứu và cung cấp các giải pháp Trí tuệ nhân tạo (AI) và Dữ liệu lớn (Big Data) cho doanh nghiệp và người dùng cuối. | - Trợ lý ảo tiếng Việt **ViVi** (tích hợp trên xe VinFast), nền tảng AI đa nhận thức **VinBase**, giải pháp phân tích hình ảnh y tế thông minh. |
| **VinHMS** | Cung cấp giải pháp công nghệ và phần mềm chuyển đổi số chuyên sâu cho ngành khách sạn, du lịch và lưu trú. | - Hệ thống quản trị khách sạn toàn diện (**CiHMS** – PMS, quản lý đặt phòng, vận hành khách sạn/resort). |
| **VinCSS** | Nghiên cứu và cung cấp sản phẩm, dịch vụ an ninh mạng và xác thực mạnh cho doanh nghiệp. | - Giải pháp xác thực không mật khẩu (**Passwordless / FIDO2**), dịch vụ giám sát & bảo mật an ninh mạng cho doanh nghiệp và thiết bị IoT/ô tô. |
| **V-Green** | Đầu tư, xây dựng và vận hành mạng lưới hạ tầng trạm sạc xe điện công cộng tại Việt Nam và quốc tế. | - Hệ thống trạm sạc xe điện công cộng, mô hình nhượng quyền trạm sạc phục vụ xe VinFast và hạ tầng giao thông xanh. |
| **VinUni** | Giáo dục đại học tư thục tinh hoa, hoạt động không vì lợi nhuận (hợp tác chiến lược với ĐH Cornell & ĐH Pennsylvania). | - Chương trình đào tạo Đại học & Sau đại học (Kinh doanh & Quản trị, Kỹ thuật & Khoa học Máy tính, Khoa học Sức khỏe, Khoa học & Giáo dục Khai phóng). |
| **Vincom Retail** | Đầu tư, phát triển và quản lý vận hành hệ thống trung tâm thương mại bán lẻ lớn nhất Việt Nam. | - Hệ thống trung tâm thương mại: **Vincom Center, Vincom Mega Mall, Vincom Plaza, Vincom+** (cho thuê mặt bằng bán lẻ, ẩm thực, giải trí). |

---

## 4. Kết quả thực hành EDA & Mô hình Machine Learning

### 4.1. Phát hiện chính từ EDA (`sample_data/vingroup_customer_churn.csv`)
- **Mất cân bằng nhãn:** Chỉ **10.8%** khách hàng rời bỏ (`is_churn = 1`) → không dùng `Accuracy` mà ưu tiên `PR-AUC`, `ROC-AUC`, `Recall` và `F1-Score`.
- **Dữ liệu thiếu (Missing values):** ~5% ở `age` và `satisfaction_score` → xử lý bằng `SimpleImputer(strategy="median", add_indicator=True)` để giữ lại thông tin bị thiếu.
- **Outliers ở chi tiêu hằng tháng (`monthly_spend_vnd_m`):** Trung vị **17.0 triệu VND**, IQR từ **12.0–22.3 triệu**, có **7 outlier** trải từ **41.7 đến 130.4 triệu VND**.
- **Hiệu ứng gắn kết hệ sinh thái:** Khách hàng dùng **1–3 dịch vụ** có tỷ lệ churn **11.7% – 15.7%**, trong khi khách hàng dùng **≥ 4 dịch vụ** giảm mạnh xuống **0% – 2.1%**.

### 4.2. So sánh mô hình bằng 5-Fold Stratified Cross-Validation (Tập Train — 320 mẫu)

| Mô hình | CV ROC-AUC | CV PR-AUC | CV F1 | CV Recall | CV Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.866 | **0.526** | 0.436 | 0.648 | 0.330 |
| **Random Forest** | **0.879** | 0.514 | **0.456** | **0.733** | **0.335** |

> Mô hình **Logistic Regression (Baseline)** được chọn theo tiêu chí `CV PR-AUC` cao nhất để đánh giá cuối cùng trên tập Test.

### 4.3. Kết quả đánh giá cuối cùng trên tập Test (80 mẫu — 9 ca Churn)

- **ROC-AUC:** `0.941`
- **PR-AUC:** `0.588`
- **Lớp 1 (Churn):** Precision = `0.467` | Recall = `0.778` (bắt đúng 7/9 khách rời bỏ) | F1 = `0.583`
- **Lớp 0 (Không Churn):** Precision = `0.969` | Recall = `0.887` | F1 = `0.926`

### 4.4. Phân tích lỗi (Error Analysis) & Hướng cải thiện
- **Nguyên nhân sai số chính:** Cả 5 trường hợp sai nặng nhất trên tập Test đều là **False Positive** (`y_true = 0`, `y_pred = 1` với xác suất `0.758 – 0.993`).
  1. Do sử dụng `class_weight="balanced"` kết hợp ngưỡng mặc định `0.5`, mô hình ưu tiên **Recall** cao (không bỏ sót khách sắp rời bỏ) nên chấp nhận báo nhầm nhiều hơn.
  2. Các khách hàng bị báo nhầm thực tế đều có hồ sơ rủi ro cao (chỉ dùng `1–2` dịch vụ, phát sinh `2–5` ticket khiếu nại trong 90 ngày, điểm hài lòng `2.8–3.6`), nhưng tại thời điểm quan sát họ vẫn chưa rời bỏ.
  3. Kích thước tập dữ liệu còn nhỏ (400 dòng, tập Test chỉ có 9 ca dương tính) nên `Precision` nhạy cảm với từng mẫu đoán nhầm.
- **Hướng cải thiện tiếp theo:**
  1. Tinh chỉnh **Decision Threshold** (ví dụ nâng lên `0.65–0.70`) và hiệu chỉnh xác suất (**Probability Calibration**) để cân bằng giữa chi phí CSKH (`Precision`) và tỷ lệ giữ chân (`Recall`).
  2. Xử lý outlier cột `monthly_spend_vnd_m` bằng biến đổi `log1p` hoặc Winsorization trước khi đưa vào mô hình tuyến tính.
  3. Thu thập thêm dữ liệu và đặc trưng theo chuỗi thời gian (xu hướng giảm tần suất sử dụng 30 ngày gần nhất).
