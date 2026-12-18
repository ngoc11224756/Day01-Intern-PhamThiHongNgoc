# Day01-Intern-PhamThiHongNgoc

Repository lưu trữ mã nguồn, tài liệu, dữ liệu mẫu và các notebook phân tích dữ liệu khám phá (EDA).

## Cấu trúc thư mục

```text
Day01-Intern-PhamThiHongNgoc/
├── docs/               # Lưu trữ các tài liệu dự án
├── notebooks/          # Lưu trữ các notebook EDA
├── src/                # Lưu trữ mã nguồn core
├── sample_data/        # Lưu trữ các dữ liệu ví dụ
├── pyproject.toml      # Khai báo thông tin dự án và các dependencies
└── README.md           # Mô tả tổng quan repository
```

## Cài đặt môi trường

Yêu cầu Python >= 3.10.

```bash
# Tạo môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# Cài đặt các dependencies từ pyproject.toml
pip install -e .
```

Nếu dùng `uv`:

```bash
uv sync
```
