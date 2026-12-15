# Vietnamese Traditional Medicine Knowledge Assistant (Multimodal Advanced RAG)

> 🇻🇳 *Scroll down for the full Vietnamese documentation.*

**Live Demo:** [https://chatbot-y-hoc-co-truyen.streamlit.app/](https://chatbot-y-hoc-co-truyen.streamlit.app/)

A domain-specific **Multimodal Advanced RAG** question-answering system built on a digitized corpus of **4,136 pages** from 5 authoritative Vietnamese Traditional Medicine textbooks and Ministry of Health clinical guidelines. Supports **text, voice, and prescription image/PDF queries** with strict context grounding and page-level source citations to minimize LLM hallucination.

### Key Highlights & Data Pipeline
- **Automated OCR & Data Integrity Pipeline:** Built an end-to-end extraction pipeline combining **PyMuPDF** and **EasyOCR** with Regex denoising to digitize 4,136 scanned/PDF pages into structured JSON while preserving 100% data integrity.
- **Two-Stage Semantic Retrieval:** Combines dense vector search (**ChromaDB** + `vietnamese-bi-encoder`) with **Cross-Encoder Reranking** (`BAAI/bge-reranker-v2-m3`) and book-level metadata filtering.
- **Multimodal & Grounded Generation:** Integrates **Gemini 2.5 Flash** with strict grounding prompts, interactive Top-K/reranker controls on Streamlit, and automated book/page citations.

### Quantitative Evaluation (20-Query Domain Benchmark)
| System Configuration | Metric | Result | Impact |
| :--- | :---: | :---: | :--- |
| Baseline RAG (Vector Search Only) | Recall@5 | 26.7% (4/15) | Prone to Sino-Vietnamese term confusion |
| **Reranked RAG (+ BGE-M3 Cross-Encoder)** | **Recall@5** | **53.3% (8/15)** | **2× retrieval accuracy improvement** |
| Out-of-Corpus Hallucination Guard | Mean Rerank Score | **0.432 vs. 0.037** | **>11× separation** between in-book & trap queries |

### Repository Structure
```text
chatbot_rag_thuoc_co_truyen/
├── app.py                # Main Streamlit Web App & Multimodal RAG pipeline
├── requirements.txt      # Python dependencies
├── data/                 # 4,136-page corpus, cleaned JSON files & ChromaDB vector store
└── tools_and_tests/      # Batch OCR, Regex cleaning, vector DB builder & RAG test scripts
```

### Quick Start
```bash
pip install -r requirements.txt
# Create a .env file with: GOOGLE_API_KEY="your_api_key_here"
streamlit run app.py
```

---

# Trợ Lý Ảo Tra Cứu Y Học Cổ Truyền Việt Nam (Multimodal Advanced RAG)

🌐 **Trải nghiệm trực tiếp (Live Demo):** [https://chatbot-y-hoc-co-truyen.streamlit.app/](https://chatbot-y-hoc-co-truyen.streamlit.app/)

Hệ thống **Trợ lý ảo Tra cứu Y học Cổ truyền Việt Nam** là ứng dụng Hỏi – Đáp (Q&A) chuyên ngành đa phương thức áp dụng kiến trúc **Advanced RAG (Retrieval-Augmented Generation)**. Hệ thống hỗ trợ truy vấn bằng **văn bản, giọng nói và phân tích hình ảnh/PDF đơn thuốc** dựa trên kho tri thức chuẩn hóa gồm **4.136 trang** tài liệu Đông y và phác đồ y tế, giúp giảm thiểu tối đa hiện tượng "ảo giác" (hallucination) của mô hình ngôn ngữ lớn (LLM).

## Kho Tri Thức Đóng (Knowledge Base – 4.136 trang)

1. **Hướng dẫn chẩn đoán và điều trị bệnh** – Bộ Y tế (2020) *(Văn bản phác đồ y tế chuẩn Đông – Tây y kết hợp)*.
2. **Toa thuốc Đông y cổ truyền Việt Nam** – Bác sĩ Nguyễn Văn Hưởng *(Sách phương tễ và kinh nghiệm lâm sàng)*.
3. **Những bài thuốc tâm huyết của 800 danh y** *(Bách khoa bài thuốc cổ phương và nghiệm phương)*.
4. **Nam Dược Thần Hiệu** – Đại y thiền sư Tu Tĩnh *(Tài liệu y học cổ truyền Việt Nam kinh điển)*.
5. **Những cây thuốc và vị thuốc Việt Nam** – GS.TS. Đỗ Tất Lợi *(Bách khoa toàn thư dược liệu và vị thuốc Đông y)*.

## Tính Năng Nổi Bật

- **Tương tác đa phương thức (Multimodal Input):** Hỗ trợ nhập câu hỏi bằng văn bản, thu âm **giọng nói trực tiếp (Voice Input)** và tải lên **hình ảnh hoặc file PDF đơn thuốc** để trích xuất thông tin và đối chiếu dược liệu.
- **Số hóa dữ liệu dạng ảnh quét (Hybrid OCR & Cleaning Pipeline):** Kết hợp `PyMuPDF` và `EasyOCR` để bóc tách tiếng Việt từ sách cổ phương dạng scan, chuẩn hóa sang JSON và lọc nhiễu ký tự tự động bằng biểu thức chính quy (Regex).
- **Truy xuất ngữ nghĩa hai tầng (Two-Stage Retrieval):**
  - **Tầng 1 (Dense Vector Retrieval):** Sử dụng `vietnamese-bi-encoder` kết hợp `ChromaDB` để truy xuất các phân đoạn ứng viên theo bộ lọc đầu sách.
  - **Tầng 2 (Cross-Encoder Reranking):** Sử dụng mô hình `BAAI/bge-reranker-v2-m3` đánh giá sâu ngữ cảnh cặp *(câu hỏi – đoạn văn)* để tái xếp hạng và chọn lọc các phân đoạn liên quan nhất.
- **Tùy chỉnh cấu hình RAG trực quan trên UI:** Cho phép người dùng lọc theo từng đầu sách cụ thể, bật/tắt trực tiếp chế độ **Reranker (BGE-M3)** và điều chỉnh thanh trượt số lượng đoạn tài liệu truy xuất (**Top K**).
- **Quản lý phiên trò chuyện & Minh bạch nguồn gốc:** Lưu trữ nhiều luồng hội thoại trong phiên trình duyệt, kèm trích dẫn tên sách gốc và số trang tương ứng cho mỗi câu trả lời phục vụ kiểm chứng y khoa.

## Kiến Trúc Hệ Thống

```text
[Người dùng trên Streamlit Web App (Văn bản / Giọng nói / Ảnh & PDF đơn thuốc)]
                                       │
                                       ▼
[Bộ lọc cấu hình UI: Chọn đầu sách + Tùy chỉnh Top K + Bật/Tắt BGE-M3 Reranker]
                                       │
                                       ▼
[Vector Retriever (vietnamese-bi-encoder + ChromaDB)] ──► Truy xuất ứng viên
                                       │
                                       ▼
[Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)]   ──► Tái xếp hạng ngữ cảnh
                                       │
                                       ▼
[Strict Grounding Prompt Template] + [Gemini 2.5 Flash]
                                       │
                                       ▼
[Phản hồi kèm Cảnh báo Y tế & Trích dẫn số trang gốc trên trình duyệt]
```

## Kết Quả Đánh Giá Thực Nghiệm (Evaluation)

Hệ thống được kiểm thử trên kho dữ liệu **4.136 trang** với bộ **20 câu hỏi chuyên ngành** (15 câu truy xuất kiến thức có đáp án chuẩn trong sách và 5 câu bẫy ngoài phạm vi tài liệu):

| Cấu hình hệ thống | Chỉ số đánh giá | Kết quả | Ghi chú |
| :--- | :--- | :---: | :--- |
| **Baseline RAG** (Chỉ Vector Search) | `Recall@5` | `26,7%` (4/15) | Dễ nhầm lẫn các thuật ngữ Hán-Việt gần nghĩa |
| **Reranked RAG** (+ `BGE-M3 Reranker`) | `Recall@5` | **`53,3%`** (8/15) | **Tăng gấp 2 lần** độ chính xác tìm đúng trang gốc |
| **Phân tách nhiễu ngoài tài liệu** | Điểm Cross-Encoder TB | `0,432` vs `0,037` | Cách biệt **>11 lần** giữa câu trong sách và ngoài sách |

## Cấu Trúc Thư Mục Dự Án

```text
chatbot_rag_thuoc_co_truyen/
├── app.py                          # Giao diện chính Streamlit Web App & Multimodal RAG Pipeline
├── requirements.txt                # Danh sách thư viện phụ thuộc Python
├── README.md                       # Tài liệu hướng dẫn sử dụng và báo cáo kỹ thuật
├── data/                           # Thư mục lưu trữ Kho tài liệu & Cơ sở dữ liệu Vector
│   ├── chroma_db/                  # Cơ sở dữ liệu Vector ChromaDB (chroma.sqlite3)
│   ├── Hướng dẫn chẩn đoán và điều trị bệnh.pdf
│   ├── nam-duoc-than-hieu-pdf.pdf
│   ├── Những bài thuốc tâm huyết của 800 danh y.pdf
│   ├── nhung-cay-thuoc-va-vi-thuoc-viet-nam-vnras.pdf
│   ├── toa-thuoc-dong-y-co-truyen-viet-nam.pdf
│   ├── ket_qua_huong_dan_chan_doan.json
│   ├── ket_qua_ocr_*.json          # Kết quả bóc tách OCR thô dạng JSON
│   └── clean_*.json                # Dữ liệu JSON đã được làm sạch nhiễu bằng Regex
└── tools_and_tests/                # Phân hệ script số hóa, làm sạch & kiểm thử
    ├── .env.example                # File mẫu cấu hình API Key (GOOGLE_API_KEY)
    ├── build_vector_db.py          # Script đóng gói & xây dựng Vector Database ChromaDB
    ├── clean_ocr_all.py            # Script làm sạch nhiễu và chuẩn hóa file OCR
    ├── ocr_batch_scanned_pdfs.py   # Pipeline OCR quét hàng loạt tài liệu PDF Scan
    ├── ocr_full_800_danh_y.py      # Script chuyên dụng OCR toàn bộ sách 800 Danh Y
    ├── huong_dan_chan_doan.py      # Script xử lý dữ liệu Phác đồ Bộ Y tế
    ├── benchmark_800_danh_y.py     # Script đo đạc hiệu năng & tốc độ OCR
    ├── check_all_pdf.py            # Tool kiểm tra định dạng PDF (Native Text vs Scan)
    ├── interactive_rag_cli.py      # Chạy thử nghiệm RAG trên giao diện dòng lệnh (CLI)
    ├── test_clean_ocr.py           # Script kiểm thử chất lượng dữ liệu làm sạch
    ├── test_gemini_api.py          # Script kiểm tra kết nối API Gemini 2.5 Flash
    └── test_rag_pipeline.py        # Script kiểm thử luồng truy xuất tri thức RAG
```

## Hướng Dẫn Sử Dụng & Triển Khai Cục Bộ (Local Setup)

### 1. Sử dụng trực tuyến (Khuyên dùng)
Truy cập trực tiếp ứng dụng đã triển khai trên Streamlit Community Cloud tại:
👉 **[https://chatbot-y-hoc-co-truyen.streamlit.app/](https://chatbot-y-hoc-co-truyen.streamlit.app/)**

### 2. Cài đặt và chạy trên máy cá nhân (Localhost)
- **Yêu cầu môi trường:** Python `>= 3.10` (Khuyên dùng Anaconda).
- **Cài đặt thư viện:**
  ```bash
  pip install -r requirements.txt
  ```
- **Cấu hình API Key:** Tạo file `.env` tại thư mục gốc chứa khóa Gemini API:
  ```env
  GOOGLE_API_KEY="your_api_key_here"
  ```
- **Khởi chạy ứng dụng:**
  ```bash
  streamlit run app.py
  ```
  Trình duyệt sẽ tự động mở ứng dụng tại địa chỉ `http://localhost:8501`.

## Kịch Bản Kiểm Thử Đề Xuất (Sample Test Cases)

1. **Tra cứu ca bệnh đa triệu chứng:** *"Tôi bị đau đầu, cảm cúm, sổ mũi và tê bì chân tay. Trong tài liệu có bài thuốc nào hỗ trợ không?"*
2. **Tra cứu bài thuốc cụ thể:** *"Bài thuốc chữa hen suyễn trong sách Toa thuốc Đông y của bác sĩ Nguyễn Văn Hưởng gồm những vị gì và định lượng ra sao?"*
3. **Tra cứu công dụng vị thuốc:** *"Vị thuốc Ba Kích hoặc Cà Gai Leo có công dụng và liều dùng như thế nào theo tài liệu y học cổ truyền?"*
4. **Phân tích đơn thuốc đa phương thức:** Tải lên ảnh chụp hoặc file PDF đơn thuốc/bài thuốc để hệ thống nhận diện thành phần và đối chiếu công năng trong kho sách.

## Cảnh Báo Y Tế (Medical Disclaimer)

> **LƯU Ý QUAN TRỌNG:** Thông tin do Chatbot cung cấp được trích xuất từ các tài liệu Y học Cổ truyền và Phác đồ y tế phục vụ mục đích nghiên cứu học thuật và tham khảo. Hệ thống **KHÔNG** thay thế cho việc khám, chẩn đoán hoặc chỉ định điều trị trực tiếp từ bác sĩ chuyên khoa.
