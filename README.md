# Phân Lớp Văn Bản Tiếng Việt sử dụng Pre-trained Word Embedding 🇻🇳

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![NLP](https://img.shields.io/badge/NLP-Vietnamese-green)

Dự án này thực hiện các thí nghiệm so sánh hiệu quả của các bộ tách từ (Tokenizer) và các mô hình nhúng từ (Pre-trained Word Embeddings) khác nhau trên bài toán phân tích phản hồi sinh viên.

## 📂 Thông tin dự án
* **Môn học:** Xử lý ngôn ngữ tự nhiên cho Khoa học dữ liệu (DS310)
* **Bộ dữ liệu:** [UIT-VSFC]([https://github.com/uit-nlp/uit-vsfc](https://nlp.uit.edu.vn/datasets)) (Vietnamese Students’ Feedback Corpus).
* **Mục tiêu:**
    1.  **Sentiment Analysis:** Phân loại cảm xúc (Tích cực, Tiêu cực, Trung tính).
    2.  **Topic Classification:** Phân loại chủ đề (Giảng viên, Đào tạo, CSVC, Khác).

## 🗂 Cấu trúc Repository
```text
├── Bai1_uit-vsfc.ipynb       # Notebook bài toán Phân tích cảm xúc (Sentiment)
├── Bai2_uit-vsfc_topic.ipynb # Notebook bài toán Phân loại chủ đề (Topic)
├── BTTH1.pdf                 # Đề bài chi tiết
└── README.md                 # Báo cáo tổng quan (File này)
````

## ⚙️ Cấu hình Thí nghiệm

### Kiến trúc Mô hình (Shallow Neural Network)

Mô hình đơn giản gồm 2 lớp huấn luyện được:

1.  **Input:** Sequence length = 100.
2.  **Embedding Layer:** \* *Baseline:* Khởi tạo ngẫu nhiên.
      * *Pre-trained:* Sử dụng trọng số từ W2V/ELMO, fine-tune (`trainable=True`).
3.  **Flatten Layer.**
4.  **Dense Layer (Output):** Softmax activation (3 class cho Sentiment, 4 class cho Topic).

### Siêu tham số (Hyperparameters)

  * Batch Size: `128`
  * Epochs: `30`
  * Optimizer: `Adam (lr=0.001)`
  * Loss: `Categorical Crossentropy`

-----

## 📊 Kết quả Thí nghiệm 1: Sentiment Analysis

### 1\. So sánh Tokenizers (Bộ tách từ)

Thử nghiệm trên câu: *"Tôi học sinh học rất vui với bao bạn bè và thầy cô\!"*

| Tokenizer | Kết quả tách | Nhận xét | Vocab Size |
| :--- | :--- | :--- | :--- |
| **PyVi** | `Tôi học_sinh_học ...` | Gom nhầm "học sinh học". | 3,706 |
| **Underthesea** | `Tôi học_sinh_học ...` | Gom nhầm "học sinh học", bắt tốt "thầy cô". | 4,011 |
| **VnCoreNLP** | `Tôi học_sinh học ...` | **Tách gần đúng ngữ nghĩa.** | 3,657 |

### 2\. Các bộ Pre-trained Embedding

| Tên bộ | Dims | Nguồn dữ liệu | Link tải |
| :--- | :--- | :--- | :--- |
| **W2V\_ner** | 300 | Tin tức, Báo chí | [Download](https://drive.google.com/file/d/1LHaZ8LXxteHzod42naqJZYCwwq5mI9aL/view) |
| **ELMO\_ner** | 1024 | Tin tức, Báo chí | [Download](https://drive.google.com/file/d/1zDaSD8NsZNXGyd9iVOxTcb7CP61Ixo-r/view) |
| **ELMO\_aivivn** | 1024 | Mạng xã hội | [Download](https://drive.google.com/file/d/1jVJtF0f6SbtUd-t3bnywP6mFnz0QXPIx/view) |

### 3\. Bảng xếp hạng hiệu năng (Test Set)

**Trường hợp 1: Không dùng Pre-trained (Baseline)**

  * **Best:** PyVi (Macro F1: **0.7289**)

**Trường hợp 2: Có dùng Pre-trained (Top Results)**

| Rank | Embedding | Tokenizer | Dims | Coverage | Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 🥇 | **ELMO\_AIVIVN** | **Underthesea** | 1024 | 58.9% | 0.8714 | **0.7391** |
| 🥈 | ELMO\_AIVIVN | PyVi | 1024 | 66.4% | **0.8765** | 0.7313 |
| 🥉 | W2V\_NER | VnCoreNLP | 300 | **71.2%** | 0.8746 | 0.7266 |
| 4 | W2V\_NER | PyVi | 300 | 68.6% | 0.8623 | 0.7260 |

> **Nhận xét:** Bộ **ELMO\_AIVIVN** (train trên social media) kết hợp với **Underthesea** cho kết quả tốt nhất, vượt qua baseline. Điều này cho thấy sự tương đồng về miền dữ liệu (Domain) quan trọng hơn độ phủ từ vựng.

-----

## 📈 Kết quả Thí nghiệm 2: Topic Classification

Bài toán phân loại 4 chủ đề: *Giảng viên, Chương trình ĐT, Cơ sở vật chất, Khác*.

| Rank | Embedding | Tokenizer | Dims | Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 🥇 | **W2V\_NER** | **Underthesea** | 300 | **0.8557** | **0.7359** |
| 🥈 | ELMO\_NER | VnCoreNLP | 1024 | 0.8395 | 0.7253 |
| 🥉 | W2V\_NER | PyVi | 300 | 0.8282 | 0.7027 |

> **Nhận xét:** Với bài toán chủ đề, bộ **W2V\_NER** (train trên báo chí) lại hoạt động hiệu quả hơn. Lý do là bài toán chủ đề dựa nhiều vào các danh từ/thực thể (Entity) mà bộ NER nắm bắt rất tốt.

-----

## 🏆 Kết luận Chung

1.  **Tầm quan trọng của Domain:** Không có bộ Embedding nào tốt nhất cho mọi tác vụ.
      * **Sentiment:** Cần embedding hiểu ngôn ngữ đời thường/cảm thán (AIVIVN).
      * **Topic:** Cần embedding hiểu thực thể/danh từ (NER).
2.  **Tokenizer:** **Underthesea** cho thấy sự ổn định và hiệu quả cao trên cả 2 bài toán khi chọn đúng bộ Embedding đi kèm.
3.  **VnCoreNLP:** Mặc dù tách từ rất chuẩn ngữ pháp và có độ phủ từ vựng cao nhất, nhưng đôi khi tạo ra các từ ghép quá chi tiết, không khớp với từ điển của các bộ Embedding có sẵn, dẫn đến hiệu năng thấp hơn mong đợi ở một số trường hợp.

-----

*Thực hiện bởi: Lương Đắc Nguyên*
