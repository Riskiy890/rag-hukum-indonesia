# Asisten Hukum Berbasis Hybrid RAG

Sistem tanya-jawab (*Retrieval-Augmented Generation*) untuk regulasi ketenagakerjaan dan Cipta Kerja Indonesia yang menggabungkan pencarian semantik (**FAISS + `BAAI/bge-m3`**) dan leksikal (**BM25Okapi**) dengan *Weighted Reciprocal Rank Fusion*, filter metadata, sitasi halaman otomatis, serta model **Llama 3.2 3B + LoRA**.

## Korpus Dokumen
| Dokumen | Kategori | Keterangan |
|---|---|---|
| UU Nomor 6 Tahun 2023 | Undang-Undang | 2.001 chunks |
| PP Nomor 5 Tahun 2021 | Peraturan Pemerintah | Perizinan Berusaha Berbasis Risiko |
| PP Nomor 35 Tahun 2021 | Peraturan Pemerintah | PKWT, Alih Daya, Waktu Kerja & PHK |
| PP Nomor 51 Tahun 2023 | Peraturan Pemerintah | Pengupahan |

Total: **1.949 halaman PDF** → **3.242 chunks** (`chunk_size=1000`, `chunk_overlap=200`).

## Arsitektur Pipeline
1. **Ingestion & Chunking**: `PyPDFDirectoryLoader` + `RecursiveCharacterTextSplitter` dengan metadata `document`, `category`, `year`, dan `page_number`.
2. **Hybrid Retrieval**:
   - Dense vector search: `FAISS` + `BAAI/bge-m3` (bobot `2.0`)
   - Sparse lexical search: `BM25Okapi` (bobot `1.0`)
   - Fusion: *Weighted Reciprocal Rank Fusion* (`rrf_k=60`) + filter metadata
3. **Generator**: `unsloth/Llama-3.2-3B-Instruct-unsloth-bnb-4bit` (NF4) + adapter PEFT [`kiyri/llama32-legal-lora`](https://huggingface.co/kiyri/llama32-legal-lora).
4. **Citation Formatter**: Menampilkan dokumen dan nomor halaman unik di setiap jawaban.

## Ringkasan Evaluasi
- Total pertanyaan uji: **10** pertanyaan hukum
- Rata-rata dokumen terambil: **4.2 dokumen/kueri**
- Rata-rata waktu respons: **35.26 detik** (Google Colab Tesla T4)

## Catatan Menjalankan
- Buka `rag_hukum_indonesia.ipynb` di **Google Colab (GPU T4)**.
- Simpan token Hugging Face sebagai Colab Secret bernama `HF_TOKEN`.
- Letakkan dokumen PDF regulasi di folder Google Drive yang sesuai (`PDF_FOLDER`).

## Penulis
**M Rizki, S.Kom** — [LinkedIn](https://www.linkedin.com/in/kiyri) · [Hugging Face](https://huggingface.co/kiyri)