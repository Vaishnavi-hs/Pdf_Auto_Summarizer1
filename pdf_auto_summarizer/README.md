# PDF Auto Summarizer

A complete, modular Python + Gradio multilingual PDF summarization, OCR, handwriting recognition, Q&A, quiz, flashcard, and export workspace supporting **English**, **Kannada (ಕನ್ನಡ)**, **Hindi (हिन्दी)**, **Tamil (தமிழ்)**, and **Telugu (తెలుగు)**.

## Key Features

- **Direct Workspace Entry:** Opens straight into the interactive PDF workspace with light/dark theme switching.
- **Efficient Hybrid Extraction (`PyMuPDF` + `Tesseract OCR` + `TrOCR`):**
  - Extracts selectable PDF text page-by-page using PyMuPDF first.
  - Detects scanned/image-based pages automatically and runs Tesseract OCR with OpenCV/Pillow preprocessing and orientation correction *only* where needed.
  - Lazy-loads Hugging Face **TrOCR** only when handwriting recognition is explicitly enabled, caching the model in memory and reporting script limitations honestly.
- **Hybrid Summarization (`Gemini AI` + Independent `Local NLP`):**
  - Uses the official Python `google-genai` SDK when `GEMINI_API_KEY` is configured (with configurable model and long-document chunking).
  - Runs completely offline without an API key via NLTK, Scikit-learn TF-IDF, and NetworkX TextRank, with automatic fallback if Gemini fails.
- **5 Built-In Multilingual Sample PDFs:** Real 3-page Unicode PDFs in English, Kannada, Hindi, Tamil, and Telugu loaded through the full pipeline.
- **Interactive Study Tools:** Grounded Document Q&A (Gemini AI or clearly labeled TF-IDF Local Document Retrieval), Multiple-Choice Quizzes with score grading, and Flip-Card Study Flashcards.
- **Unicode-Safe Exports:** Export summaries to **PDF** (ReportLab + bundled Noto Sans fonts), **DOCX** (`python-docx`), **TXT** (UTF-8), and download page-referenced extracted text.
- **Privacy & Hygiene:** Uploaded PDFs are processed in temporary session storage and deleted immediately after extraction; document contents are never logged.

## Project Structure

```text
pdf_auto_summarizer/
├── app.py                     # Gradio UI workspace & application entry point
├── requirements.txt           # Python package dependencies
├── .env.example               # Configurable environment variables (no secrets)
├── README.md                  # Setup & troubleshooting guide
├── backend/
│   ├── config.py              # Limits, language specs, font resolution, temp cleanup
│   ├── pdf_processor.py       # Document orchestration, SHA-256 caching, chunking
│   ├── text_extractor.py      # PyMuPDF validation & page-by-page extraction pipeline
│   ├── ocr_engine.py          # Tesseract OCR + OpenCV/Pillow preprocessing & OSD
│   ├── trocr_engine.py        # Lazy-loaded TrOCR handwriting engine & line segmenter
│   ├── language_detector.py   # Unicode script & langdetect language detection
│   ├── summarizer.py          # Hybrid Gemini -> Local NLP router & status tracking
│   ├── local_nlp.py           # Independent NLTK + TF-IDF + NetworkX TextRank engine
│   ├── gemini_service.py      # Official google-genai SDK wrapper with chunking
│   ├── document_qa.py         # Grounded Q&A + TF-IDF Local Document Retrieval
│   ├── quiz_generator.py      # MCQ quiz generation & automated score grading
│   ├── flashcard_generator.py # Study flashcard generation (definitions & concepts)
│   └── export_service.py      # ReportLab PDF, python-docx DOCX, and UTF-8 TXT exports
├── samples/                   # Real 3-page Unicode sample PDFs (5 languages)
│   ├── english/
│   ├── kannada/
│   ├── hindi/
│   ├── tamil/
│   └── telugu/
├── scripts/
│   └── generate_samples.py    # Reproducible sample PDF generator
├── assets/
│   └── fonts/                 # Bundled Noto Sans Regular/Bold Unicode TTF fonts
└── tests/                     # Automated pytest verification suite
```

---

## Python vs. External System Dependencies

| Type | Component | Purpose |
| :--- | :--- | :--- |
| **Python packages** (`requirements.txt`) | `gradio`, `pymupdf`, `pytesseract`, `Pillow`, `opencv-python-headless`, `transformers`, `torch`, `nltk`, `scikit-learn`, `networkx`, `google-genai`, `reportlab`, `python-docx`, `python-dotenv`, `langdetect`, `pytest` | Entire UI, PDF extraction, NLP, Gemini AI, TrOCR, exports, tests |
| **External system binary** | **Tesseract OCR** (`tesseract.exe` on Windows / `tesseract-ocr` on Linux) | Required for scanned-PDF printed OCR (`pytesseract` is only a Python wrapper) |
| **External language data** | `eng`, `kan`, `hin`, `tam`, `tel`, `osd` `.traineddata` files | Required inside Tesseract's `tessdata` directory for multilingual OCR & orientation detection |

---

## Step-by-Step Windows Setup Instructions

### 1. Install Python
1. Download **Python 3.11 or 3.12** (64-bit) from [https://www.python.org/downloads/windows/](https://www.python.org/downloads/windows/).
2. During installation, check **"Add python.exe to PATH"**.
3. Verify in PowerShell:
   ```powershell
   python --version
   pip --version
   ```

### 2. Create and Activate a Virtual Environment
```powershell
cd pdf_auto_summarizer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

### 3. Install Python Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(For CPU-only Windows machines without an NVIDIA GPU, you can install lightweight CPU PyTorch first:)*
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Download NLTK tokenizer and stopword data once:
```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### 4. Install Tesseract OCR on Windows
1. Download the official Windows installer from UB Mannheim:
   [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
2. Install to the default location: `C:\Program Files\Tesseract-OCR\`.
3. Add `C:\Program Files\Tesseract-OCR\` to your Windows System `PATH` (or set `TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"` in `.env`).
4. Verify in a new terminal:
   ```powershell
   tesseract --version
   ```

### 5. Install Tesseract Language Packs (English, Kannada, Hindi, Tamil, Telugu)
During the UB Mannheim installer, expand **Additional language data (download)** and select:
- **English** (`eng`)
- **Kannada** (`kan`)
- **Hindi** (`hin`)
- **Tamil** (`tam`)
- **Telugu** (`tel`)
- **Orientation and script detection** (`osd`)

Or manually download `.traineddata` files from [https://github.com/tesseract-ocr/tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) into `C:\Program Files\Tesseract-OCR\tessdata\`, then verify:
```powershell
tesseract --list-langs
```

*(On Ubuntu/Debian Linux, run: `sudo apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-kan tesseract-ocr-hin tesseract-ocr-tam tesseract-ocr-tel`.)*

### 6. TrOCR Model Setup (Optional — On-Demand Handwriting Recognition)
- TrOCR is **not** downloaded or loaded at startup.
- When you check **Enable TrOCR Handwriting Recognition** in the workspace, Transformers automatically downloads `microsoft/trocr-base-handwritten` (or `microsoft/trocr-small-handwritten` for lower RAM) into your local Hugging Face cache (`%USERPROFILE%\.cache\huggingface\`) and reuses it across sessions.
- To pre-cache it offline:
  ```powershell
  python -c "from transformers import TrOCRProcessor, VisionEncoderDecoderModel; TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten'); VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')"
  ```
- **Script Limitation:** Default `microsoft/trocr-*-handwritten` checkpoints recognize English/Latin handwriting. Regional Indic scripts are explicitly detected and reported instead of generating fabricated output.

### 7. Configure Optional Gemini API Key
Copy `.env.example` to `.env`:
```powershell
copy .env.example .env
```
Edit `.env` and add your Gemini API key if you want abstractive AI summarization and cross-language translation:
```env
GEMINI_API_KEY="your-actual-key-here"
GEMINI_MODEL="gemini-4-hydrogen"
```
Leave `GEMINI_API_KEY` empty to run entirely with the independent Local Python NLP engine.

### 8. Launch the Application
From inside `pdf_auto_summarizer/`:
```powershell
python app.py
```
Or from the repository root:
```powershell
python app.py
```
Open your browser at `http://127.0.0.1:7860` (or pass `--port 3000` to choose a custom port).

### 9. Run Automated Tests
```powershell
pytest pdf_auto_summarizer/tests -v
```

---

## Troubleshooting

- **`TesseractNotFoundError` / OCR unavailable:** Confirm `tesseract --version` works in your terminal, or set `TESSERACT_CMD` in `.env` to the full path of `tesseract.exe`.
- **Missing regional OCR pack (`kan`, `hin`, `tam`, `tel`):** Verify `tesseract --list-langs` lists the required code. Copy missing `<lang>.traineddata` files into `tessdata/`.
- **Gemini quota / network error (429 / timeout):** The app automatically switches to **Local NLP** and displays a clear fallback notice. No data is lost.
- **TrOCR high memory usage:** Set `TROCR_MODEL="microsoft/trocr-small-handwritten"` in `.env` for lower RAM consumption on CPU-only laptops.
- **Regional-language PDF export rendering:** Bundled Noto Sans Unicode TTF fonts are stored in `assets/fonts/`. Check the **Extracted Text & Status** tab to confirm all 5 Unicode fonts are verified.
