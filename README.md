# DeepSeek OCR Testing System

A production-ready OCR testing system for medical documents using the `deepseek-ai/DeepSeek-OCR` model. This system provides a simple FastAPI backend with a beautiful client UI for uploading and processing documents.

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Poppler (for PDF processing)

### Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install Poppler (Windows):**
   - Download from: https://github.com/oschwartz10612/poppler-windows/releases/
   - Extract and add `poppler/bin` to your PATH

   **Install Poppler (Linux/Mac):**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install poppler-utils
   
   # macOS
   brew install poppler
   ```

3. **Run the server:**
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

4. **Open the client:**
   - Open `client.html` in your browser
   - Or visit: `file:///path/to/client.html`

## 📋 Features

### Backend (`main.py`)

- **POST /ocr** - Process PDF or image documents
  - Accepts: PDF, PNG, JPEG
  - Max file size: 15MB
  - Max PDF pages: 20
  - Returns: Extracted text, confidence scores, page-by-page breakdown

- **GET /healthz** - Health check endpoint
  - Returns service status and model availability

- **GET /metrics** - Prometheus metrics
  - Request counts, latency, errors, system metrics

### Validation Layer

- ✅ File size limits (15MB default)
- ✅ MIME type validation
- ✅ PDF page count limits
- ✅ Image resolution checks
- ✅ Blank image detection
- ✅ Suspicious result flagging

### Error Handling

- ❌ Unsupported file formats → 400 error
- ❌ File too large → 413 error
- ❌ Corrupted PDFs → 400 error with helpful message
- ❌ Model unavailable → 503 error
- ❌ Processing timeout → 504 error
- ⚠️ Empty text → Warning in response

### Observability

**Metrics tracked:**
- `total_ocr_requests` - Total requests
- `ocr_success_total` - Successful operations
- `ocr_failure_total` - Failed operations (with reason labels)
- `ocr_request_latency_seconds` - Request latency histogram
- `ocr_page_latency_seconds` - Per-page processing time
- `ocr_empty_text_total` - Empty text results
- `corrupted_file_total` - Corrupted files
- `model_load_time_seconds` - Model initialization time
- `system_cpu_percent` - CPU usage
- `system_memory_percent` - Memory usage

**Structured logging:**
- JSON format with timestamp, service, job_id, step, duration, status
- No PHI/raw text in logs (security-conscious)

### Client UI (`client.html`)

- 🎨 Beautiful gradient design
- 📤 Drag-and-drop file upload
- ✅ Client-side validation
- 📊 Real-time results display
- 📄 Page-by-page breakdown
- 🎯 Confidence score badges
- ⚠️ Clear error messages

## 🔧 Configuration

Edit these variables in `main.py`:

```python
MAX_FILE_SIZE_MB = 15              # Maximum file size
MAX_PDF_PAGES = 20                 # Maximum PDF pages
MIN_IMAGE_WIDTH = 100              # Minimum image width
MIN_IMAGE_HEIGHT = 100             # Minimum image height
MIN_TEXT_LENGTH = 30               # Minimum text for suspicious check
MAX_PROCESSING_TIME_PER_PAGE = 30  # Timeout per page (seconds)
MAX_TOTAL_PROCESSING_TIME = 300    # Total timeout (seconds)
TEMP_UPLOAD_DIR = "./temp_uploads" # Upload storage directory
```

## 🤖 DeepSeek OCR Integration

**IMPORTANT:** The current implementation uses placeholder OCR logic. To integrate the actual DeepSeek-OCR model:

1. **Find the placeholder sections in `main.py`:**
   - Search for `# REPLACE THIS SECTION WITH ACTUAL DEEPSEEK OCR`
   - There are two sections: model loading and inference

2. **Replace model loading** (in `DeepSeekOCRModel.load_model()`):
   ```python
   from transformers import AutoProcessor, AutoModelForVision2Seq
   
   self.processor = AutoProcessor.from_pretrained("deepseek-ai/DeepSeek-OCR")
   self.model = AutoModelForVision2Seq.from_pretrained(
       "deepseek-ai/DeepSeek-OCR",
       torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
   ).to(self.device)
   ```

3. **Replace OCR inference** (in `DeepSeekOCRModel.run_ocr()`):
   ```python
   inputs = self.processor(images=image, return_tensors="pt").to(self.device)
   outputs = self.model.generate(**inputs, max_new_tokens=2048)
   text = self.processor.decode(outputs[0], skip_special_tokens=True)
   confidence = outputs.scores if hasattr(outputs, 'scores') else None
   ```

4. **Install additional dependencies** if needed:
   ```bash
   pip install accelerate sentencepiece
   ```

## 📊 Monitoring

### View Metrics

Visit http://localhost:8000/metrics to see Prometheus metrics:

```
# HELP total_ocr_requests Total OCR requests received
# TYPE total_ocr_requests counter
total_ocr_requests 42.0

# HELP ocr_request_latency_seconds OCR request latency in seconds
# TYPE ocr_request_latency_seconds histogram
ocr_request_latency_seconds_bucket{le="1.0"} 35.0
...
```

### Integrate with Prometheus

Add to your `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'deepseek-ocr'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
```

## 🧪 Testing

### Test with sample files:

1. **Single image:**
   - Upload a PNG or JPEG medical document
   - Check extracted text and confidence

2. **PDF document:**
   - Upload a multi-page PDF
   - Verify page-by-page results

3. **Error cases:**
   - Try uploading a file > 15MB
   - Try uploading an unsupported format
   - Upload a blank image

### Expected behavior:

- ✅ Valid files process successfully
- ❌ Invalid files return clear error messages
- ⚠️ Low-quality results show warnings
- 📊 Metrics update in real-time

## 📁 Project Structure

```
.
├── main.py              # FastAPI backend
├── client.html          # Client UI
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── temp_uploads/       # Temporary upload storage (created automatically)
```

## 🔒 Security Considerations

### Current implementation:
- ✅ File size limits
- ✅ MIME type validation
- ✅ No raw PHI in logs
- ✅ Structured error messages

### For production:
- 🔐 Add authentication (JWT, OAuth)
- 🔐 Add rate limiting
- 🔐 Use HTTPS
- 🔐 Implement RBAC
- 🔐 Add audit logging
- 🔐 Encrypt uploads at rest
- 🔐 Set specific CORS origins
- 🔐 Add input sanitization

## 🐛 Troubleshooting

### "Model not loaded" error:
- Check if model loading succeeded in startup logs
- Verify GPU/CUDA availability if using GPU
- Check memory availability

### "Failed to convert PDF":
- Ensure Poppler is installed and in PATH
- Verify PDF is not corrupted
- Check PDF page count < 20

### "Cannot connect to server":
- Verify server is running on port 8000
- Check firewall settings
- Ensure no other service is using port 8000

### Empty OCR results:
- Check image quality and resolution
- Verify image is not blank
- Check model is loaded correctly

## 📝 API Examples

### cURL

```bash
# Process a document
curl -X POST "http://localhost:8000/ocr" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@document.pdf"

# Health check
curl "http://localhost:8000/healthz"

# Metrics
curl "http://localhost:8000/metrics"
```

### Python

```python
import requests

# Upload file
with open('document.pdf', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/ocr',
        files={'file': f}
    )
    
result = response.json()
print(f"Extracted text: {result['extracted_text']}")
print(f"Processing time: {result['total_processing_time_ms']}ms")
```

## 📄 License

This is a testing system. Ensure compliance with your organization's policies and applicable regulations (HIPAA, GDPR, etc.) when processing medical documents.

## 🤝 Contributing

This is a minimal production-minded system. Suggested improvements:

- [ ] Add authentication and authorization
- [ ] Implement async processing for large files
- [ ] Add result caching
- [ ] Implement batch processing
- [ ] Add more detailed confidence metrics
- [ ] Create Docker deployment
- [ ] Add integration tests
- [ ] Implement result storage/retrieval

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review server logs for detailed error messages
3. Check Prometheus metrics for system health
4. Verify all dependencies are installed correctly
