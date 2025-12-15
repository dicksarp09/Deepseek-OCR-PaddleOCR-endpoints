# Batch Processing Update

## ✅ Both endpoints now support multiple files!

### What Changed

Both `/deepseek_ocr` and `/paddleocr` endpoints now accept:
- **Multiple images** (JPEG, PNG)
- **Multiple PDFs** 
- **Mix of images and PDFs**

### New Response Format

```json
{
  "results": [
    {
      "text": "extracted text from file 1",
      "model": "model_name",
      "filename": "document1.pdf",
      "pages": [
        {
          "page": 1,
          "text": "page 1 text",
          "ocr_ms": 456.78,
          "detected_lines": 5,
          "error": null
        }
      ],
      "metrics": {
        "pdf_convert_ms": 123.45,
        "total_ocr_ms": 456.78,
        "total_ms": 580.23,
        "total_pages": 3,
        ...
      }
    },
    {
      "text": "extracted text from file 2",
      "filename": "image1.jpg",
      ...
    }
  ],
  "total_files": 2,
  "successful": 2,
  "failed": 0,
  "batch_total_ms": 1234.56
}
```

### Usage Examples

#### cURL - Multiple Files

```bash
# DeepSeek-OCR with multiple files
curl -X POST "https://your-url.modal.run/deepseek_ocr" \
  -F "files=@document1.pdf" \
  -F "files=@document2.pdf" \
  -F "files=@image1.jpg"

# PaddleOCR with multiple files and details
curl -X POST "https://your-url.modal.run/paddleocr?include_details=true" \
  -F "files=@document1.pdf" \
  -F "files=@image1.jpg" \
  -F "files=@image2.png"
```

#### Python - Batch Processing

```python
import requests

# Prepare multiple files
files = [
    ('files', ('doc1.pdf', open('doc1.pdf', 'rb'), 'application/pdf')),
    ('files', ('doc2.pdf', open('doc2.pdf', 'rb'), 'application/pdf')),
    ('files', ('img1.jpg', open('img1.jpg', 'rb'), 'image/jpeg')),
]

# DeepSeek-OCR
response = requests.post(
    'https://your-url.modal.run/deepseek_ocr',
    files=files
)

result = response.json()
print(f"Processed {result['total_files']} files")
print(f"Successful: {result['successful']}, Failed: {result['failed']}")

for file_result in result['results']:
    print(f"\n{file_result['filename']}:")
    print(f"  Pages: {file_result['metrics']['total_pages']}")
    print(f"  Text length: {file_result['metrics']['result_length_chars']}")
    print(f"  Processing time: {file_result['metrics']['total_ms']}ms")
```

### File Limits

| Type | Max Size | Max Pages (PDF) |
|------|----------|-----------------|
| Images | 10MB | N/A |
| PDFs | 20MB | No limit |

### Per-File Metrics

Each file in the results includes:
- `filename` - Original filename
- `text` - Combined text from all pages
- `pages` - Array of per-page results
- `metrics.pdf_convert_ms` - PDF conversion time (if PDF)
- `metrics.total_ocr_ms` - Total OCR time for all pages
- `metrics.total_pages` - Number of pages processed
- `metrics.total_detected_lines` - Total lines detected (PaddleOCR)

### Error Handling

Files that fail validation or processing are included in results with error details:

```json
{
  "results": [
    {
      "filename": "bad_file.txt",
      "text": "",
      "error": "Unsupported file type: text/plain"
    },
    {
      "filename": "too_large.pdf",
      "text": "",
      "error": "File too large. Maximum size is 20MB"
    }
  ],
  "total_files": 2,
  "successful": 0,
  "failed": 2
}
```

### Performance Tips

1. **Batch similar files** - Process multiple PDFs or images together
2. **Monitor batch_total_ms** - Total time for all files
3. **Check per-file metrics** - Identify slow files
4. **Use concurrent requests** - Modal handles concurrency automatically

### Updated Locust Test

```python
@task(10)
def batch_ocr_request(self):
    '''Send batch OCR request with multiple files'''
    files = [
        ('files', ('test1.jpg', self.test_image, 'image/jpeg')),
        ('files', ('test2.jpg', self.test_image, 'image/jpeg')),
        ('files', ('test3.jpg', self.test_image, 'image/jpeg')),
    ]
    
    with self.client.post(
        "/deepseek_ocr",
        files=files,
        catch_response=True
    ) as response:
        if response.status_code == 200:
            data = response.json()
            print(f"Batch processed {data['total_files']} files")
            print(f"Batch time: {data['batch_total_ms']:.2f}ms")
            response.success()
        else:
            response.failure(f"Got status code {response.status_code}")
```

---

**Both Modal files are updated and ready to deploy with batch processing support!**
