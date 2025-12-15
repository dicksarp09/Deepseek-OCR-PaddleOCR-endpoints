"""
DeepSeek OCR Testing System - FastAPI Backend

QUICK START:
1. Install dependencies:
   pip install fastapi uvicorn python-multipart pillow pdf2image prometheus-client transformers torch

2. Install system dependency (Windows):
   Download and install poppler: https://github.com/oschwartz10612/poppler-windows/releases/
   Add poppler/bin to your PATH

3. Run the server:
   uvicorn main:app --reload --host 0.0.0.0 --port 8000

4. Open the client UI:
   Open client.html in your browser

5. Access metrics:
   http://localhost:8000/metrics
"""

import os
import time
import logging
import hashlib
import uuid
from typing import Optional, List, Dict, Any
from datetime import datetime
from io import BytesIO

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import pdf2image

# Prometheus metrics
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# ============================================================================
# CONFIGURATION - Adjust these values as needed
# ============================================================================

MAX_FILE_SIZE_MB = 15  # Maximum file size in MB
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_PDF_PAGES = 20  # Maximum number of pages in a PDF
MIN_IMAGE_WIDTH = 100  # Minimum image width in pixels
MIN_IMAGE_HEIGHT = 100  # Minimum image height in pixels
MIN_TEXT_LENGTH = 30  # Minimum text length to avoid suspicious results
MAX_PROCESSING_TIME_PER_PAGE = 30  # seconds
MAX_TOTAL_PROCESSING_TIME = 300  # seconds (5 minutes)
TEMP_UPLOAD_DIR = "./temp_uploads"  # Optional: save uploads for debugging

ALLOWED_MIME_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg"
}

# ============================================================================
# LOGGING SETUP
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='{"timestamp": "%(asctime)s", "service": "deepseek-ocr", "level": "%(levelname)s", "message": %(message)s}',
    datefmt='%Y-%m-%dT%H:%M:%SZ'
)
logger = logging.getLogger(__name__)

# ============================================================================
# PROMETHEUS METRICS
# ============================================================================

# Counters
total_ocr_requests = Counter('total_ocr_requests', 'Total OCR requests received')
ocr_success_total = Counter('ocr_success_total', 'Total successful OCR operations')
ocr_failure_total = Counter('ocr_failure_total', 'Total failed OCR operations', ['reason'])
ocr_empty_text_total = Counter('ocr_empty_text_total', 'Total OCR results with empty text')
corrupted_file_total = Counter('corrupted_file_total', 'Total corrupted files encountered')

# Histograms
ocr_request_latency_seconds = Histogram(
    'ocr_request_latency_seconds',
    'OCR request latency in seconds',
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0]
)
ocr_page_latency_seconds = Histogram(
    'ocr_page_latency_seconds',
    'OCR processing time per page in seconds',
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
)

# Gauges
model_load_time_seconds = Gauge('model_load_time_seconds', 'Model load time in seconds')
system_cpu_percent = Gauge('system_cpu_percent', 'System CPU usage percentage')
system_memory_percent = Gauge('system_memory_percent', 'System memory usage percentage')

# ============================================================================
# RESPONSE MODELS
# ============================================================================

class PageResult(BaseModel):
    page_number: int
    text: str
    confidence: Optional[float] = None
    processing_time_ms: float

class OCRResponse(BaseModel):
    job_id: str
    extracted_text: str
    total_pages: int
    page_results: List[PageResult]
    total_processing_time_ms: float
    warnings: List[str] = []
    metadata: Dict[str, Any] = {}

# ============================================================================
# DEEPSEEK OCR MODEL SETUP
# ============================================================================

class DeepSeekOCRModel:
    """
    Wrapper for DeepSeek OCR model.
    Uses transformers AutoModel and AutoTokenizer for deepseek-ai/DeepSeek-OCR.
    """
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        # Import torch here to check CUDA availability
        import torch
        # Check if CUDA is available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self):
        """Load the DeepSeek OCR model at startup."""
        start_time = time.time()
        
        try:
            logger.info(f'{{"step": "model_load_start", "status": "starting"}}')
            
            # Load DeepSeek-OCR model
            from transformers import AutoModel, AutoTokenizer
            import torch
            
            model_name = 'deepseek-ai/DeepSeek-OCR'
            
            logger.info(f'{{"step": "loading_tokenizer", "model": "{model_name}"}}')
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            logger.info(f'{{"step": "loading_model", "model": "{model_name}", "device": "{self.device}"}}')
            
            # Load model with appropriate settings based on device
            if self.device == "cuda":
                # GPU: try flash_attention_2 first, fall back to standard if not available
                try:
                    logger.info(f'{{"step": "attempting_flash_attention"}}')
                    self.model = AutoModel.from_pretrained(
                        model_name,
                        _attn_implementation='flash_attention_2',
                        trust_remote_code=True,
                        use_safetensors=True
                    )
                    logger.info(f'{{"step": "using_flash_attention_2"}}')
                except Exception as e:
                    logger.warning(f'{{"warning": "flash_attention_2 not available, using standard attention", "error": "{str(e)}"}}')
                    self.model = AutoModel.from_pretrained(
                        model_name,
                        trust_remote_code=True,
                        use_safetensors=True
                    )
                self.model = self.model.eval().cuda().to(torch.bfloat16)
            else:
                # CPU: use standard attention and float32
                logger.warning(f'{{"warning": "Running on CPU. Performance will be slower. Consider using GPU."}}')
                self.model = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    use_safetensors=True
                )
                self.model = self.model.eval()
            
            load_time = time.time() - start_time
            model_load_time_seconds.set(load_time)
            
            logger.info(f'{{"step": "model_load_complete", "duration_ms": {load_time * 1000:.2f}, "status": "success"}}')
            
        except Exception as e:
            logger.error(f'{{"step": "model_load_failed", "error": "{str(e)}", "status": "error"}}')
            raise
    
    def run_ocr(self, image: Image.Image) -> tuple[str, Optional[float]]:
        """
        Run OCR on a single image.
        
        Args:
            image: PIL Image object
            
        Returns:
            tuple: (extracted_text, confidence_score)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Service unavailable.")
        
        try:
            # DeepSeek-OCR expects specific input format
            # The model processes images and returns text
            # Note: Adjust this based on actual DeepSeek-OCR API documentation
            
            # Convert PIL Image to format expected by model
            # This may need adjustment based on model's specific requirements
            with torch.no_grad():
                # Process image through model
                # The exact API may vary - check DeepSeek-OCR documentation
                result = self.model.chat(
                    self.tokenizer,
                    image,
                    max_new_tokens=2048
                )
                
                text = result if isinstance(result, str) else str(result)
                
                # DeepSeek-OCR may not provide confidence scores directly
                # Set to None or extract if available
                confidence = None
            
            return text, confidence
            
        except Exception as e:
            logger.error(f'{{"step": "ocr_inference_failed", "error": "{str(e)}", "status": "error"}}')
            raise

# Global model instance
ocr_model = DeepSeekOCRModel()

# ============================================================================
# FASTAPI APP SETUP
# ============================================================================

app = FastAPI(
    title="DeepSeek OCR Service",
    description="Production OCR service for medical documents using DeepSeek-OCR",
    version="1.0.0"
)

# CORS middleware for browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# STARTUP EVENT
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load model at startup."""
    try:
        ocr_model.load_model()
        
        # Create temp upload directory if it doesn't exist
        if TEMP_UPLOAD_DIR:
            os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
            
    except Exception as e:
        logger.error(f'{{"step": "startup_failed", "error": "{str(e)}", "status": "error"}}')
        # Don't crash the app, but model will be unavailable

# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_file_size(file_size: int) -> None:
    """Validate file size is within limits."""
    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE_MB}MB, got {file_size / 1024 / 1024:.2f}MB"
        )

def validate_mime_type(content_type: str, filename: str) -> None:
    """Validate file mime type."""
    # Check content type
    if content_type not in ALLOWED_MIME_TYPES:
        # Also check file extension as fallback
        ext = filename.lower().split('.')[-1]
        if ext not in ['pdf', 'png', 'jpg', 'jpeg']:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format. Allowed types: PDF, PNG, JPEG. Got: {content_type}"
            )

def validate_image_quality(image: Image.Image) -> None:
    """Validate image resolution and quality."""
    width, height = image.size
    
    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
        raise HTTPException(
            status_code=400,
            detail=f"Image resolution too low. Minimum: {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT}, got: {width}x{height}"
        )
    
    # Check if image is blank using brightness/entropy
    try:
        grayscale = image.convert('L')
        histogram = grayscale.histogram()
        
        # Calculate entropy (simple check)
        total_pixels = sum(histogram)
        entropy = 0
        for count in histogram:
            if count > 0:
                probability = count / total_pixels
                entropy -= probability * (probability ** 0.5)  # Simplified entropy
        
        # If entropy is very low, image might be blank
        if entropy < 0.1:
            raise HTTPException(
                status_code=400,
                detail="Image appears to be blank or has insufficient content"
            )
    except Exception as e:
        # If entropy check fails, log but don't block
        logger.warning(f'{{"step": "blank_check_failed", "error": "{str(e)}"}}')

def validate_pdf_pages(pdf_path: str) -> int:
    """Validate PDF page count."""
    try:
        info = pdf2image.pdfinfo_from_path(pdf_path)
        page_count = info.get('Pages', 0)
        
        if page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=400,
                detail=f"PDF has too many pages. Maximum: {MAX_PDF_PAGES}, got: {page_count}"
            )
        
        return page_count
    except Exception as e:
        logger.error(f'{{"step": "pdf_validation_failed", "error": "{str(e)}"}}')
        corrupted_file_total.inc()
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read PDF. File may be corrupted: {str(e)}"
        )

# ============================================================================
# OCR PROCESSING FUNCTIONS
# ============================================================================

def convert_pdf_to_images(pdf_bytes: bytes) -> List[Image.Image]:
    """Convert PDF to list of PIL Images."""
    try:
        # Save to temp file for pdf2image
        temp_pdf_path = os.path.join(TEMP_UPLOAD_DIR, f"temp_{uuid.uuid4()}.pdf")
        with open(temp_pdf_path, 'wb') as f:
            f.write(pdf_bytes)
        
        # Validate page count
        page_count = validate_pdf_pages(temp_pdf_path)
        
        # Convert to images
        images = pdf2image.convert_from_path(
            temp_pdf_path,
            dpi=200,  # Good balance between quality and speed
            fmt='png'
        )
        
        # Clean up temp file
        try:
            os.remove(temp_pdf_path)
        except:
            pass
        
        return images
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f'{{"step": "pdf_conversion_failed", "error": "{str(e)}"}}')
        corrupted_file_total.inc()
        raise HTTPException(
            status_code=400,
            detail=f"Failed to convert PDF to images. File may be corrupted: {str(e)}"
        )

def process_single_image(image: Image.Image, page_num: int, job_id: str) -> PageResult:
    """Process a single image through OCR."""
    page_start_time = time.time()
    
    try:
        # Validate image quality
        validate_image_quality(image)
        
        # Run OCR
        text, confidence = ocr_model.run_ocr(image)
        
        processing_time = (time.time() - page_start_time) * 1000
        
        # Check for timeout
        if processing_time / 1000 > MAX_PROCESSING_TIME_PER_PAGE:
            logger.warning(f'{{"job_id": "{job_id}", "page": {page_num}, "warning": "page_timeout", "duration_ms": {processing_time}}}')
        
        # Record metrics
        ocr_page_latency_seconds.observe(processing_time / 1000)
        
        logger.info(f'{{"job_id": "{job_id}", "page": {page_num}, "step": "page_processed", "duration_ms": {processing_time:.2f}, "text_length": {len(text)}, "status": "success"}}')
        
        return PageResult(
            page_number=page_num,
            text=text,
            confidence=confidence,
            processing_time_ms=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f'{{"job_id": "{job_id}", "page": {page_num}, "step": "page_processing_failed", "error": "{str(e)}", "status": "error"}}')
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing failed for page {page_num}: {str(e)}"
        )

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/healthz")
async def health_check():
    """Health check endpoint for uptime monitoring."""
    is_healthy = ocr_model.model is not None
    
    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "service": "deepseek-ocr",
        "timestamp": datetime.utcnow().isoformat(),
        "model_loaded": is_healthy
    }

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    # Update system metrics
    try:
        import psutil
        system_cpu_percent.set(psutil.cpu_percent())
        system_memory_percent.set(psutil.virtual_memory().percent)
    except ImportError:
        pass  # psutil not installed, skip system metrics
    
    return PlainTextResponse(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.post("/ocr", response_model=OCRResponse)
async def process_ocr(
    file: UploadFile = File(...),
    request: Request = None
):
    """
    Process a document (PDF or image) through OCR.
    
    Returns:
        OCRResponse with extracted text, metadata, and processing info
    """
    job_id = str(uuid.uuid4())
    request_start_time = time.time()
    
    # Increment request counter
    total_ocr_requests.inc()
    
    # Generate user_id_hash for logging (if you have user auth)
    user_id_hash = hashlib.sha256(b"anonymous").hexdigest()[:16]
    
    logger.info(f'{{"job_id": "{job_id}", "user_id_hash": "{user_id_hash}", "step": "request_received", "filename": "{file.filename}", "content_type": "{file.content_type}", "status": "started"}}')
    
    try:
        # Check if model is loaded
        if ocr_model.model is None:
            ocr_failure_total.labels(reason="model_unavailable").inc()
            raise HTTPException(
                status_code=503,
                detail="OCR service unavailable. Model not loaded."
            )
        
        # Read file content
        file_content = await file.read()
        file_size = len(file_content)
        
        # Validate file size
        validate_file_size(file_size)
        
        # Validate mime type
        validate_mime_type(file.content_type, file.filename)
        
        # Optional: Save upload for debugging
        if TEMP_UPLOAD_DIR:
            upload_path = os.path.join(TEMP_UPLOAD_DIR, f"{job_id}_{file.filename}")
            with open(upload_path, 'wb') as f:
                f.write(file_content)
        
        # Process based on file type
        images = []
        
        if file.content_type == "application/pdf":
            logger.info(f'{{"job_id": "{job_id}", "step": "converting_pdf", "status": "processing"}}')
            images = convert_pdf_to_images(file_content)
        else:
            # Single image
            try:
                image = Image.open(BytesIO(file_content))
                images = [image]
            except Exception as e:
                corrupted_file_total.inc()
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to open image file: {str(e)}"
                )
        
        # Process each page/image
        page_results = []
        warnings = []
        
        for idx, image in enumerate(images, start=1):
            # Check total timeout
            elapsed_time = time.time() - request_start_time
            if elapsed_time > MAX_TOTAL_PROCESSING_TIME:
                ocr_failure_total.labels(reason="timeout").inc()
                raise HTTPException(
                    status_code=504,
                    detail=f"Processing timeout exceeded. Maximum: {MAX_TOTAL_PROCESSING_TIME}s"
                )
            
            page_result = process_single_image(image, idx, job_id)
            page_results.append(page_result)
        
        # Combine all text
        extracted_text = "\n\n".join([pr.text for pr in page_results])
        
        # Check for empty text warning
        if len(extracted_text.strip()) < MIN_TEXT_LENGTH:
            warnings.append("empty_text")
            ocr_empty_text_total.inc()
            logger.warning(f'{{"job_id": "{job_id}", "warning": "empty_text", "text_length": {len(extracted_text)}}}')
        
        # Calculate total processing time
        total_processing_time = (time.time() - request_start_time) * 1000
        
        # Record success metrics
        ocr_success_total.inc()
        ocr_request_latency_seconds.observe(total_processing_time / 1000)
        
        logger.info(f'{{"job_id": "{job_id}", "step": "request_completed", "duration_ms": {total_processing_time:.2f}, "total_pages": {len(page_results)}, "text_length": {len(extracted_text)}, "status": "success"}}')
        
        # Build response
        response = OCRResponse(
            job_id=job_id,
            extracted_text=extracted_text,
            total_pages=len(page_results),
            page_results=page_results,
            total_processing_time_ms=total_processing_time,
            warnings=warnings,
            metadata={
                "filename": file.filename,
                "file_size_bytes": file_size,
                "content_type": file.content_type,
                "timestamp": datetime.utcnow().isoformat()
            }
        )
        
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        # Catch-all for unexpected errors
        ocr_failure_total.labels(reason="unexpected_error").inc()
        logger.error(f'{{"job_id": "{job_id}", "step": "request_failed", "error": "{str(e)}", "status": "error"}}')
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
