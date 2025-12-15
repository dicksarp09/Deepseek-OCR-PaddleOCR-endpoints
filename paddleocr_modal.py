"""
Production-ready Modal deployment for PaddleOCR (CPU)
Model: PaddlePaddle/PaddleOCR-VL

Deploy: modal deploy paddleocr_modal.py
Run: modal run paddleocr_modal.py
"""

import modal
import time
import uuid
import io
import psutil
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ============================================================================
# MODAL SETUP
# ============================================================================

app = modal.App("paddleocr-service")

# Define the container image with all dependencies (CPU-only)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libgomp1", 
        "libglib2.0-0", 
        "libsm6", 
        "libxext6", 
        "libxrender-dev", 
        "poppler-utils", 
        "libgl1-mesa-glx"
    )
    .pip_install(
        "numpy<2",                # MUST be <2 - paddleocr compiled against NumPy 1.x
        "paddlepaddle==2.6.2",    # CPU version - pinned for stability
        "paddleocr==2.7.3",       # Last 2.x version with use_gpu parameter
        "pillow>=10.0.0",
        "opencv-python-headless>=4.8.0",
        "pdf2image>=1.16.0",
        "fastapi[standard]>=0.104.0",
        "psutil>=5.9.0",
    )
)

# ============================================================================
# PADDLEOCR MODEL CLASS
# ============================================================================

@app.cls(
    image=image,
    cpu=4.0,  # Use 4 CPUs for better performance
    timeout=600,  # 10 minute timeout
    scaledown_window=300,  # Keep warm for 5 minutes
    max_containers=10,  # Handle 10 concurrent requests
)
class PaddleOCRModel:
    """
    PaddleOCR model deployed on Modal with CPU.
    """
    
    @modal.enter()
    def load_model(self):
        """Load model once when container starts."""
        from paddleocr import PaddleOCR
        import paddle
        
        # Container-level metrics (not global)
        self.metrics = {
            "model_load_ms": 0,
            "total_requests": 0,
            "warm_requests": 0,
            "cold_requests": 0,
            "startup_timestamp": datetime.utcnow().isoformat(),
        }
        
        start_time = time.time()
        
        print("=" * 80)
        print("LOADING PADDLEOCR MODEL (CPU)")
        print("=" * 80)
        
        self.model_name = "PaddlePaddle/PaddleOCR-VL"
        
        # Debug: Check Paddle setup
        print(f"Paddle version: {paddle.__version__}")
        print(f"Compiled with CUDA: {paddle.device.is_compiled_with_cuda()}")
        print(f"Runtime device: {paddle.get_device()}")
        
        # Initialize PaddleOCR for CPU
        print("Initializing PaddleOCR on CPU...")
        self.ocr = PaddleOCR(
            use_angle_cls=False,  # Disable angle classification for VL model
            lang='en',  # English language
            use_gpu=False
        )
        
        load_time_ms = (time.time() - start_time) * 1000
        self.metrics["model_load_ms"] = load_time_ms
        
        print(f"PaddleOCR loaded in {load_time_ms:.2f}ms")
        print("=" * 80)
    
    def _convert_pdf_to_images(self, pdf_bytes: bytes) -> tuple[List[np.ndarray], float, Optional[str]]:
        """Convert PDF to list of numpy arrays."""
        from pdf2image import convert_from_bytes
        import cv2
        
        start_time = time.time()
        
        try:
            print(f"PDF byte size: {len(pdf_bytes)}")
            
            # Convert PDF to PIL images
            pil_images = convert_from_bytes(
                pdf_bytes,
                dpi=200,
                fmt='png'
            )
            
            print(f"Pages generated: {len(pil_images)}")
            
            # Convert to numpy arrays in BGR format
            images_bgr = []
            for pil_img in pil_images:
                if pil_img.mode != 'RGB':
                    pil_img = pil_img.convert('RGB')
                image_np = np.array(pil_img)
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
                images_bgr.append(image_bgr)
                print(f"Image shape: {image_bgr.shape}")
            
            print(f"Memory used: {psutil.virtual_memory().percent}%")
            
            convert_ms = (time.time() - start_time) * 1000
            return images_bgr, convert_ms, None
            
        except Exception as e:
            convert_ms = (time.time() - start_time) * 1000
            return [], convert_ms, str(e)
    
    def _preprocess_image(self, image_bytes: bytes) -> tuple[Any, float, Optional[str]]:
        """Preprocess image for PaddleOCR."""
        from PIL import Image
        import cv2
        
        start_time = time.time()
        
        try:
            # Open image with PIL
            pil_image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if needed
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Convert PIL to numpy array for PaddleOCR
            image_np = np.array(pil_image)
            
            # Convert RGB to BGR (OpenCV format)
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            
            print(f"Input image shape: {image_bgr.shape}")
            
            preprocess_ms = (time.time() - start_time) * 1000
            
            return image_bgr, preprocess_ms, None
            
        except Exception as e:
            preprocess_ms = (time.time() - start_time) * 1000
            return None, preprocess_ms, str(e)
    
    def _run_ocr(self, image: np.ndarray) -> tuple[str, List[Dict], float, Optional[str]]:
        """Run OCR inference on preprocessed image."""
        start_time = time.time()
        
        try:
            # Run PaddleOCR
            result = self.ocr.ocr(image, det=True, rec=True, cls=False)
            
            print(f"OCR result raw: {type(result)}, length: {len(result) if result else 0}")
            
            # Extract text and confidence scores
            texts = []
            details = []
            
            if result and result[0]:
                for line in result[0]:
                    if line:
                        # line format: [bbox, (text, confidence)]
                        bbox = line[0]
                        text_info = line[1]
                        
                        if text_info and len(text_info) >= 2:
                            text = text_info[0]
                            confidence = text_info[1]
                            
                            texts.append(text)
                            details.append({
                                "text": text,
                                "confidence": float(confidence),
                                "bbox": [[float(x), float(y)] for x, y in bbox]
                            })
            
            # Combine all text
            combined_text = "\n".join(texts)
            
            ocr_ms = (time.time() - start_time) * 1000
            
            return combined_text, details, ocr_ms, None
            
        except Exception as e:
            ocr_ms = (time.time() - start_time) * 1000
            return "", [], ocr_ms, str(e)
    
    def _collect_system_metrics(self) -> Dict[str, Any]:
        """Collect system-level metrics."""
        try:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_used_mb = memory.used / (1024 * 1024)
            
            print(f"System metrics - CPU: {cpu_percent}%, Memory: {memory_percent}%")
            
            return {
                "cpu_usage_sample": cpu_percent,
                "memory_usage_sample": memory_percent,
                "memory_used_mb": round(memory_used_mb, 2),
            }
        except Exception as e:
            return {
                "cpu_usage_sample": 0,
                "memory_usage_sample": 0,
                "memory_used_mb": 0,
                "error": str(e)
            }
    
    @modal.method()
    def process_file(self, file_bytes: bytes, filename: str, content_type: str, include_details: bool = False) -> Dict[str, Any]:
        """Process a single file (image or PDF) through PaddleOCR."""
        request_start = time.time()
        request_id = str(uuid.uuid4())
        
        print(f"\n{'='*80}")
        print(f"Processing request {request_id} - {filename}")
        print(f"{'='*80}")
        
        # Determine if warm/cold
        is_warm = self.metrics["total_requests"] > 0
        self.metrics["total_requests"] += 1
        if is_warm:
            self.metrics["warm_requests"] += 1
        else:
            self.metrics["cold_requests"] += 1
        
        file_size_bytes = len(file_bytes)
        
        # Handle PDF vs Image
        images_to_process = []
        pdf_convert_ms = 0
        
        if content_type == "application/pdf":
            images, pdf_convert_ms, convert_error = self._convert_pdf_to_images(file_bytes)
            if convert_error:
                return {
                    "text": "",
                    "model": self.model_name,
                    "filename": filename,
                    "pages": [],
                    "metrics": {
                        "pdf_convert_ms": pdf_convert_ms,
                        "total_ms": (time.time() - request_start) * 1000,
                        "error": f"PDF conversion failed: {convert_error}",
                        "request_id": request_id,
                    }
                }
            images_to_process = images
        else:
            # Single image
            image, preprocess_ms, preprocess_error = self._preprocess_image(file_bytes)
            if preprocess_error:
                return {
                    "text": "",
                    "model": self.model_name,
                    "filename": filename,
                    "pages": [],
                    "metrics": {
                        "preprocess_ms": preprocess_ms,
                        "total_ms": (time.time() - request_start) * 1000,
                        "error": f"Preprocessing failed: {preprocess_error}",
                        "request_id": request_id,
                    }
                }
            images_to_process = [image]
        
        # Process all pages/images
        page_results = []
        all_details = []
        total_ocr_ms = 0
        
        for idx, image in enumerate(images_to_process, start=1):
            # Run OCR
            text, details, ocr_ms, ocr_error = self._run_ocr(image)
            total_ocr_ms += ocr_ms
            
            page_results.append({
                "page": idx,
                "text": text,
                "ocr_ms": round(ocr_ms, 2),
                "detected_lines": len(details),
                "error": ocr_error
            })
            
            if include_details:
                all_details.extend([{**d, "page": idx} for d in details])
        
        # Combine all text
        combined_text = "\n\n".join([p["text"] for p in page_results])
        
        # System metrics
        system_metrics = self._collect_system_metrics()
        
        total_ms = (time.time() - request_start) * 1000
        
        print(f"Total time: {total_ms:.2f}ms (pdf_convert: {pdf_convert_ms:.2f}ms, ocr: {total_ocr_ms:.2f}ms)")
        print(f"{'='*80}\n")
        
        response = {
            "text": combined_text,
            "model": self.model_name,
            "filename": filename,
            "pages": page_results,
            "metrics": {
                "pdf_convert_ms": round(pdf_convert_ms, 2) if content_type == "application/pdf" else 0,
                "total_ocr_ms": round(total_ocr_ms, 2),
                "total_ms": round(total_ms, 2),
                "response_bytes": len(combined_text.encode('utf-8')),
                "error": None,
                "model_load_ms": self.metrics["model_load_ms"],
                "image_size_bytes": file_size_bytes,
                "result_length_chars": len(combined_text),
                "cpu_usage_sample": system_metrics.get("cpu_usage_sample", 0),
                "memory_usage_sample": system_metrics.get("memory_usage_sample", 0),
                "timestamp": datetime.utcnow().isoformat(),
                "request_id": request_id,
                "warm_request": is_warm,
                "total_pages": len(page_results),
                "total_detected_lines": sum(p["detected_lines"] for p in page_results),
            }
        }
        
        if include_details and all_details:
            response["details"] = all_details
        
        return response

# ============================================================================
# FASTAPI WEB ENDPOINT
# ============================================================================

@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    """FastAPI web endpoint for PaddleOCR."""
    
    web_app = FastAPI(
        title="PaddleOCR Modal Service",
        description="Production OCR service using PaddleOCR on Modal (CPU)",
        version="1.0.0"
    )
    
    # CORS
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Pre-instantiate the model once at app startup (not per request)
    ocr_model_handle = PaddleOCRModel()
    
    @web_app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "service": "PaddleOCR Modal Service",
            "model": "PaddlePaddle/PaddleOCR-VL",
            "compute": "CPU",
            "endpoints": ["/paddleocr", "/health"],
            "version": "1.0.0"
        }
    
    @web_app.get("/health")
    async def health():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "service": "paddleocr",
            "timestamp": datetime.utcnow().isoformat()
        }
    
    @web_app.post("/paddleocr")
    async def paddleocr_endpoint(
        files: List[UploadFile] = File(...),
        include_details: bool = Query(False, description="Include bbox and confidence details")
    ):
        """
        PaddleOCR endpoint - supports multiple files (PDFs and images).
        
        Accepts multiple image files and/or PDFs and returns extracted text with metrics.
        
        Query params:
            include_details: If true, includes bounding boxes and confidence scores
        """
        try:
            if not files:
                raise HTTPException(
                    status_code=400,
                    detail="No files provided"
                )
            
            results = []
            total_start = time.time()
            
            for file in files:
                # Validate file type
                if file.content_type not in ["image/jpeg", "image/png", "image/jpg", "application/pdf"]:
                    results.append({
                        "filename": file.filename,
                        "text": "",
                        "error": f"Unsupported file type: {file.content_type}"
                    })
                    continue
                
                # Read file
                file_bytes = await file.read()
                
                # Validate size (max 20MB for PDFs, 10MB for images)
                max_size = 20 * 1024 * 1024 if file.content_type == "application/pdf" else 10 * 1024 * 1024
                if len(file_bytes) > max_size:
                    results.append({
                        "filename": file.filename,
                        "text": "",
                        "error": f"File too large. Maximum size is {max_size / (1024*1024):.0f}MB"
                    })
                    continue
                
                # Process through model - use pre-instantiated handle
                result = await ocr_model_handle.process_file.remote.aio(
                    file_bytes, 
                    file.filename, 
                    file.content_type, 
                    include_details=include_details
                )
                results.append(result)
            
            total_ms = (time.time() - total_start) * 1000
            
            return {
                "results": results,
                "total_files": len(files),
                "successful": sum(1 for r in results if not r.get("metrics", {}).get("error")),
                "failed": sum(1 for r in results if r.get("metrics", {}).get("error")),
                "batch_total_ms": round(total_ms, 2)
            }
            
        except HTTPException:
            raise
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={
                    "results": [],
                    "text": "",
                    "model": "PaddlePaddle/PaddleOCR-VL",
                    "metrics": {
                        "preprocess_ms": 0,
                        "ocr_ms": 0,
                        "total_ms": 0,
                        "response_bytes": 0,
                        "error": str(e),
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                }
            )
    
    return web_app

# ============================================================================
# LOCAL TESTING
# ============================================================================

@app.local_entrypoint()
def main():
    """Local test entry point."""
    print("Testing PaddleOCR Modal deployment...")
    print("Deploy with: modal deploy paddleocr_modal.py")
    print("Run with: modal run paddleocr_modal.py")

