"""
Production-ready Modal deployment for DeepSeek-OCR
Model: deepseek-ai/DeepSeek-OCR

Deploy: modal deploy deepseek_modal.py
Run: modal run deepseek_modal.py
"""

import modal
import time
import uuid
import io
import psutil
from datetime import datetime
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ============================================================================
# MODAL SETUP
# ============================================================================

app = modal.App("deepseek-ocr-service")

# Pre-download model at build time
def download_models():
    """Pre-download model repo code and weights into cache at build time."""
    from transformers import AutoModel, AutoTokenizer
    import torch
    
    model_name = "deepseek-ai/DeepSeek-OCR"
    print(f"Pre-downloading {model_name} (model + dynamic code)...")
    
    # Download tokenizer
    AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # Download model
    AutoModel.from_pretrained(
        model_name, 
        trust_remote_code=True, 
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    
    print("Pre-download done")

# Define the container image with CUDA support for flash-attn
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.0-devel-ubuntu22.04",
        add_python="3.11"
    )
    .apt_install("poppler-utils", "git", "build-essential")
    .pip_install("packaging", "ninja", "wheel", "setuptools")
    .pip_install(
        # CRITICAL: Exact versions from official DeepSeek-OCR requirements
        "numpy<2",                # MUST be <2 to avoid NumPy compatibility issues
        "transformers==4.46.3",   # Exact version required
        "torch==2.6.0",           # Official requirement
        "tokenizers==0.20.3",
        "torchvision>=0.16.0",
        "pillow>=10.0.0",
        "pdf2image>=1.16.0",
        "accelerate>=0.25.0",
        "sentencepiece>=0.1.99",
        "safetensors>=0.4.0",
        "addict>=2.4.0",
        "matplotlib>=3.5.0",
        "fastapi[standard]>=0.104.0",
        "psutil>=5.9.0",
        "einops>=0.7.0",
        "easydict>=1.10",
        "huggingface-hub>=0.17.0",
    )
    .run_commands(
        # Install flash-attn with CUDA support
        "pip install flash-attn==2.7.3 --no-build-isolation"
    )
    .run_function(download_models)  # Pre-download models during build
)

# ============================================================================
# DEEPSEEK OCR MODEL CLASS
# ============================================================================

@app.cls(
    image=image,
    gpu="H100",  # Use H100 GPU for faster inference
    timeout=1200,  # 20 minute timeout for model loading and inference
    scaledown_window=300,  # Keep warm for 5 minutes
    max_containers=10,  # Handle 10 concurrent requests
)
class DeepSeekOCRModel:
    """
    DeepSeek-OCR model deployed on Modal with GPU acceleration.
    """
    
    @modal.enter()
    def load_model(self):
        """Load model once when container starts with memory-efficient settings."""
        import torch
        from transformers import AutoModel, AutoTokenizer
        import transformers
        from PIL import Image
        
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
        print("LOADING DEEPSEEK-OCR MODEL")
        print("=" * 80)
        
        model_name = "deepseek-ai/DeepSeek-OCR"
        self.model_name = model_name
        
        # Debug: Check versions
        print(f"Transformers version: {transformers.__version__}")
        
        # Check device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        # Load model with flash_attention_2 as per official docs
        print("Loading model with flash_attention_2...")
        try:
            self.model = AutoModel.from_pretrained(
                model_name,
                _attn_implementation='flash_attention_2',
                trust_remote_code=True,
                use_safetensors=True,
            )
            # Move to GPU with bfloat16
            self.model = self.model.eval().cuda().to(torch.bfloat16)
            print("Model loaded successfully with flash_attention_2")
        except Exception as e:
            print(f"Model loading error: {e}")
            raise
        
        # Set to eval mode
        self.model = self.model.eval()
        
        # Enable inference optimizations
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, 'matmul'):
            torch.backends.cuda.matmul.allow_tf32 = True
        
        # Debug: Print model info
        print(f"Model dtype: {next(self.model.parameters()).dtype}")
        print(f"Model device: {next(self.model.parameters()).device}")
        
        # Skip warmup - the infer method requires file paths, not PIL images
        print("Skipping warmup (infer requires file paths)")
        
        load_time_ms = (time.time() - start_time) * 1000
        self.metrics["model_load_ms"] = load_time_ms
        
        print(f"Model loaded in {load_time_ms:.2f}ms")
        print("=" * 80)
    
    def _save_temp_image(self, image_bytes: bytes) -> str:
        """Save image bytes to a temporary file and return the path."""
        import tempfile
        import os
        
        # Create temp file
        fd, temp_path = tempfile.mkstemp(suffix='.png')
        try:
            os.write(fd, image_bytes)
        finally:
            os.close(fd)
        
        return temp_path
    
    def _preprocess_image(self, image_bytes: bytes) -> Any:
        """Preprocess image for DeepSeek-OCR."""
        from PIL import Image
        
        start_time = time.time()
        
        try:
            # Open image
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            print(f"Image size: {image.size}, mode: {image.mode}")
            
            preprocess_ms = (time.time() - start_time) * 1000
            
            return image, preprocess_ms, None
            
        except Exception as e:
            preprocess_ms = (time.time() - start_time) * 1000
            return None, preprocess_ms, str(e)
    
    def _run_ocr(self, image_bytes: bytes) -> tuple[str, float, Optional[str]]:
        """Run OCR inference using model.infer() with temp file."""
        import torch
        import os
        import tempfile
        
        start_time = time.time()
        temp_path = None
        
        try:
            print(f"Running OCR inference...")
            
            # DeepSeek-OCR infer requires file path, save bytes to temp file
            temp_dir = tempfile.mkdtemp()
            fd, temp_path = tempfile.mkstemp(suffix='.png', dir=temp_dir)
            try:
                os.write(fd, image_bytes)
            finally:
                os.close(fd)
            
            # Use the official infer API
            # prompt options: "<image>\nFree OCR. " or "<image>\n<|grounding|>Convert the document to markdown. "
            prompt = "<image>\nFree OCR. "
            
            with torch.no_grad():
                result = self.model.infer(
                    self.tokenizer,
                    prompt=prompt,
                    image_file=temp_path,
                    output_path=temp_dir,  # Must be valid directory
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    save_results=True,     # Save results to files
                    test_compress=False,
                    eval_mode=True         # CRITICAL: Required to return output!
                )
            
            # DEBUG: Log the raw result to understand its format
            print(f"Raw result type: {type(result)}")
            print(f"Raw result repr: {repr(result)[:500]}")
            
            # Extract text from result - handle various possible formats
            text = ""
            if result is None:
                text = ""
            elif isinstance(result, str):
                text = result
            elif isinstance(result, dict):
                # Try common keys
                text = result.get('text', '') or result.get('output', '') or result.get('result', '') or result.get('generated_text', '')
                if not text:
                    # Log all keys for debugging
                    print(f"Result dict keys: {result.keys()}")
                    # Try to stringify the whole dict if no text found
                    text = str(result)
            elif isinstance(result, (list, tuple)) and len(result) > 0:
                # If it's a list/tuple, take first element
                first = result[0]
                if isinstance(first, str):
                    text = first
                elif isinstance(first, dict):
                    text = first.get('text', '') or first.get('output', '') or str(first)
                else:
                    text = str(first)
            else:
                text = str(result) if result else ""
            
            # Fallback: check for saved markdown files in output directory
            if not text or text == "None" or text == "{}":
                print("Result empty, checking saved files...")
                import glob
                md_files = glob.glob(os.path.join(temp_dir, "*.md"))
                txt_files = glob.glob(os.path.join(temp_dir, "*.txt"))
                all_files = md_files + txt_files
                print(f"Found saved files: {all_files}")
                for f in all_files:
                    try:
                        with open(f, 'r', encoding='utf-8') as file:
                            content = file.read().strip()
                            if content:
                                text = content
                                print(f"Read text from saved file: {f}")
                                break
                    except Exception as e:
                        print(f"Failed to read {f}: {e}")
            
            print(f"OCR result length: {len(text)} chars")
            print(f"OCR result preview: {text[:200] if text else '(empty)'}...")
            
            ocr_ms = (time.time() - start_time) * 1000
            
            return text, ocr_ms, None
            
        except Exception as e:
            ocr_ms = (time.time() - start_time) * 1000
            print(f"OCR error: {e}")
            import traceback
            traceback.print_exc()
            return "", ocr_ms, str(e)
        finally:
            # Clean up temp directory and files
            import shutil
            if 'temp_dir' in locals() and temp_dir and os.path.exists(temp_dir):
                try:
                    shutil.rmtree(temp_dir)
                except:
                    pass
    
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
    def process_image(self, image_bytes: bytes, filename: str = "image.jpg") -> Dict[str, Any]:
        """
        Process a single image through DeepSeek-OCR.
        
        Args:
            image_bytes: Raw image bytes
            filename: Optional filename for tracking
            
        Returns:
            Dict with extracted text and comprehensive metrics
        """
        request_start = time.time()
        request_id = str(uuid.uuid4())
        
        print(f"\n{'='*80}")
        print(f"Processing request {request_id} - {filename}")
        print(f"{'='*80}")
        
        # Determine if this is a warm or cold request
        is_warm = self.metrics["total_requests"] > 0
        self.metrics["total_requests"] += 1
        
        if is_warm:
            self.metrics["warm_requests"] += 1
        else:
            self.metrics["cold_requests"] += 1
        
        # Image size
        image_size_bytes = len(image_bytes)
        print(f"Image size: {image_size_bytes} bytes")
        
        # Preprocess
        image, preprocess_ms, preprocess_error = self._preprocess_image(image_bytes)
        
        if preprocess_error:
            return {
                "text": "",
                "model": self.model_name,
                "filename": filename,
                "metrics": {
                    "preprocess_ms": preprocess_ms,
                    "ocr_ms": 0,
                    "total_ms": (time.time() - request_start) * 1000,
                    "response_bytes": 0,
                    "error": f"Preprocessing failed: {preprocess_error}",
                    "model_load_ms": self.metrics["model_load_ms"],
                    "image_size_bytes": image_size_bytes,
                    "result_length_chars": 0,
                    "cpu_usage_sample": 0,
                    "memory_usage_sample": 0,
                    "timestamp": datetime.utcnow().isoformat(),
                    "request_id": request_id,
                    "warm_request": is_warm,
                }
            }
        
        # Run OCR (pass raw bytes - _run_ocr handles temp file creation)
        text, ocr_ms, ocr_error = self._run_ocr(image_bytes)
        
        # Collect system metrics
        system_metrics = self._collect_system_metrics()
        
        # Calculate totals
        total_ms = (time.time() - request_start) * 1000
        result_length = len(text)
        response_bytes = len(text.encode('utf-8'))
        
        print(f"Total time: {total_ms:.2f}ms (preprocess: {preprocess_ms:.2f}ms, ocr: {ocr_ms:.2f}ms)")
        print(f"{'='*80}\n")
        
        # Build response
        error_message = ocr_error if ocr_error else None
        
        return {
            "text": text,
            "model": self.model_name,
            "filename": filename,
            "metrics": {
                "preprocess_ms": round(preprocess_ms, 2),
                "ocr_ms": round(ocr_ms, 2),
                "total_ms": round(total_ms, 2),
                "response_bytes": response_bytes,
                "error": error_message,
                "model_load_ms": self.metrics["model_load_ms"],
                "image_size_bytes": image_size_bytes,
                "result_length_chars": result_length,
                "cpu_usage_sample": system_metrics.get("cpu_usage_sample", 0),
                "memory_usage_sample": system_metrics.get("memory_usage_sample", 0),
                "memory_used_mb": system_metrics.get("memory_used_mb", 0),
                "timestamp": datetime.utcnow().isoformat(),
                "request_id": request_id,
                "warm_request": is_warm,
                "total_container_requests": self.metrics["total_requests"],
                "container_startup": self.metrics["startup_timestamp"],
            }
        }

# ============================================================================
# CPU-ONLY PDF CONVERSION FUNCTION
# ============================================================================

@app.function(
    image=image,
    timeout=300,  # 5 minute timeout for PDF conversion
)
def convert_pdf_to_images(pdf_bytes: bytes) -> List[bytes]:
    """
    Convert PDF to list of image bytes (CPU-only operation).
    This is separated from GPU inference to avoid wasting GPU time.
    """
    from pdf2image import convert_from_bytes
    import io
    
    start_time = time.time()
    
    print(f"Converting PDF ({len(pdf_bytes)} bytes)...")
    
    # Convert PDF to PIL images
    pil_images = convert_from_bytes(
        pdf_bytes,
        dpi=200,
        fmt='png'
    )
    
    print(f"Generated {len(pil_images)} pages")
    
    # Convert to bytes
    image_bytes_list = []
    for idx, pil_img in enumerate(pil_images):
        # Ensure RGB
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        pil_img.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        image_bytes_list.append(img_bytes.getvalue())
        
        print(f"Page {idx+1}: {pil_img.size}")
    
    convert_ms = (time.time() - start_time) * 1000
    print(f"PDF conversion took {convert_ms:.2f}ms")
    
    return image_bytes_list

# ============================================================================
# FASTAPI WEB ENDPOINT
# ============================================================================

@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    """FastAPI web endpoint for DeepSeek-OCR."""
    
    web_app = FastAPI(
        title="DeepSeek-OCR Modal Service",
        description="Production OCR service using DeepSeek-OCR on Modal",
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
    ocr_model_handle = DeepSeekOCRModel()
    
    @web_app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "service": "DeepSeek-OCR Modal Service",
            "model": "deepseek-ai/DeepSeek-OCR",
            "endpoints": ["/deepseek_ocr", "/health"],
            "version": "1.0.0"
        }
    
    @web_app.get("/health")
    async def health():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "service": "deepseek-ocr",
            "timestamp": datetime.utcnow().isoformat()
        }
    
    @web_app.post("/deepseek_ocr")
    async def deepseek_ocr_endpoint(files: List[UploadFile] = File(...)):
        """
        DeepSeek-OCR endpoint - supports multiple files (PDFs and images).
        
        Accepts multiple image files and/or PDFs and returns extracted text with metrics.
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
                
                # Handle PDF vs Image
                if file.content_type == "application/pdf":
                    # Convert PDF to images using CPU-only function
                    image_bytes_list = await convert_pdf_to_images.remote.aio(file_bytes)
                    
                    # Process each page through GPU OCR
                    page_results = []
                    for page_num, img_bytes in enumerate(image_bytes_list, start=1):
                        page_result = await ocr_model_handle.process_image.remote.aio(
                            img_bytes, 
                            f"{file.filename}_page_{page_num}"
                        )
                        page_results.append({
                            "page": page_num,
                            "text": page_result["text"],
                            "metrics": page_result["metrics"]
                        })
                    
                    # Combine all pages
                    combined_text = "\n\n".join([p["text"] for p in page_results])
                    
                    results.append({
                        "filename": file.filename,
                        "text": combined_text,
                        "model": "deepseek-ai/DeepSeek-OCR",
                        "pages": page_results,
                        "total_pages": len(page_results)
                    })
                else:
                    # Single image - use pre-instantiated handle
                    result = await ocr_model_handle.process_image.remote.aio(file_bytes, file.filename)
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
            import traceback
            traceback.print_exc()
            return JSONResponse(
                status_code=500,
                content={
                    "results": [],
                    "text": "",
                    "model": "deepseek-ai/DeepSeek-OCR",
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
    print("Testing DeepSeek-OCR Modal deployment...")
    print("Deploy with: modal deploy deepseek_modal.py")
    print("Run with: modal run deepseek_modal.py")
