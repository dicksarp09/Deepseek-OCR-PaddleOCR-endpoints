"""
Test script for DeepSeek OCR API

This script demonstrates how to test the OCR API programmatically.
"""

import requests
import sys
from pathlib import Path

API_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint."""
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{API_URL}/healthz")
        print(f"✅ Health check: {response.json()}")
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_ocr(file_path):
    """Test OCR processing with a file."""
    print(f"\nTesting OCR with file: {file_path}")
    
    if not Path(file_path).exists():
        print(f"❌ File not found: {file_path}")
        return False
    
    try:
        with open(file_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_URL}/ocr", files=files)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ OCR successful!")
            print(f"   Job ID: {result['job_id']}")
            print(f"   Pages: {result['total_pages']}")
            print(f"   Processing time: {result['total_processing_time_ms']:.2f}ms")
            print(f"   Text length: {len(result['extracted_text'])} chars")
            print(f"   Warnings: {result['warnings']}")
            print(f"\n   Extracted text preview:")
            print(f"   {result['extracted_text'][:200]}...")
            return True
        else:
            print(f"❌ OCR failed: {response.status_code}")
            print(f"   Error: {response.json()}")
            return False
            
    except Exception as e:
        print(f"❌ OCR test failed: {e}")
        return False

def test_metrics():
    """Test the metrics endpoint."""
    print("\nTesting metrics endpoint...")
    try:
        response = requests.get(f"{API_URL}/metrics")
        if response.status_code == 200:
            print(f"✅ Metrics endpoint working")
            # Show first few lines
            lines = response.text.split('\n')[:10]
            print("   Sample metrics:")
            for line in lines:
                if line and not line.startswith('#'):
                    print(f"   {line}")
            return True
        else:
            print(f"❌ Metrics failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Metrics test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("DeepSeek OCR API Test Suite")
    print("=" * 60)
    
    # Test health
    if not test_health():
        print("\n⚠️  Server may not be running. Start it with:")
        print("   uvicorn main:app --reload")
        sys.exit(1)
    
    # Test metrics
    test_metrics()
    
    # Test OCR if file provided
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        test_ocr(file_path)
    else:
        print("\n💡 To test OCR, run:")
        print("   python test_api.py path/to/document.pdf")
    
    print("\n" + "=" * 60)
    print("Tests completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
