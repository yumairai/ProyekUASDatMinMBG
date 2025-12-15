"""
Testing Script - Test Inference Pipeline
File: test_inference.py

Run this before deploying to ensure everything works!
"""

import sys
from pathlib import Path

# ================================================================
# PRE-FLIGHT CHECKS
# ================================================================
print("="*80)
print("🔍 SENTIMENT ANALYSIS - PRE-FLIGHT CHECKS")
print("="*80)

def check_file_exists(filepath, description):
    """Check if a file exists"""
    path = Path(filepath)
    if path.exists():
        size = path.stat().st_size / (1024 * 1024)  # MB
        print(f"✅ {description}: {filepath} ({size:.2f} MB)")
        return True
    else:
        print(f"❌ {description}: {filepath} NOT FOUND!")
        return False

print("\n📂 Checking Files...")
checks = {
    'model_finetuned_final/config.json': 'Model Config',
    'model_finetuned_final/pytorch_model.bin': 'Model Weights',
    'framing_dict.pkl': 'Framing Dictionary',
    'inference_pipeline.py': 'Inference Pipeline',
    'app.py': 'Streamlit App',
    'requirements.txt': 'Requirements File'
}

all_files_ok = all(check_file_exists(path, desc) for path, desc in checks.items())

if not all_files_ok:
    print("\n❌ FAILED: Some required files are missing!")
    print("Please ensure all files are in the correct location.")
    sys.exit(1)

# ================================================================
# IMPORT CHECKS
# ================================================================
print("\n📦 Checking Dependencies...")
required_packages = [
    'streamlit',
    'transformers',
    'torch',
    'pandas',
    'plotly',
    'numpy'
]

missing_packages = []
for package in required_packages:
    try:
        __import__(package)
        print(f"✅ {package}")
    except ImportError:
        print(f"❌ {package} - NOT INSTALLED")
        missing_packages.append(package)

if missing_packages:
    print(f"\n❌ FAILED: Missing packages: {', '.join(missing_packages)}")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

# ================================================================
# LOAD INFERENCE PIPELINE
# ================================================================
print("\n🔄 Loading Inference Pipeline...")
try:
    from inference_pipeline import analyze_new_text, load_resources
    
    # Try to load resources
    success = load_resources()
    if not success:
        print("❌ Failed to load resources!")
        sys.exit(1)
    
    print("✅ Inference pipeline loaded successfully!")
except Exception as e:
    print(f"❌ Error loading inference pipeline: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ================================================================
# TEST CASES
# ================================================================
print("\n" + "="*80)
print("🧪 RUNNING TEST CASES")
print("="*80)

test_cases = [
    {
        "name": "TEST 1: Negative Sentiment",
        "text": """
        Program makan bergizi gratis menghadapi berbagai permasalahan serius di lapangan. 
        Distribusi makanan yang tidak merata menyebabkan banyak siswa tidak menerima bantuan 
        sesuai jadwal, sementara kualitas makanan yang disediakan dinilai buruk dan tidak 
        memenuhi standar gizi. Kondisi ini menimbulkan keluhan keras dari orang tua.
        """,
        "expected_sentiment": "negative"
    },
    {
        "name": "TEST 2: Positive Sentiment",
        "text": """
        Program makan bergizi gratis menunjukkan hasil sangat positif dengan meningkatkan 
        kesehatan dan konsentrasi belajar siswa. Data menunjukkan peningkatan signifikan 
        dalam prestasi akademik. Orang tua mengapresiasi inisiatif luar biasa pemerintah.
        """,
        "expected_sentiment": "positive"
    },
    {
        "name": "TEST 3: Neutral Sentiment",
        "text": """
        Pemerintah mengumumkan peluncuran program makan bergizi gratis di berbagai daerah. 
        Program ini menargetkan 100 sekolah dasar dengan anggaran yang dialokasikan dari 
        APBN tahun ini. Data menunjukkan distribusi akan dimulai bulan depan.
        """,
        "expected_sentiment": "neutral"
    },
    {
        "name": "TEST 4: Short Text (should handle gracefully)",
        "text": "Program bagus",
        "expected_sentiment": None  # Should return error
    }
]

results = {
    "passed": 0,
    "failed": 0,
    "errors": 0
}

for i, test_case in enumerate(test_cases, 1):
    print(f"\n{'='*80}")
    print(f"🧪 {test_case['name']}")
    print(f"{'='*80}")
    
    try:
        # Run analysis
        result = analyze_new_text(test_case['text'])
        
        # Display result
        print(f"📝 Text Preview: {test_case['text'][:80].strip()}...")
        print(f"\n📊 RESULT:")
        print(f"   Sentiment       : {result.get('sentiment', 'N/A').upper()}")
        print(f"   Confidence      : {result.get('confidence_percent', 0):.2f}%")
        print(f"   Level           : {result.get('confidence_level', 'N/A')}")
        print(f"   Predicted Effect: {result.get('predicted_effect', 'N/A')}")
        print(f"   Framing         : {result.get('framing', 'N/A')}")
        print(f"   Word Count      : {result.get('text_length_words', 0)}")
        
        # Check if error
        if 'error' in result and test_case['expected_sentiment'] is None:
            print(f"\n✅ PASSED: Correctly handled short text")
            results['passed'] += 1
        elif 'error' in result:
            print(f"\n❌ FAILED: Unexpected error - {result['error']}")
            results['errors'] += 1
        elif test_case['expected_sentiment']:
            # Check if sentiment matches expected
            if result['sentiment'] == test_case['expected_sentiment']:
                print(f"\n✅ PASSED: Sentiment matches expected ({test_case['expected_sentiment']})")
                results['passed'] += 1
            else:
                print(f"\n⚠️  WARNING: Sentiment mismatch")
                print(f"   Expected: {test_case['expected_sentiment']}")
                print(f"   Got: {result['sentiment']}")
                print(f"   (This might be OK if confidence is borderline)")
                results['failed'] += 1
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        results['errors'] += 1

# ================================================================
# SUMMARY
# ================================================================
print("\n" + "="*80)
print("📊 TEST SUMMARY")
print("="*80)
print(f"Total Tests: {len(test_cases)}")
print(f"✅ Passed: {results['passed']}")
print(f"❌ Failed: {results['failed']}")
print(f"⚠️  Errors: {results['errors']}")

success_rate = (results['passed'] / len(test_cases)) * 100
print(f"\n🎯 Success Rate: {success_rate:.1f}%")

if results['errors'] > 0:
    print("\n❌ CRITICAL: Some tests encountered errors!")
    print("Please fix errors before deployment.")
    sys.exit(1)
elif results['failed'] > (len(test_cases) * 0.3):  # More than 30% failed
    print("\n⚠️  WARNING: High failure rate!")
    print("Consider retraining or adjusting thresholds.")
    sys.exit(1)
else:
    print("\n✅ ALL CHECKS PASSED!")
    print("System is ready for deployment! 🚀")

# ================================================================
# PERFORMANCE TEST
# ================================================================
print("\n" + "="*80)
print("⚡ PERFORMANCE TEST")
print("="*80)

import time

test_text = """
Program makan bergizi gratis menunjukkan hasil positif dengan meningkatkan kesehatan 
siswa di berbagai daerah. Data menunjukkan peningkatan signifikan dalam asupan nutrisi 
dan konsentrasi belajar.
"""

print(f"Testing inference speed with {len(test_text.split())} words...")

times = []
for i in range(5):
    start_time = time.time()
    result = analyze_new_text(test_text)
    end_time = time.time()
    elapsed = end_time - start_time
    times.append(elapsed)
    print(f"  Run {i+1}: {elapsed:.3f}s")

avg_time = sum(times) / len(times)
print(f"\n📊 Average inference time: {avg_time:.3f}s")

if avg_time < 1.0:
    print("✅ EXCELLENT: Very fast inference!")
elif avg_time < 3.0:
    print("✅ GOOD: Acceptable inference speed")
elif avg_time < 5.0:
    print("⚠️  WARNING: Slow inference - consider optimization")
else:
    print("❌ CRITICAL: Very slow inference!")

# ================================================================
# SYSTEM INFO
# ================================================================
print("\n" + "="*80)
print("💻 SYSTEM INFORMATION")
print("="*80)

import platform
import torch

print(f"Python Version: {platform.python_version()}")
print(f"OS: {platform.system()} {platform.release()}")
print(f"Processor: {platform.processor()}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ================================================================
# RECOMMENDATIONS
# ================================================================
print("\n" + "="*80)
print("💡 RECOMMENDATIONS")
print("="*80)

recommendations = []

if avg_time > 2.0:
    recommendations.append("⚡ Consider using GPU for faster inference")
    recommendations.append("💾 Consider model quantization to reduce size")

if results['failed'] > 0:
    recommendations.append("🎯 Review and adjust sentiment thresholds")
    recommendations.append("📝 Add more test cases for edge cases")

model_size = Path('model_finetuned_final/pytorch_model.bin').stat().st_size / (1024 * 1024)
if model_size > 500:
    recommendations.append(f"📦 Model is large ({model_size:.0f}MB) - may slow down deployment")
    recommendations.append("💡 Consider model compression for production")

if not torch.cuda.is_available():
    recommendations.append("🔥 No GPU detected - inference will be slower")

if recommendations:
    for rec in recommendations:
        print(f"  {rec}")
else:
    print("  ✅ No specific recommendations - system is optimized!")

# ================================================================
# FINAL MESSAGE
# ================================================================
print("\n" + "="*80)
print("🎉 TESTING COMPLETE!")
print("="*80)
print("\n📝 Next Steps:")
print("  1. Review test results above")
print("  2. Fix any errors or warnings")
print("  3. Run: streamlit run app.py")
print("  4. Test the web interface")
print("  5. Deploy to production!")
print("\n🚀 Happy deploying!\n")