
from inference_pipeline import analyze_text

if __name__ == "__main__":
    text = "Distribusi bantuan mengalami keterlambatan dan menuai kritik keras."
    result = analyze_text(text)

    print("=" * 60)
    print("HASIL ANALISIS")
    print("=" * 60)
    for k, v in result.items():
        print(f"{k}: {v}")
