
import re
import pickle
from transformers import pipeline, AutoTokenizer

# =========================
# Load Resources
# =========================
with open("framing_dict.pkl", "rb") as f:
    framing_dict = pickle.load(f)

tokenizer = AutoTokenizer.from_pretrained("./model_finetuned_final")

sentiment_pipeline = pipeline(
    task="text-classification",
    model="./model_finetuned_final",
    tokenizer=tokenizer,
    device=-1
)

VALID_LABELS = {"negative", "neutral", "positive"}

# =========================
# Helper Functions
# =========================
def clean_text_minimal(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def detect_framing(text):
    text_lower = text.lower()
    scores = {}
    for frame, keywords in framing_dict.items():
        scores[frame] = sum(1 for kw in keywords if kw in text_lower)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "unframed"

# =========================
# 🔥 CHUNKED SENTIMENT
# =========================
def predict_sentiment_with_polarity(text):
    result = sentiment_pipeline(
        text[:512],
        truncation=True,
        return_all_scores=True
    )[0]

    scores = {r["label"].lower(): r["score"] for r in result}

    pos = scores.get("positive", 0)
    neg = scores.get("negative", 0)

    delta = pos - neg

    if abs(delta) < 0.15:
        sentiment = "neutral"
    elif delta > 0:
        sentiment = "positive"
    else:
        sentiment = "negative"

    confidence = abs(delta) * 100

    return sentiment, confidence


def interpret_confidence(sentiment, confidence_percent):
    if confidence_percent < 50:
        level = "Sangat ambigu"
        explanation = (
            "Model tidak menunjukkan kecenderungan sentimen yang jelas. "
            "Teks kemungkinan bersifat informatif atau netral."
        )
    elif confidence_percent < 65:
        level = "Ambigu (lemah)"
        explanation = (
            f"Model sedikit condong ke sentimen {sentiment}, "
            "namun keyakinannya masih rendah."
        )
    elif confidence_percent < 80:
        level = "Cukup yakin"
        explanation = (
            f"Model cukup yakin bahwa sentimen teks adalah {sentiment}."
        )
    else:
        level = "Sangat yakin"
        explanation = (
            f"Model sangat yakin bahwa sentimen teks adalah {sentiment}."
        )

    return {
        "confidence_percent": round(confidence_percent, 2),
        "confidence_level": level,
        "confidence_explanation": explanation
    }

# =========================
# MAIN INFERENCE
# =========================
def analyze_new_text(text):
    text_clean = clean_text_minimal(text)

    if not text_clean:
        return {
            "sentiment": "unknown",
            "confidence_percent": 0.0,
            "confidence_level": "Tidak dapat dianalisis",
            "interpretation": "Teks kosong atau tidak valid.",
            "framing": "unframed"
        }

    # Ambil semua probabilitas
    results = sentiment_pipeline(
        text_clean[:512],
        truncation=True,
        return_all_scores=True
    )[0]

    scores = {r["label"].lower(): r["score"] for r in results}

    pos = scores.get("positive", 0.0)
    neg = scores.get("negative", 0.0)
    neu = scores.get("neutral", 0.0)

    # =========================
    # KONSEP BARU (INI INTI)
    # =========================

    # Kekuatan evaluatif
    eval_strength = abs(pos - neg)

    # Threshold konseptual (bukan probabilitas mentah)
    NEUTRAL_THRESHOLD = 0.12
    STRONG_THRESHOLD = 0.30

    # Decision
    if eval_strength < NEUTRAL_THRESHOLD:
        sentiment = "neutral"
        confidence = 1 - eval_strength  # makin kecil konflik → makin netral
        level = "Pernyataan informatif"
        explanation = (
            "Teks bersifat informatif atau pernyataan resmi tanpa indikasi "
            "keuntungan maupun kerugian bagi pihak tertentu."
        )

    else:
        if pos > neg:
            sentiment = "positive"
            confidence = eval_strength
            level = "Evaluatif positif"
            explanation = (
                "Teks menunjukkan indikasi dampak menguntungkan, "
                "keberhasilan, atau apresiasi terhadap suatu pihak."
            )
        else:
            sentiment = "negative"
            confidence = eval_strength
            level = "Evaluatif negatif"
            explanation = (
                "Teks menyoroti permasalahan, kerugian, kegagalan, "
                "atau kritik terhadap suatu pihak."
            )

    confidence_percent = min(confidence * 100, 100)

    frame = detect_framing(text_clean)

    return {
        "sentiment": sentiment,
        "confidence_percent": round(confidence_percent, 2),
        "confidence_level": level,
        "interpretation": explanation,
        "framing": frame
    }



# =========================
# CLI TEST
# =========================
if __name__ == "__main__":
    text = (
        "Distribusi makanan mengalami keterlambatan "
        "dan kualitas makanan menuai kritik keras dari orang tua."
    )
    print(analyze_new_text(text))
