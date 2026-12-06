import re
import joblib
import gradio as gr

# Load the trained models (saved from the Colab notebook)
models = joblib.load("sentiment_system.pkl")
combined = models["combined"]   # TF-IDF + SVM for Urdu and Roman Urdu
pashto = models["pashto"]       # separate TF-IDF + SVM for Pashto

PASHTO_LETTERS = set("ډړښږڼېۍټځڅ")


def clean(t):
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+|@\w+|#", " ", t)
    t = t.replace("ي", "ی").replace("ك", "ک").replace("ە", "ہ")
    t = re.sub(r"[\u064B-\u065F\u0670]", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def detect_lang(text):
    if re.search(r"[\u0600-\u06FF]", text):
        return "pashto" if any(ch in PASHTO_LETTERS for ch in text) else "urdu"
    return "roman_urdu"


def analyze(text):
    if not text or not text.strip():
        return "-", "Please write a review."
    lang = detect_lang(text)
    c = clean(text)
    if not c:
        return lang, "Text is empty after cleaning."
    model = pashto if lang == "pashto" else combined
    return lang, model.predict([c])[0]


examples = [
    ["yeh product bohat acha hai, mujhe pasand aya"],
    ["service bohat kharab thi, paisa zaya hogaya"],
    ["کھانا بہت مزیدار تھا"],
    ["ڈیلیوری بہت دیر سے آئی"],
    ["دا ډېر ښه خدمت و"],
    ["دا ډېر خراب محصول دی"],
]

kwargs = dict(
    fn=analyze,
    inputs=gr.Textbox(lines=4, label="Write a review (Urdu, Pashto, or Roman Urdu)"),
    outputs=[gr.Textbox(label="Detected language"), gr.Textbox(label="Sentiment")],
    title="Urdu / Pashto Review Sentiment Analyzer",
    description="Classifies a review as positive, negative, or neutral. "
                "Classical ML model (TF-IDF + SVM). Accuracy is about 57-63%, see README for limits.",
    examples=examples,
)
try:
    demo = gr.Interface(flagging_mode="never", **kwargs)
except TypeError:
    demo = gr.Interface(allow_flagging="never", **kwargs)

if __name__ == "__main__":
    demo.launch()
