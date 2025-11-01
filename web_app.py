from fastapi import FastAPI
from pydantic import BaseModel
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import requests
from pywebio.input import textarea, actions
from pywebio.output import put_html, put_markdown, put_text
from pywebio.platform.fastapi import webio_routes

# -----------------------------
# 🔹 Initialize FastAPI
# -----------------------------
app = FastAPI(title="Fake News Detector")

# -----------------------------
# 🔹 Load BERT Model
# -----------------------------
model_path = "AyushSingh2278/fake-news-detector"


print("🔹 Loading BERT model and tokenizer...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BertForSequenceClassification.from_pretrained(model_path)
tokenizer = BertTokenizer.from_pretrained(model_path)
model.to(device)
model.eval()
print("✅ Model loaded successfully on:", device)

# -----------------------------
# 🔹 News API Config
# -----------------------------
NEWS_API_KEY = "acecd784db54483ca44ec29ddc78160c"
NEWS_API_URL = "https://newsapi.org/v2/everything"

# -----------------------------
# 🔹 Helper: Predict via BERT
# -----------------------------
def predict_news_bert(text: str):
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=256
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)

    pred_label = torch.argmax(probs, dim=1).item()
    confidence = probs[0, pred_label].item() * 100
    result = "Fake" if pred_label == 1 else "Real"
    return result, round(confidence, 2)

# -----------------------------
# 🔹 Helper: Verify via NewsAPI
# -----------------------------
def verify_with_newsapi(query: str):
    params = {"q": query, "apiKey": NEWS_API_KEY, "language": "en", "pageSize": 5}
    response = requests.get(NEWS_API_URL, params=params)
    data = response.json()

    if data.get("status") != "ok":
        return False, f"Error: {data.get('message', 'API request failed.')}"

    articles = data.get("articles", [])
    return (len(articles) > 0), articles  # True if at least one match found

# -----------------------------
# 🔹 Hybrid Logic
# -----------------------------
def hybrid_detect(news_text):
    bert_result, bert_conf = predict_news_bert(news_text)
    api_result, api_data = verify_with_newsapi(news_text)

    if api_result or bert_result == "Real":
        final_result = "Real"
    else:
        final_result = "Fake"

    return {
        "bert_prediction": bert_result,
        "bert_confidence": bert_conf,
        "newsapi_match": api_result,
        "final_result": final_result,
        "sources": api_data if api_result else []
    }

# -----------------------------
# 🔹 API Endpoint
# -----------------------------
class NewsItem(BaseModel):
    text: str

@app.post("/predict")
def predict(news: NewsItem):
    return hybrid_detect(news.text)

# -----------------------------
# 🔹 Web UI
# -----------------------------
async def detect_news_ui():
    put_markdown("## 📰 Fake News Detector")
    put_markdown("Enter a news headline or article to verify its authenticity")

    while True:
        text = await textarea("Enter your news article or title:", rows=6, placeholder="e.g. Taliban FM visits India")
        result = hybrid_detect(text)

        color = "green" if result["final_result"] == "Real" else "red"
        put_html(f"<h2>✅ Verdict: <span style='color:{color};'>{result['final_result']}</span></h2>")

        if result["newsapi_match"]:
            put_markdown("### 🔗 Matching News Sources:")
            for art in result["sources"]:
                put_html(f"<p>• <a href='{art['url']}' target='_blank'>{art['title']}</a> ({art['source']['name']})</p>")

        again = await actions(
            label="Do you want to check another article?",
            buttons=[{"label": "Yes", "value": True}, {"label": "No", "value": False}],
        )
        if not again:
            put_text("👋 Thank you for using the  Fake News Detector!")
            break

# -----------------------------
# 🔹 Integrate PyWebIO with FastAPI
# -----------------------------
for route in webio_routes(detect_news_ui):
    route.path = "/web" + route.path
    app.routes.append(route)

# -----------------------------
# 🔹 Root Endpoint
# -----------------------------
@app.get("/")
def index():
    return {
        "message": "Welcome to the Fake News Detector",
        "API endpoint": "/predict",
        "Web UI": "/web",
    }

# -----------------------------
# 🔹 Run App
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=True)
