from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import json, asyncio, os, logging, tempfile, time
import httpx
import fitz
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("insurance_assistant")

load_dotenv()

# --- Adaptive async multi-key pool ---
class AdaptiveGroqAPIKeyPool:
    def __init__(self, keys, base_cooldown=30, max_cooldown=300, cooldown_multiplier=2.0):
        self.keys = keys
        self.base_cooldown = base_cooldown
        self.max_cooldown = max_cooldown
        self.cooldown_multiplier = cooldown_multiplier
        self.lock = asyncio.Lock()
        self.key_state = {
            k: {"cooldown_until": 0, "cooldown": base_cooldown, "failures": 0, "successes": 0, "usage_count": 0}
            for k in keys
        }

    async def get_key(self):
        while True:
            async with self.lock:
                now = time.time()
                ready_keys = [k for k, s in self.key_state.items() if s["cooldown_until"] <= now]
                if ready_keys:
                    chosen = sorted(ready_keys, key=lambda k: self.key_state[k]["failures"])[0]
                    self.key_state[chosen]["usage_count"] += 1
                    return chosen

                soonest_key = min(self.keys, key=lambda k: self.key_state[k]["cooldown_until"])
                wait = max(self.key_state[soonest_key]["cooldown_until"] - now, 0.1)
            logger.warning(f"All API keys cooling down, waiting {wait:.1f}s...")
            await asyncio.sleep(wait)

    async def mark_success(self, key):
        async with self.lock:
            s = self.key_state[key]
            s["successes"] += 1
            s["cooldown"] = self.base_cooldown

    async def mark_rate_limited(self, key):
        async with self.lock:
            s = self.key_state[key]
            s["failures"] += 1
            s["cooldown"] = min(s["cooldown"] * self.cooldown_multiplier, self.max_cooldown)
            s["cooldown_until"] = time.time() + s["cooldown"]
            logger.info(f"API key {key[:10]} cooling down for {s['cooldown']:.1f}s")

    async def mark_failure(self, key):
        async with self.lock:
            self.key_state[key]["failures"] += 1

# --- Config ---
groq_keys = os.getenv("GROQ_KEYS", "").split(",") if os.getenv("GROQ_KEYS") else [
    "gsk_key1", "gsk_key2", "gsk_key3"
]
groq_pool = AdaptiveGroqAPIKeyPool(groq_keys)

# --- App Setup ---
app = FastAPI(title="Cloud-Only Insurance Assistant", version="4.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# --- Models ---
class QueryRequest(BaseModel):
    query: str

class HackathonRequest(BaseModel):
    documents: str
    questions: List[str]

# --- Utilities ---
def extract_pdf_text(pdf_url: str) -> str:
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            with httpx.stream("GET", pdf_url, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes():
                    tmp.write(chunk)
            tmp_path = tmp.name

        doc = fitz.open(tmp_path)
        text = "\n\n".join(page.get_text() for page in doc)
        doc.close()
        os.unlink(tmp_path)
        return text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {str(e)}")

def find_relevant_sections(text: str, query: str, max_sections: int = 5) -> str:
    query_words = [w.lower() for w in query.split() if len(w) > 3 and w.lower() not in {'what', 'when', 'where', 'how', 'the', 'and', 'for'}]
    sections, current = [], ""
    for line in text.split('\n'):
        if line.strip() and (line.isupper() or any(k in line.lower() for k in ['section', 'clause', 'article', 'chapter']) or len(line) < 100):
            if current.strip(): sections.append(current.strip())
            current = line + '\n'
        else:
            current += line + '\n'
    if current.strip(): sections.append(current.strip())
    scored = sorted(((s, sum(w in s.lower() for w in query_words)) for s in sections), key=lambda x: x[1], reverse=True)
    return "\n\n---\n\n".join(s for s, score in scored[:max_sections])

async def groq_request(query: str, context: str) -> Dict:
    payload = {
        "model": "llama3-70b-8192",
        "messages": [
            {"role": "system", "content": "You are an expert insurance policy analyst. Respond only with JSON."},
            {"role": "user", "content": f"QUESTION: {query}\n\nPOLICY DOCUMENT:\n{context}"}
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
        "max_tokens": 2000
    }
    for _ in range(len(groq_keys) * 2):
        key = await groq_pool.get_key()
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post("https://api.groq.com/openai/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer {key}"})
        if r.status_code == 429:
            await groq_pool.mark_rate_limited(key)
            continue
        if r.status_code >= 400:
            await groq_pool.mark_failure(key)
            raise HTTPException(status_code=r.status_code, detail=r.text)
        await groq_pool.mark_success(key)
        try:
            return json.loads(r.json()["choices"][0]["message"]["content"])
        except Exception:
            return {"answer": r.text}
    raise HTTPException(status_code=500, detail="All Groq API attempts failed")

async def cloud_analysis(query: str, pdf_text: str) -> Dict:
    context = find_relevant_sections(pdf_text, query)
    if len(context) > 100000:
        context = context[:100000] + "\n\n[Context truncated...]"
    return await groq_request(query, context)

# --- Routes ---
@app.get("/")
def root():
    return {"message": "Cloud-Only Insurance Assistant v4.0", "status": "running"}

@app.post("/ask")
async def ask(req: QueryRequest):
    pdf_path = "data/Dataset1.pdf"
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="PDF not found")
    with open(pdf_path, 'rb') as f:
        doc = fitz.open(stream=f.read(), filetype="pdf")
        text = "\n\n".join(p.get_text() for p in doc)
    return await cloud_analysis(req.query, text)

@app.post("/hackrx/run")
async def hackathon(request: HackathonRequest, authorization: Optional[str] = Header(None)):
    pdf_text = extract_pdf_text(request.documents)
    answers = [ (await cloud_analysis(q, pdf_text)).get("answer", "Unable to determine") for q in request.questions ]
    return {"answers": answers}
