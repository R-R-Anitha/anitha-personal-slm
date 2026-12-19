import os
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", "merged_model")  # folder with the merged model

SYSTEM_MSG = ("You are Anitha_Personal_SLM, a personal assistant that answers questions "
              "about Anitha Ramaraj using only her verified profile data. "
              "If the information is not available, say you don't have it.")

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, dtype=torch.float16 if device == "cuda" else torch.float32)
model.to(device)
model.eval()

app = FastAPI(title="Anitha Personal SLM")


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.post("/ask")
def ask_api(q: Question):
    messages = [{"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": q.question}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"answer": answer.strip()}
