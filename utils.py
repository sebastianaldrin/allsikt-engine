import nltk
import spacy
from nltk.corpus import stopwords
import json
import time

nltk.download('stopwords')
nlp = spacy.load("en_core_web_sm")


def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    words = text.lower().split()
    words = [word for word in words if word.isalnum() and word not in stop_words]
    return ' '.join(words)

from llm_client import make_client as _make_llm
def chat_gpt(prompt, max_retries=3, client=None,
             model=None,
             temperature=0.7, top_p=0.95, max_tokens=2000):
    if model is None:
        import os as _os
        model = _os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    if client is None:
        raise ValueError("Together client must be provided")
    
    retries = 0
    while retries < max_retries:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are an experienced news editor who writes detailed and informative article summaries in English."
                    "You always write thorough, detailed and informative summaries."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            retries += 1
            print(f"Error calling Together API (attempt {retries}): {e}")
            time.sleep(1)
    return "Could not generate response from Together API."


def get_source_criticism(source_name):
    """Optional per-source editorial note (e.g. credibility caveat).

    The engine ships with no source-criticism dataset. If you want per-source
    notes, populate `data/source_notes.json` as {source_name: "note"} and this
    will surface them. Returns a neutral default otherwise — never raises.
    """
    try:
        import os
        path = os.path.join(os.path.dirname(__file__), "data", "source_notes.json")
        if not os.path.exists(path):
            return "No criticism available."
        with open(path, "r", encoding="utf-8") as f:
            notes = json.load(f)
        key = (source_name or "").split(":")[0].strip().lower()
        for k, v in notes.items():
            if k.lower() == key:
                return v if isinstance(v, str) else (v.get("note") or "No criticism available.")
        return "No criticism available."
    except Exception:
        return "No criticism available."


def extract_entities(text):
    doc = nlp(text)
    entities = set()
    for ent in doc.ents:
        entities.add(ent.text)
    return entities


def calculate_ner_similarity(entities1, entities2):
    if not entities1 or not entities2:
        return 0.0
    return len(entities1.intersection(entities2)) / len(entities1.union(entities2))
