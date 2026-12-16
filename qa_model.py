import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

class LocalDocumentQA:
    def __init__(self):
        model_name = "distilbert-base-cased-distilled-squad"
        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunks: list[dict] = []
        self.tfidf_matrix = None
        print("Local Q&A model ready!")

    def clear(self):
        self.chunks.clear()
        self.tfidf_matrix = None

    def index_chunks(self, new_chunks: list[dict]):
        self.chunks.extend(new_chunks)
        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def _extract_answer(self, question: str, context: str) -> tuple[str, float]:
        inputs = self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        start_idx = torch.argmax(outputs.start_logits).item()
        end_idx = torch.argmax(outputs.end_logits).item() + 1

        start_prob = torch.softmax(outputs.start_logits, dim=-1)[0][start_idx].item()
        end_prob = torch.softmax(outputs.end_logits, dim=-1)[0][end_idx - 1].item()
        confidence = (start_prob + end_prob) / 2

        answer_tokens = inputs["input_ids"][0][start_idx:end_idx]
        answer_text = self.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
        return answer_text, confidence

    def answer_question(self, question: str) -> dict:
        if not self.chunks or self.tfidf_matrix is None:
            return {"error": "No documents uploaded yet. Please upload PDFs first via /upload."}

        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_k = min(3, len(self.chunks))
        top_indices = scores.argsort()[-top_k:][::-1]

        top_chunk = self.chunks[top_indices[0]]
        best_answer = {
            "answer": "Could not pinpoint a single phrase—see matched_text below.",
            "confidence": 0.0,
            "source_file": top_chunk["source"],
            "page_number": top_chunk["page"],
            "matched_text": top_chunk["text"]
        }

        for idx in top_indices:
            chunk = self.chunks[idx]
            answer_text, confidence = self._extract_answer(question, chunk["text"])
            if answer_text and confidence > best_answer["confidence"]:
                best_answer = {
                    "answer": answer_text,
                    "confidence": round(float(confidence), 4),
                    "source_file": chunk["source"],
                    "page_number": chunk["page"],
                    "matched_text": chunk["text"]
                }

        return best_answer
