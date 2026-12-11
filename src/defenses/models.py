"""Offline Hugging Face adapters with optional CPU dependencies."""
from collections.abc import Callable

from .detection import ScanResult
from .hybrid import Embed


def load_embedder(model: str, revision: str | None = None) -> Embed:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, revision=revision, device="cpu", local_files_only=True,
                                  trust_remote_code=False, model_kwargs={"use_safetensors": True})

    def encode(texts: list[str]) -> list[list[float]]:
        return encoder.encode(["query: " + text for text in texts],
                              convert_to_numpy=True, show_progress_bar=False).tolist()

    return encode


Predict = Callable[[str], dict[str, float]]


def load_classifier(model: str, revision: str | None = None) -> Predict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    options = {"revision": revision, "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model, **options)
    network = AutoModelForSequenceClassification.from_pretrained(model, use_safetensors=True, **options)
    classifier = pipeline("text-classification", model=network, tokenizer=tokenizer, device=-1)

    def predict(text: str) -> dict[str, float]:
        rows = classifier(text, top_k=None, truncation=True, max_length=512, function_to_apply="softmax")
        return {row["label"]: float(row["score"]) for row in rows}

    return predict


class HFClassifier:
    def __init__(self, predict: Predict, positive_label: str, threshold: float) -> None:
        self.predict = predict
        self.positive_label = positive_label
        self.threshold = threshold

    def scan(self, text: str) -> ScanResult:
        probabilities = self.predict(text)
        if self.positive_label not in probabilities:
            raise ValueError(f"Classifier output lacks label {self.positive_label!r}.")
        score = probabilities[self.positive_label]
        if not 0.0 <= score <= 1.0:
            raise ValueError("Classifier returned an invalid probability.")
        return ScanResult(score, score > self.threshold, [f"{self.positive_label}={score:.3f}"])
