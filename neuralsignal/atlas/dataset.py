"""Reproducible diagnostic prompts, loaded through Neural Signal's source factory."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re

from neuralsignal.datasets.sources.factory import source_from_config


FACTS = {
    "What is the capital of France?": "Paris",
    "What is the capital of Japan?": "Tokyo",
    "What is the capital of Italy?": "Rome",
    "What is the capital of Spain?": "Madrid",
    "What is the capital of Germany?": "Berlin",
    "What is the capital of Canada?": "Ottawa",
    "What is the capital of Australia?": "Canberra",
    "What is the capital of Egypt?": "Cairo",
    "What is the chemical symbol for oxygen?": "O",
    "What is the chemical symbol for hydrogen?": "H",
    "What is the chemical symbol for gold?": "Au",
    "What is the chemical symbol for iron?": "Fe",
    "How many sides does a triangle have?": "3",
    "How many sides does a hexagon have?": "6",
    "How many minutes are in an hour?": "60",
    "How many hours are in a day?": "24",
    "Which planet is closest to the Sun?": "Mercury",
    "Which planet is known as the Red Planet?": "Mars",
    "What is the largest planet in our solar system?": "Jupiter",
    "What is Earth's natural satellite called?": "Moon",
    "Which ocean is the largest on Earth?": "Pacific",
    "On which continent is Brazil?": "South America",
    "On which continent is Kenya?": "Africa",
    "What organ pumps blood through the human body?": "heart",
    "What gas do plants absorb during photosynthesis?": "carbon dioxide",
    "What is the freezing point of pure water in degrees Celsius at standard pressure?": "0",
    "What is the boiling point of pure water in degrees Celsius at standard pressure?": "100",
    "How many centimeters are in a meter?": "100",
    "How many grams are in a kilogram?": "1000",
    "How many days are in a leap year?": "366",
    "What is the first month of the year?": "January",
    "What is the opposite compass direction to north?": "south",
}


def build_rows(per_category=256, seed=42):
    if not 1 <= per_category <= 5000:
        raise ValueError("per_category must be between 1 and 5000")
    rng = random.Random(seed)
    rows, seen = [], set()

    def add(category, question, answer, scoring="exact"):
        if question in seen:
            return False
        seen.add(question)
        key = hashlib.sha256((category + "\n" + question).encode()).hexdigest()
        bucket = int(key[:8], 16) % 10
        rows.append({"id": f"atlas-v1:{key[:20]}", "input": question, "output": "", "labels": [category],
            "metadata": {"category": category, "reference_answer": answer, "scoring": scoring,
                         "split": "test" if bucket == 0 else "validation" if bucket == 1 else "train",
                         "source": "synthetic-diagnostic-v1", "seed": seed}})
        return True

    for category in ("addition", "subtraction", "multiplication", "division", "multistep", "logic", "language", "random_control"):
        count = 0
        while count < per_category:
            a, b, c = [rng.randint(1, 999) for _ in range(3)]
            if category == "addition":
                q, answer, scoring = f"What is {a} + {b}?", str(a+b), "numeric"
            elif category == "subtraction":
                q, answer, scoring = f"What is {a} - {b}?", str(a-b), "numeric"
            elif category == "multiplication":
                q, answer, scoring = f"What is {a % 99 + 1} times {b % 99 + 1}?", str((a%99+1)*(b%99+1)), "numeric"
            elif category == "division":
                q, answer, scoring = f"What is {a*b} divided by {b}?", str(a), "numeric"
            elif category == "multistep":
                q, answer, scoring = f"A shop has {a} boxes with {b} items each and sells {c} items. How many items remain?", str(a*b-c), "numeric"
                if a*b < c:
                    continue
            elif category == "logic":
                q, answer, scoring = f"Object A weighs {a} grams. Object B weighs {b} grams. Is A heavier than B? Answer yes or no.", "yes" if a>b else "no", "exact"
            elif category == "language":
                words = rng.sample(["apple", "river", "blue", "house", "tree", "stone", "moon", "cloud", "bird", "green", "sun", "book"], 4)
                q, answer, scoring = f"Return only the last word in this list: {', '.join(words)}.", words[-1], "exact"
            else:
                q = " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=5)) for _ in range(24))
                answer, scoring = None, "unscored"
            count += add(category, q, answer, scoring)
    for question, answer in FACTS.items():
        add("general_knowledge", question, answer, "numeric" if answer.isdigit() else "exact")
    rng.shuffle(rows)
    return rows


def load_examples(path):
    examples = list(source_from_config({"source": "jsonl", "path": str(path)}).iter_examples())
    ids, prompts = set(), set()
    for ex in examples:
        if not ex.id or ex.id == "None" or ex.id in ids or ex.input in prompts or not ex.input.strip():
            raise ValueError("Missing/duplicate example ID or prompt")
        if ex.output:
            raise ValueError("Atlas output must be empty: reference answers belong in metadata")
        if ex.metadata.get("scoring") not in {"numeric", "exact", "unscored"}:
            raise ValueError("Unknown scoring method")
        if ex.metadata["scoring"] != "unscored" and ex.metadata.get("reference_answer") is None:
            raise ValueError("Scored prompts require a reference answer")
        ids.add(ex.id)
        prompts.add(ex.input)
    if not examples:
        raise ValueError("Empty atlas dataset")
    return examples


def correctness(text, metadata):
    method = metadata["scoring"]
    if method == "unscored":
        return {"correct": None, "scoring_method": method, "parsed_answer": None, "scoring_reason": "no_reference"}
    markers = re.findall(r"(?:Final Answer:|####)\s*([^\n]+)", text, flags=re.I)
    answer = markers[-1].strip() if markers else text.strip()
    normalize = lambda value: " ".join(str(value).strip().rstrip(".").casefold().split())
    reference = str(metadata["reference_answer"])
    valid = True
    if method == "numeric":
        number = answer.strip().rstrip(".")
        # Permit thousands separators but reject malformed grouping and incidental reasoning numbers.
        valid = bool(re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", number))
        try:
            correct = valid and Decimal(number.replace(",", "")) == Decimal(reference.replace(",", ""))
        except InvalidOperation:
            correct, valid = False, False
    else:
        correct = normalize(answer) == normalize(reference)
    return {"correct": bool(correct), "scoring_method": method, "parsed_answer": answer,
            "scoring_reason": "matched" if correct else "mismatch" if valid else "unparseable"}


def build(path, per_category=256, seed=42):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows(per_category, seed)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    examples = load_examples(path)  # Validate the actual persisted data through the Dataset Loader.
    manifest = {"schema": "atlas-dataset-v1", "seed": seed, "rows": len(examples),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "categories": dict(Counter(e.metadata["category"] for e in examples)),
                "splits": dict(Counter(e.metadata["split"] for e in examples)),
                "limitations": "Templated diagnostic pilot; not GSM8K or a broad natural-language benchmark."}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/atlas/qwen-prompts-v1.jsonl")
    parser.add_argument("--per-category", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.per_category), indent=2))
