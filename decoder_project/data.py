"""Read the official LitTx JSON Lines splits and score four-way predictions."""

import json

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

LABELS = ("treats", "conditional_treatment", "negative_treatment", "other")
CHOICES = ("A", "B", "C", "D")
SPLIT_FILES = {"train": "train.json", "val": "dev.json", "test": "test.json"}

SYSTEM = (
    "Classify the treatment relation between the marked therapy and condition "
    "using only the evidence in the sentence. Answer with exactly one letter."
)
OPTIONS = """A. Treats: the sentence asserts or implies a treatment relation.
B. Conditional treatment: the treatment effect is uncertain and contingent on an investigation or evaluation.
C. Negative treatment: the sentence indicates ineffectiveness, little or no supporting evidence, or worsening.
D. Other: none of these relations holds for the marked pair."""


def read_split(data_dir, split, limit=None):
    path = data_dir / SPLIT_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run (cd dataset && python decrypt.py).")

    examples = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                tokens, = row["sentences"]
                entities, = row["ner"]
                relations, = row["relations"]
                relation, = relations
                spans = {kind: (start, end) for start, end, kind in entities}
                subject = spans["SUBJ"]
                condition = spans["OBJ"]
                if (*subject, *condition) != tuple(relation[:4]):
                    raise ValueError("Relation and entity spans disagree")
                for start, end in (subject, condition):
                    if not 0 <= start <= end < len(tokens):
                        raise ValueError("Entity span falls outside the sentence")
                marked = tokens.copy()
                for (start, end), tag in sorted(
                    [(subject, "therapy"), (condition, "condition")], reverse=True
                ):
                    marked[end + 1:end + 1] = [f"</{tag}>"]
                    marked[start:start] = [f"<{tag}>"]
                examples.append({
                    "id": row["doc_key"],
                    "text": " ".join(marked),
                    "label": LABELS.index(relation[4]),
                })
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"Invalid LitTx example at {path}:{line_number}") from exc
            if len(examples) == limit:
                break
    if not examples:
        raise ValueError(f"No examples in {path}")
    return examples


def metrics(gold, predicted):
    scored = list(range(3))
    precision, recall, micro_f1, _ = precision_recall_fscore_support(
        gold, predicted, labels=scored, average="micro", zero_division=0
    )
    p, r, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=list(range(len(LABELS))), zero_division=0
    )
    return {
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(micro_f1),
        "macro_f1": float(f1[scored].mean()),
        "per_class": {
            label: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "label_order": list(LABELS),
        "confusion_matrix": confusion_matrix(
            gold, predicted, labels=list(range(len(LABELS)))
        ).tolist(),
    }
