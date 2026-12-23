import csv
import json
import re
from collections import defaultdict
from pathlib import Path

EN = (
    "Route library requests to departments. L: physical loans, reservations, renewals and returns. "
    "C: catalog search, holdings and bibliographic records. E: digital full-text access and licenses. "
    "S: premises, facilities, opening hours and equipment. Classify the action requested."
)
RU = (
    "Направь обращения в отделы библиотеки. L: выдача, заказ, продление и возврат физических экземпляров. "
    "C: поиск по каталогу, наличие и библиографические записи. E: доступ к полным электронным текстам "
    "и лицензии. S: помещения, услуги в здании, часы работы и оборудование. Определи запрошенное действие."
)
EN_FORMAT = "One line per ticket: ID code followed by a brief reason."
RU_FORMAT = "Одна строка на обращение: ID, пробел, код, затем краткое обоснование."
COMPACT = "One line per ticket: ID code. Omit explanations and headings."
LABELS = "LCES"


def read_rows(name: str) -> list[dict]:
    with Path(name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prompt(instruction: str, layout: str, rows: list[dict]) -> str:
    tickets = "\n".join(f"{r['id']} {r['text']}" for r in rows)
    return f"{instruction}\n{layout}\n{tickets}"


def parse(reply: str, rows: list[dict]) -> dict[str, str]:
    answers = defaultdict(list)
    for line in reply.splitlines():
        match = re.fullmatch(r"\s*(\d+)\s+([LCES])\b.*", line)
        if match:
            answers[match[1]].append(match[2])
    return {
        r["id"]: answers[r["id"]][0] if len(answers[r["id"]]) == 1 else "?"
        for r in rows
    }


def scores(predictions: dict[str, str], rows: list[dict]) -> tuple[float, float]:
    truth = [r["label"] for r in rows]
    if any(t not in set(LABELS) for t in truth):
        raise ValueError("Every reference item needs a valid label.")
    pred = [predictions[r["id"]] for r in rows]
    f1 = []
    for label in LABELS:
        denom = truth.count(label) + pred.count(label)
        f1.append(2 * sum(t == p == label for t, p in zip(truth, pred)) / max(1, denom))
    return sum(t == p for t, p in zip(truth, pred)) / len(truth), sum(f1) / len(f1)


def append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(record, ensure_ascii=False), file=stream)
