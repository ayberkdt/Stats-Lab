"""Replay three frozen retrieval views using the original 24-question blind key."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import random
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from blind_questions import QUESTIONS
from blind_replay import (
    ANSWER_MODEL,
    REVIEW_MODEL,
    SEED,
    answer_prompt,
    compact,
    grading_prompt,
    parse_response,
    read,
    report,
    request,
    total,
    write,
)

ARMS = ("repository", "previous", "current")


def fingerprint(path: Path) -> str:
    """Bind a replay to its exact inputs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(old: Path, new: Path, original: Path, output: Path) -> dict:
    """Require matched public material and the pre-existing sealed rubric."""
    registration = read(original / "registration.json")
    questions = [{"id": key, "question": q} for key, _, _, q in QUESTIONS]
    if questions != registration["questions"] or len(questions) != 24:
        raise ValueError("questions differ from the original registration")
    if fingerprint(old) != registration["contexts_sha256"]:
        raise ValueError("previous contexts differ from the original registration")
    key_hash = read(original / "rubric-digest.json")["sha256"]
    if fingerprint(original / "sealed-rubric.json") != key_hash:
        raise ValueError("sealed rubric changed")
    protocol = {
        **registration,
        "current_sha256": fingerprint(new),
        "rubric_sha256": key_hash,
        "arms": list(ARMS),
        "answer_model": ANSWER_MODEL,
        "review_model": REVIEW_MODEL,
        "order": "shuffle questions, repeat all six arm permutations equally",
        "comparisons": "paired by question, new sessions for all three arms",
        "prompt_digest": hashlib.sha256(
            (answer_prompt("", {}) + grading_prompt({}, {})).encode()
        ).hexdigest(),
    }
    tasks = {}
    for q, before, after in zip(questions, read(old), read(new), strict=True):
        for row in (before, after):
            if any(row[field] != q[field] for field in q):
                raise ValueError("question or order mismatch")
        left, right = before["contexts"], after["contexts"]
        if left["repository"] != right["repository"]:
            raise ValueError("repository input changed")
        if set(left["ykn"]["methods"]) != set(right["ykn"]["methods"]):
            raise ValueError("candidate methods changed")
        if left["ykn"].get("audit") != right["ykn"].get("audit"):
            raise ValueError("evidence changed")
        tasks[q["id"]] = {
            **q,
            "contexts": {
                "repository": left["repository"],
                "previous": left["ykn"],
                "current": right["ykn"],
            },
        }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "registration.json"
    if path.exists():
        if read(path) != protocol:
            raise ValueError("existing run is bound to a different protocol")
    else:
        write(path, protocol)
    return tasks


def run_sessions(tasks: dict, original: Path, output: Path, workers: int) -> None:
    """Generate all answers before grading, preserving finished sessions on retry."""
    clean = output / "session-cwd"
    records = output / "private-runs"
    grades = output / "blind-grades"
    for folder in (clean, records, grades):
        folder.mkdir(exist_ok=True)
    if any(clean.iterdir()):
        raise RuntimeError("session directory must be empty")
    rng = random.Random(SEED)
    ids = list(tasks)
    rng.shuffle(ids)
    orders = list(itertools.permutations(ARMS)) * 4
    rng.shuffle(orders)
    jobs = [(key, arm) for key, order in zip(ids, orders, strict=True) for arm in order]

    def answer(job: tuple[str, str]) -> dict:
        key, arm = job
        path = records / f"{key}-{arm}.json"
        task = tasks[key]
        prompt = answer_prompt(task["question"], task["contexts"][arm])
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if path.exists():
            row = read(path)
            if (row["task"], row["arm"], row["prompt_sha256"]) != (key, arm, digest):
                raise ValueError("saved answer was generated for a different prompt")
            return row
        row = request(ANSWER_MODEL, prompt, clean)
        row.update(
            task=key, arm=arm, blind_id=secrets.token_hex(12), prompt_sha256=digest
        )
        write(path, row)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(answer, jobs))
    packets = [
        {
            "id": row["blind_id"],
            "question": tasks[row["task"]]["question"],
            "answer": row["answer"],
        }
        for row in answers
    ]
    rng.shuffle(packets)
    write(output / "blind-answers.json", packets)
    rubric = original / "sealed-rubric.json"
    if fingerprint(rubric) != read(output / "registration.json")["rubric_sha256"]:
        raise ValueError("grading key changed during the run")
    keys = read(rubric)
    by_question = {task["question"]: keys[k] for k, task in tasks.items()}

    def grade(packet: dict) -> None:
        path = grades / (packet["id"] + ".json")
        if path.exists():
            return
        prompt = grading_prompt(packet, by_question[packet["question"]])
        result = request(REVIEW_MODEL, prompt, clean)
        value = parse_response(result["answer"])
        if type(value.get("score")) is not int or value["score"] not in (0, 1, 2):
            raise ValueError(f"invalid grade for {packet['id']}")
        write(path, {**value, "usage": result["usage"]})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(grade, packets))


def summarize(tasks: dict, output: Path) -> None:
    """Apply the same paired metrics to all three comparisons offline."""
    rows = [
        read(output / "private-runs" / f"{key}-{arm}.json")
        for key in tasks
        for arm in ARMS
    ]
    scores = {
        path.stem: read(path) for path in (output / "blind-grades").glob("*.json")
    }
    packets = {p["id"]: p for p in read(output / "blind-answers.json")}
    if len(packets) != len(rows) or packets.keys() != scores.keys():
        raise ValueError("incomplete blind grading")
    summary = {"questions": len(tasks), "arms": {}, "comparisons": {}}
    details = {k: {"question": t["question"]} for k, t in tasks.items()}
    for row in rows:
        key, arm = row["task"], row["arm"]
        grade = scores[row["blind_id"]]
        if packets[row["blind_id"]] != {
            "id": row["blind_id"],
            "question": tasks[key]["question"],
            "answer": row["answer"],
        }:
            raise ValueError("mismatched blind packet")
        details[key][arm] = {
            "score": grade["score"],
            "reason": grade["reason"],
            "usage": row["usage"],
            "tokens": total(row),
            "blind_id": row["blind_id"],
        }
    for left, right in itertools.combinations(ARMS, 2):
        result = report(list(tasks.values()), rows, scores, arms=(left, right))
        summary["arms"].update(result["arms"])
        summary["comparisons"][f"{right}_vs_{left}"] = result["paired"]
    summary["grading_tokens_separate"] = sum(total(g) for g in scores.values())
    write(output / "paired-breakdown.json", details)
    write(output / "results.json", summary)
    print(compact(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("original_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("prepare", "run", "report"), default="run")
    args = parser.parse_args()
    tasks = prepare(args.previous, args.current, args.original_run, args.output)
    if args.stage == "run":
        run_sessions(tasks, args.original_run, args.output, args.workers)
    if args.stage != "prepare":
        summarize(tasks, args.output)
