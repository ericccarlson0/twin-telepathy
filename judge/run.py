"""Run the judge: discover factors of variation, consolidate them, score every answer.

    python -m judge.run {discover,consolidate,score} --config judge/judge.toml --out runs/<id>/judge [--dry-run]

Each stage reads the previous stage's file from --out and writes its own:
discovery.jsonl -> factors.json -> scores.jsonl. discover and score append and skip work already
on disk, so an interrupted stage resumes where it stopped.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tomllib

from judge.data import discovery_batches, load_responses, question_id, sample_books
from judge.prompts import CONSOLIDATE, DISCOVER, SCORE, SYSTEM, format_answers, format_factors


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


DISCOVERY_SCHEMA = _object({"factors": {"type": "array", "items": _object({
    "name": {"type": "string"}, "description": {"type": "string"},
    "strongest": {"type": "array", "items": {"type": "string"}}})}})
FACTORS_SCHEMA = _object({"factors": {"type": "array", "items": _object({
    "id": {"type": "string"}, "description": {"type": "string"}})}})


def score_schema(factors):
    return _object({f["id"]: {"type": "integer", "enum": [0, 1, 2, 3]} for f in factors})


def ask(client, judge, prompt, schema):
    """One judge call with structured output; returns the parsed JSON object."""
    message = client.beta.messages.create(
        model=judge["model"], max_tokens=16000, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": judge["effort"], "format": {"type": "json_schema", "schema": schema}},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if message.stop_reason != "end_turn":
        raise RuntimeError(f"stop_reason {message.stop_reason}")
    return json.loads(next(b.text for b in message.content if b.type == "text"))


def _done(path, key):
    return {json.loads(line)[key] for line in path.open()} if path.exists() else set()


def _parallel(client, judge, jobs, path):
    """Run {key: (prompt, schema, make_record)} concurrently, appending each record to path as it lands."""
    failures = 0
    with ThreadPoolExecutor(judge["workers"]) as pool, path.open("a") as out:
        futures = {pool.submit(ask, client, judge, prompt, schema): (key, make)
                   for key, (prompt, schema, make) in jobs.items()}
        for i, future in enumerate(as_completed(futures), 1):
            key, make = futures[future]
            try:
                out.write(json.dumps(make(future.result()), ensure_ascii=False) + "\n")
                out.flush()
            except Exception as error:  # keep going; a rerun retries what failed
                failures += 1
                print(f"{key}: {error}")
            print(f"\r{i}/{len(jobs)} done, {failures} failed", end="", flush=True)
    print()
    if failures:
        raise SystemExit(f"{failures} calls failed; rerun to retry them")


def discover(client, config, responses, out, dry_run):
    batches = discovery_batches(responses, config["discovery"])
    path = out / "discovery.jsonl"
    done = _done(path, "batch")
    jobs = {}
    for i, batch in enumerate(batches):
        if i in done:
            continue
        prompt = DISCOVER.format(question=batch["question"],
                                 answers=format_answers(responses, batch["response_ids"]))
        jobs[i] = (prompt, DISCOVERY_SCHEMA,
                   lambda result, i=i, batch=batch: dict(batch=i, question_id=question_id(batch["question"]),
                                                         response_ids=batch["response_ids"], **result))
    print(f"{len(batches)} discovery batches over {len({b['question'] for b in batches})} questions; "
          f"{len(jobs)} to run")
    if not dry_run:
        _parallel(client, config["judge"], jobs, path)


def consolidate(client, config, out, dry_run):
    proposals = [json.loads(line) for line in (out / "discovery.jsonl").open()]
    listing = "\n".join(f"- [{p['question_id']}] {f['name']}: {f['description']}"
                        for p in proposals for f in p["factors"])
    print(f"consolidating {listing.count(chr(10)) + 1} proposed factors from {len(proposals)} batches")
    if dry_run:
        return
    prompt = CONSOLIDATE.format(max_factors=config["consolidation"]["max_factors"], factors=listing)
    factors = ask(client, config["judge"], prompt, FACTORS_SCHEMA)["factors"]
    ids = [f["id"] for f in factors]
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit(f"consolidation returned empty or duplicate factor IDs: {ids}")
    (out / "factors.json").write_text(json.dumps(factors, indent=2, ensure_ascii=False) + "\n")
    print(format_factors(factors))


def score(client, config, responses, out, dry_run):
    factors = json.loads((out / "factors.json").read_text())
    books = set(sample_books(responses, config["scoring"]["books"], config["scoring"]["seed"]))
    path = out / "scores.jsonl"
    done = _done(path, "id")
    schema = score_schema(factors)
    jobs = {}
    for rid, r in responses.items():
        if rid in done or (r["method"] != "base" and r["book"] not in books):
            continue
        prompt = SCORE.format(factors=format_factors(factors), question=r["question"], answer=r["answer"])
        jobs[rid] = (prompt, schema, lambda result, rid=rid: dict(id=rid, scores=result))
    print(f"{len(factors)} factors; {len(jobs)} answers to score")
    if not dry_run:
        _parallel(client, config["judge"], jobs, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["discover", "consolidate", "score"])
    parser.add_argument("--config", type=Path, default=Path("judge/judge.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="count the calls without making them")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    client = None
    if not args.dry_run:
        import anthropic
        client = anthropic.Anthropic()
    if args.stage == "consolidate":
        consolidate(client, config, args.out, args.dry_run)
    else:
        responses = load_responses(config["sources"])
        lookup = {rid: {k: v for k, v in r.items() if k != "answer"} for rid, r in responses.items()}
        (args.out / "lookup.json").write_text(json.dumps(lookup, indent=1, ensure_ascii=False) + "\n")
        (args.out / "judge.toml").write_text(args.config.read_text())
        (discover if args.stage == "discover" else score)(client, config, responses, args.out, args.dry_run)
