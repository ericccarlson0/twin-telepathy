"""Run the judge: discover factors of variation, consolidate them, score every answer.

    python -m judge.run {discover,consolidate,score} --out runs/<id>/judge [--config judge/judge.toml]
                        [--backend api|agents] [--dry-run]

Each stage reads the previous stage's file from --out and writes its own:
discovery.jsonl -> factors.json -> scores.jsonl. Stages skip work already on disk, so an
interrupted stage resumes where it stopped.

--backend api (default) calls Claude through the API. --backend agents makes no calls: it writes
the same prompts to job files in <out>/agents/<stage>/jobs/, one per agent, and an agent (e.g. a
Claude Code subagent) writes its answers to the matching file in results/. Rerunning the stage
collects and validates those answers, then writes new job files for whatever is still missing.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import tomllib

from judge.data import discovery_batches, load_responses, question_id, sample_books
from judge.prompts import AGENT, CONSOLIDATE, CONSOLIDATE_MORE, DISCOVER, SCORE, SYSTEM, format_answers, format_factors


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


def valid(value, schema):
    """Check a result against the (small) subset of JSON Schema used above."""
    if "enum" in schema:
        return type(value) is int and value in schema["enum"]
    if schema["type"] == "object":
        return (isinstance(value, dict) and set(value) == set(schema["required"])
                and all(valid(value[k], schema["properties"][k]) for k in value))
    if schema["type"] == "array":
        return isinstance(value, list) and all(valid(v, schema["items"]) for v in value)
    return isinstance(value, str)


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


def call_api(client, judge, jobs, path):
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


def use_agents(jobs, path, folder, per_file, seed):
    """Collect valid answers from folder/results into path; write job files for the jobs still missing."""
    results, tasks = folder / "results", folder / "jobs"
    results.mkdir(parents=True, exist_ok=True)
    collected = invalid = 0
    with path.open("a") as out:
        for file in sorted(results.glob("*.jsonl")):
            for line in file.open():
                try:
                    item = json.loads(line)
                    key, result = str(item["key"]), item["result"]
                except (ValueError, KeyError, TypeError):
                    invalid += bool(line.strip())
                    continue
                if key in jobs:
                    if valid(result, jobs[key][1]):
                        out.write(json.dumps(jobs.pop(key)[2](result), ensure_ascii=False) + "\n")
                        collected += 1
                    else:
                        invalid += 1
    print(f"collected {collected} results ({invalid} invalid lines ignored); {len(jobs)} still to do")

    for old in tasks.glob("*.md") if tasks.exists() else []:
        old.unlink()
    tasks.mkdir(exist_ok=True)
    taken = [int(p.stem) for p in results.glob("*.jsonl") if p.stem.isdigit()]
    keys = sorted(jobs)
    random.Random(seed).shuffle(keys)  # mix questions, methods and books within each file
    for n, start in enumerate(range(0, len(keys), per_file), max(taken, default=-1) + 1):
        chunk = keys[start:start + per_file]
        prompts = [jobs[k][0] for k in chunk]
        shared = os.path.commonprefix(prompts)
        shared = shared[:shared.rfind("\n") + 1]
        items = "\n\n".join(f"## Item {k}\n\n{p[len(shared):]}" for k, p in zip(chunk, prompts))
        (tasks / f"{n:03}.md").write_text(AGENT.format(
            n=len(chunk), job=f"{n:03}", results=(results / f"{n:03}.jsonl").resolve(),
            schema=json.dumps(jobs[chunk[0]][1]), system=SYSTEM, shared=shared, items=items))
    if keys:
        print(f"wrote {-(-len(keys) // per_file)} job files to {tasks}")


def discover_jobs(config, responses, out):
    batches = discovery_batches(responses, config["discovery"])
    done = {r["batch"] for r in map(json.loads, (out / "discovery.jsonl").open())} \
        if (out / "discovery.jsonl").exists() else set()
    jobs = {}
    for i, batch in enumerate(batches):
        if i in done:
            continue
        prompt = DISCOVER.format(question=batch["question"],
                                 answers=format_answers(responses, batch["response_ids"]))
        jobs[f"b{i:03}"] = (prompt, DISCOVERY_SCHEMA,
                            lambda result, i=i, batch=batch: dict(
                                batch=i, question_id=question_id(batch["question"]),
                                response_ids=batch["response_ids"], **result))
    print(f"{len(batches)} discovery batches over {len({b['question'] for b in batches})} questions; "
          f"{len(jobs)} to run")
    return jobs, out / "discovery.jsonl"


def consolidate_jobs(config, out, more=0):
    """Merge the discovery proposals into factors; with more > 0, add at least that many to factors.json."""
    existing = json.loads((out / "factors.json").read_text()) if (out / "factors.json").exists() else []
    if existing and not more:
        print(f"{out / 'factors.json'} exists; pass --more N to add factors")
        return {}, out / "consolidation.jsonl"
    proposals = [json.loads(line) for line in (out / "discovery.jsonl").open()]
    listing = "\n".join(f"- [{p['question_id']}] {f['name']}: {f['description']}"
                        for p in proposals for f in p["factors"])
    print(f"consolidating {listing.count(chr(10)) + 1} proposed factors from {len(proposals)} batches")
    if more:
        prompt = CONSOLIDATE_MORE.format(more=more, existing=format_factors(existing), factors=listing)
    else:
        prompt = CONSOLIDATE.format(max_factors=config["consolidation"]["max_factors"], factors=listing)

    def make(result):
        ids = [f["id"] for f in existing + result["factors"]]
        if len(ids) < len(existing) + max(more, 1) or len(set(ids)) != len(ids):
            raise ValueError(f"consolidation returned too few or duplicate factor IDs: {ids}")
        return existing + result["factors"]
    return {f"factors{len(existing) or ''}": (prompt, FACTORS_SCHEMA, make)}, out / "consolidation.jsonl"


def save_factors(out):
    """Copy the consolidated factor list (the last consolidation record) to factors.json."""
    factors = json.loads((out / "consolidation.jsonl").read_text().splitlines()[-1])
    (out / "factors.json").write_text(json.dumps(factors, indent=2, ensure_ascii=False) + "\n")
    print(format_factors(factors))


def score_jobs(config, responses, out):
    """Score every answer on each factor it has no score for yet (factors added later get their own pass)."""
    factors = json.loads((out / "factors.json").read_text())
    books = set(sample_books(responses, config["scoring"]["books"], config["scoring"]["seed"]))
    path = out / "scores.jsonl"
    scored = {}
    for line in path.open() if path.exists() else []:
        record = json.loads(line)
        scored.setdefault(record["id"], set()).update(record["scores"])
    jobs = {}
    for rid, r in responses.items():
        missing = [f for f in factors if f["id"] not in scored.get(rid, set())]
        if not missing or (r["method"] != "base" and r["book"] not in books):
            continue
        prompt = SCORE.format(factors=format_factors(missing), question=r["question"], answer=r["answer"])
        key = f"{rid}+{len(scored[rid])}" if rid in scored else rid  # distinct from an earlier pass's keys
        jobs[key] = (prompt, score_schema(missing), lambda result, rid=rid: dict(id=rid, scores=result))
    print(f"{len(factors)} factors; {len(jobs)} answers to score")
    return jobs, path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["discover", "consolidate", "score"])
    parser.add_argument("--config", type=Path, default=Path("judge/judge.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["api", "agents"], default="api")
    parser.add_argument("--more", type=int, default=0, help="consolidate: add at least this many factors")
    parser.add_argument("--dry-run", action="store_true", help="count the jobs without running them")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "consolidate":
        jobs, path = consolidate_jobs(config, args.out, args.more)
    else:
        only = [line.strip() for f in config["questions_files"] for line in Path(f).open() if line.strip()] \
            if "questions_files" in config else None
        responses = load_responses(config["sources"], only)
        lookup = {rid: {k: v for k, v in r.items() if k != "answer"} for rid, r in responses.items()}
        (args.out / "lookup.json").write_text(json.dumps(lookup, indent=1, ensure_ascii=False) + "\n")
        (args.out / "judge.toml").write_text(args.config.read_text())
        jobs, path = (discover_jobs(config, responses, args.out) if args.stage == "discover"
                      else score_jobs(config, responses, args.out))
    if args.dry_run or not jobs:
        return
    if args.backend == "agents":
        use_agents(jobs, path, args.out / "agents" / args.stage,
                   config["agents"][f"{args.stage}_per_file"], config["agents"]["seed"])
    else:
        import anthropic
        call_api(anthropic.Anthropic(), config["judge"], jobs, path)
    if args.stage == "consolidate" and path.exists() and path.read_text().strip():
        save_factors(args.out)


if __name__ == "__main__":
    main()
