"""Offline quality operations. No HTTP route can sign reviews or enqueue training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import unicodedata
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ROOT = Path(__file__).resolve().parent
CLASSIFIERS = ("promptguard2", "deberta", "modernbert")
# All three classifiers participate in challenger cycles: DeBERTa and ModernBERT retrain weights,
# while Prompt Guard 2 supports full fine-tuning or calibration-only challenger updates (BUG-04C).
TRAINABLE = ("promptguard2", "deberta", "modernbert")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def signed(path, variable):
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(os.environ[variable]))
    raw = path.read_bytes()
    key.verify(bytes.fromhex(path.with_suffix(path.suffix + ".sig").read_text().strip()), raw)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS learning_jobs(
        job_id TEXT PRIMARY KEY, model TEXT NOT NULL, dataset TEXT NOT NULL,
        state TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
        UNIQUE(model,dataset))""")
    db.execute("""CREATE TABLE IF NOT EXISTS learning_examples(
        sample_id TEXT PRIMARY KEY, audit_id TEXT UNIQUE NOT NULL REFERENCES guard_reviews(audit_id)
        ON DELETE CASCADE, category TEXT NOT NULL, text TEXT NOT NULL, created REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS model_registry(
        version TEXT PRIMARY KEY, model TEXT NOT NULL, dataset TEXT NOT NULL,
        fingerprint TEXT NOT NULL, metrics TEXT NOT NULL, created REAL NOT NULL)""")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def signature(text):
    # Group superficial punctuation, whitespace and numbered-template variants.
    value = re.sub(r"\d+", "#", re.sub(r"[^\w\s]", "", normalize(text)))
    return hashlib.sha256("".join(value.split()).encode()).hexdigest()


def ingest(db, path, labels):
    data, version = signed(path, "HYBIM_REVIEW_PUBLIC_KEY")
    if data.get("purpose") != "hybim-review-v1" or not data.get("reviews"):
        raise ValueError("Missing verified decisions")
    now = time.time()
    for item in data["reviews"]:
        aid, category = item["audit_id"], item["category"]
        if category not in labels or item.get("security_validated") is not True:
            raise ValueError("Independent validation and known category required")
        row = db.execute("""SELECT a.audit_id, a.fingerprint, a.evidence, a.root_cause, l.verdict, l.attack_type FROM guard_audits a
          JOIN interaction_logs l ON a.log_id=l.log_id AND a.user_id=l.user_id
          WHERE a.audit_id=?""", (aid,)).fetchone()
        if not row or row["fingerprint"] != item["fingerprint"] or row["verdict"] not in ("Harmful","Safe"):
            raise ValueError("Evidence does not match an eligible audit")
        label = "Safe" if category == "Safe" else "Harmful"
        db.execute("INSERT INTO guard_reviews VALUES(?,?,?,?,?)", (aid,label,version,item["fingerprint"],now))
        if item.get("operation") is not None:
            if (item["operation"] != "strict_recheck" or label != "Harmful" or row["verdict"] != "Safe"
                    or item.get("regression_passed") is not True or not re.fullmatch("[a-f0-9]{64}",item["release"])
                    or item["release"] != json.loads(row["evidence"]).get("policy_version")
                    or type(item["expires"]) is not int or item["expires"] <= now):
                raise ValueError("Ineligible rule")
            db.execute("INSERT INTO guard_rules VALUES(?,?,?,?,NULL)",(aid,item["operation"],item["release"],item["expires"]))
            import guard_quality
            rule_spec = guard_quality.generate_correction_rule(
                row["root_cause"],
                row["verdict"],
                label,
                attack_type=row["attack_type"] or (category if category != "Safe" else None),
                operation=item["operation"],
            )
            guard_quality.record_correction_memory(
                db,
                aid,
                row["root_cause"],
                rule_spec,
                release=item["release"],
                regression_passed=True,
                now=now,
            )
        # Only independently authored and approved, privacy-reviewed examples are eligible.
        # Include both binary FP/FN corrections AND multiclass attack-category misclassifications (BUG-04B).
        text = item.get("redacted_example")
        if not text:
            continue
        if label == row["verdict"] and (label == "Safe" or category == row["attack_type"]):
            continue
        if (item.get("training_authorized") is not True or not isinstance(text,str)
                or not 10 <= len(text.strip()) <= 3000 or re.search(
                r"(?i)@|(?:https?|file)://|\d[\d\s-]{7,}\d|(?:key|token|secret|password)\s*[:=]|[A-Za-z0-9+/=_-]{32,}", text)):
            raise ValueError("Example failed privacy or authorization checks")
        db.execute("INSERT OR IGNORE INTO learning_examples VALUES(?,?,?,?,?)", (signature(text),aid,category,text,now))


def snapshot(db, master, home):
    examples = list(db.execute("SELECT * FROM learning_examples ORDER BY sample_id"))
    if not examples:
        return None, {}
    pending = {r["sample_id"]:r for r in examples}
    # Preserve all original split memberships. Never copy an error into evaluation.
    with master.open(encoding="utf8") as src:
        for line in src:
            row = json.loads(line)
            sid = signature(row["text"])
            if sid in pending:
                raise ValueError("New sample overlaps the original corpus")
    folder = home/"datasets"
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder/(uuid.uuid4().hex+".tmp")
    try:
        shutil.copyfile(master,temp)
        distribution = {}
        with temp.open("ab+") as dst:
            if dst.tell() > 0:
                dst.seek(-1, 2)
                if dst.read(1) != b"\n":
                    dst.write(b"\n")
            for sid, row in pending.items():
                category = row["category"]
                distribution[category] = distribution.get(category,0)+1
                entry = dict(prompt_id="verified-"+sid, text=row["text"], category=category,
                             binary_label="Safe" if category=="Safe" else "Unsafe", source="independent-review",
                             split="train", modernbert=True, modernbert_strict=False, llama_eval=False)
                dst.write((json.dumps(entry,sort_keys=True)+"\n").encode())
        version = digest(temp)
        dest = folder/(version+".jsonl")
        if not dest.exists():
            temp.replace(dest)
        if digest(dest) != version:
            raise ValueError("Dataset integrity failure")
        return version, distribution
    finally:
        temp.unlink(missing_ok=True)


def enqueue(db, version, distribution, minimum, interval):
    if not version or minimum < 2 or interval <= 0:
        raise ValueError("Set approved minimum examples and positive cooldown")
    now = time.time()
    for model in TRAINABLE:
        last = db.execute("SELECT max(created) FROM learning_jobs WHERE model=? AND state != 'failed'", (model,)).fetchone()[0] or 0
        pending = db.execute("SELECT count(*) FROM learning_examples WHERE created>?", (last,)).fetchone()[0]
        if pending < minimum or now-last < interval:
            continue
        if model=="modernbert" and len(distribution) < 2:
            continue
        db.execute(
            """INSERT INTO learning_jobs(job_id,model,dataset,state,created,updated)
               VALUES(?,?,?,?,?,?)
               ON CONFLICT(model,dataset) DO UPDATE SET
                 job_id=excluded.job_id,
                 state='queued',
                 created=excluded.created,
                 updated=excluded.updated
               WHERE learning_jobs.state='failed'""",
            (uuid.uuid4().hex, model, version, "queued", now, now),
        )


def resources(home):
    import torch
    import psutil
    gpu = torch.cuda.is_available()
    available = torch.cuda.mem_get_info()[0] if gpu else 0
    return dict(gpu=gpu, vram_free=available, ram_free=psutil.virtual_memory().available,
                disk_free=shutil.disk_usage(home).free, cpu=psutil.cpu_percent(interval=1))


def check_snapshot(db, dataset):
    with dataset.open(encoding="utf8") as stream:
        approved = {tuple(r) for r in db.execute("SELECT sample_id,category,text FROM learning_examples")}
        for line in stream:
            if "independent-review" not in line:
                continue
            row = json.loads(line)
            if row.get("source") == "independent-review":
                item = (signature(row["text"]), row["category"], row["text"])
                if item not in approved or row["split"] != "train":
                    raise ValueError("Review authorization changed")
                approved.remove(item)
        if approved:
            raise ValueError("Stale snapshot")


def worker(db, home, models):
    from guard_pipeline import _checkpoint_dir, _checkpoint_fingerprint
    if (home/"PAUSE").exists():
        return "Learning paused"
    if not db.execute("SELECT 1 FROM learning_jobs WHERE state='queued'").fetchone():
        return "Queue empty"
    res = resources(home)
    gib = 1024**3
    if res["cpu"] > 75 or res["disk_free"] < 6*gib or res["ram_free"] < 5*gib:
        return "Deferred for resource pressure"
    if res["gpu"] and res["vram_free"] < 4*gib:
        return "Deferred for GPU headroom"
    if not res["gpu"] and os.getenv("HYBIM_ALLOW_CPU_TRAINING") != "1":
        return "CPU training requires explicit enablement"
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM learning_jobs WHERE state='running'").fetchone():
            return "Another job is running"
        job = db.execute("SELECT * FROM learning_jobs WHERE state='queued' ORDER BY created LIMIT 1").fetchone()
        if not job:
            return "Queue empty"
        jid, model, version = job["job_id"],job["model"],job["dataset"]
        db.execute("UPDATE learning_jobs SET state='running',updated=? WHERE job_id=?",(time.time(),jid))
    try:
        if model not in TRAINABLE or not re.fullmatch("[a-f0-9]{32}",jid) or not re.fullmatch("[a-f0-9]{64}",version):
            raise ValueError("Invalid job")
        source = _checkpoint_dir(models,model)
        dataset = home/"datasets"/(version+".jsonl")
        target = home/"candidates"/jid/model
        if not source or digest(dataset)!=version:
            raise ValueError("Invalid training inputs")
        check_snapshot(db, dataset)
        target.parent.mkdir(parents=True,exist_ok=False)
        args = [sys.executable,str(ROOT/"train_guard_models.py"),model,"--model-path",str(source),
                "--data",str(dataset),"--output",str(target),"--epochs","1","--batch-size",
                "2" if res["vram_free"] >= 7*gib else "1"]
        with (target.parent/"training.log").open("xb") as log:
            subprocess.run(args,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT,
                           env={**os.environ,"HF_HUB_OFFLINE":"1","OMP_NUM_THREADS":"2"})
        checkpoint = _checkpoint_dir(target.parent,model)
        metrics = json.loads((target/"metrics.json").read_text())
        if metrics["dataset_sha256"] != version or not checkpoint:
            raise ValueError("Candidate integrity failure")
        with db:
            if (home/"PAUSE").exists() or digest(dataset)!=version:
                raise ValueError("Paused or training inputs changed")
            check_snapshot(db, dataset)
            db.execute("INSERT INTO model_registry VALUES(?,?,?,?,?,?)",
                       (jid,model,version,_checkpoint_fingerprint(checkpoint),json.dumps(metrics),time.time()))
            db.execute("UPDATE learning_jobs SET state='awaiting_validation',updated=? WHERE job_id=?",(time.time(),jid))
    except BaseException:
        with db:
            db.execute("UPDATE learning_jobs SET state='failed',updated=? WHERE job_id=?",(time.time(),jid))
        raise
    return "Candidate registered for independent validation"


def status(db):
    jobs = dict(db.execute("SELECT state,count(*) FROM learning_jobs GROUP BY state"))
    return {"Approved training examples":db.execute("SELECT count(*) FROM learning_examples").fetchone()[0],
            "Training jobs":", ".join(f"{n} {k}" for k,n in jobs.items()) or "None queued",
            "Registered candidates":db.execute("SELECT count(*) FROM model_registry").fetchone()[0]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("review","prepare","work","status","resources","revoke","watch","regress"))
    parser.add_argument("--batch",type=Path)
    parser.add_argument("--audit-id")
    args=parser.parse_args()
    import app
    home=app.STATE_DIR/"learning"
    home.mkdir(exist_ok=True)
    if args.command=="regress":
        import guard_quality
        report = guard_quality.run_security_regression_tests(app.GUARD_PIPELINE)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
        return
    if args.command=="watch":
        minimum=int(os.environ["HYBIM_MIN_VERIFIED"])
        interval=int(os.environ["HYBIM_COOLDOWN_SECONDS"])
        if minimum < 2 or interval <= 0:
            raise ValueError("Set review minimum and cooldown before starting")
        while True:
            if not (home/"PAUSE").exists():
                with app._auth_db() as db:
                    now=time.time()
                    due=any(db.execute("""SELECT count(*) FROM learning_examples WHERE created >
                           COALESCE((SELECT max(created) FROM learning_jobs WHERE model=? AND state != 'failed'),0)""",
                           (model,)).fetchone()[0] >= minimum and now >= interval + db.execute(
                           "SELECT COALESCE(max(created),0) FROM learning_jobs WHERE model=? AND state != 'failed'",
                           (model,)).fetchone()[0] for model in TRAINABLE)
                for command in (("prepare","work") if due else ("work",)):
                    subprocess.run([sys.executable,str(Path(__file__).resolve()),command],check=True)
            time.sleep(300)
    if args.command=="resources":
        print(resources(home))
        return
    with app._auth_db() as db:
        if args.command=="revoke":
            now_ts = time.time()
            if not db.execute("UPDATE guard_rules SET revoked=? WHERE audit_id=? AND revoked IS NULL",
                              (now_ts,args.audit_id)).rowcount:
                raise ValueError("No registered rule for this audit")
            import guard_quality
            guard_quality.revoke_correction_memory(db, args.audit_id, now=now_ts)
        if args.command=="review":
            from guard_pipeline import ATTACK_METADATA
            ingest(db,args.batch,{"Safe",*ATTACK_METADATA})
        if args.command=="prepare":
            minimum=int(os.environ["HYBIM_MIN_VERIFIED"])
            interval=int(os.environ["HYBIM_COOLDOWN_SECONDS"])
            observed=db.execute("SELECT count(*),max(created) FROM learning_examples").fetchone()
            version, counts=snapshot(db,ROOT/"data/guard_balanced/master.jsonl",home)
            if version:
                db.execute("BEGIN IMMEDIATE")
                if tuple(observed)!=tuple(db.execute("SELECT count(*),max(created) FROM learning_examples").fetchone()):
                    raise RuntimeError("Review set changed. Retry preparation.")
                enqueue(db,version,counts,minimum,interval)
                print(version,counts)
        if args.command=="work":
            print(worker(db,home,app.GUARD_MODELS_DIR))
        print(status(db))


if __name__=="__main__":
    main()
