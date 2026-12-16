#!/usr/bin/env python3
"""Collect and check candidate terms for the cheapspr dictionary. See SKILL.md."""

import argparse
import gzip
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

HOME = Path.home()
DATA = Path(os.environ.get("CHEAPSPR_DATA_DIR") or Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local/share") / "cheapspr")
CLAUDE = Path(os.environ.get("CLAUDE_CONFIG_DIR") or HOME / ".claude") / "projects"
WORD = re.compile(r"[^\W\d_][\w]*(?:[.'’+#-][^\W_]+)*|\d+[^\W\d_]\w*")
# Longer messages are mostly pasted logs and documents.
MAX_MESSAGE = 2000
NOISE = re.compile(
    r"```.*?```|<(\w[\w-]*)[^>]*>.*?</\1>|https?://\S+|\S+@\S+|(?:~|\.{0,2})/[\w./-]+|[\w.-]+/[\w./-]+|@\S+", re.S
)


def key(word):
    return re.sub(r"[\W_]", "", word).lower()


def secret_like(word):
    digits = sum(c.isdigit() for c in word)
    return len(word) > 24 or (len(word) >= 8 and digits >= 3) or re.fullmatch(r"[0-9a-f]{7,}", word)


def words_of(text):
    """(word, surrounding text). A capital that only starts a sentence is dropped."""
    text = NOISE.sub(" ", text)
    out = []
    for m in WORD.finditer(text):
        w = m.group()
        if secret_like(w) or re.search("['’]", w):
            continue
        if w.istitle() and re.search(r"(^|[.!?:\n])\W*$", text[max(0, m.start() - 4) : m.start()]):
            w = w.lower()
        out.append((w, text[max(0, m.start() - 35) : m.end() + 35]))
    return out


def git(folder, *args):
    r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, errors="ignore")
    return r.stdout if r.returncode == 0 else ""


def project_name(folder, cache={}):
    """Same name for a repository, its subfolders and its worktrees (also deleted Orca ones)."""
    if folder not in cache:
        common = git(folder, "rev-parse", "--path-format=absolute", "--git-common-dir").strip() if os.path.isdir(folder) else ""
        orca = re.search(r"/orca/workspaces/([^/]+)", folder)
        if common:
            p = Path(common)
            cache[folder] = (p.parent if p.name == ".git" else p).name.removesuffix(".git")
        else:
            cache[folder] = orca.group(1) if orca else Path(folder).name
    return cache[folder]


def messages():
    """(project, session, text) of everything the user wrote to Claude Code themselves."""
    for f in CLAUDE.glob("*/*.jsonl"):
        with open(f, errors="ignore") as lines:
            for line in lines:
                if '"human"' not in line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                if o.get("type") != "user" or (o.get("origin") or {}).get("kind") != "human":
                    continue
                if o.get("promptSource") == "suggestion_accepted" or not o.get("cwd"):
                    continue
                c = o["message"]["content"]
                text = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c if x.get("type") == "text")
                if text and len(text) <= MAX_MESSAGE:
                    yield project_name(o["cwd"]), o.get("sessionId"), text


def database():
    path = DATA / "cheapspr.db"
    if not path.exists():
        sys.exit(f"no cheapspr database at {path}")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def dictations(db):
    return [t for (t,) in db.execute("SELECT raw_text FROM dictations WHERE kind IN ('dictate', 'api') AND raw_text != ''")]


def repo_words(folder):
    out = set()
    for name in git(folder, "ls-files", "-z").split("\0"):
        p = Path(folder) / name
        out.update(key(w) for w in WORD.findall(name))
        try:
            if not name or p.stat().st_size > 300_000:
                continue
            data = p.read_bytes()
        except OSError:
            continue
        if b"\0" not in data[:4000]:
            out.update(key(w) for w in WORD.findall(data.decode(errors="ignore")))
    return out


def cmd_words(a):
    db = database()
    known = set()
    for canonical, forms in db.execute("SELECT canonical, sounds_like FROM terms"):
        known.update(key(x) for x in [canonical, *json.loads(forms)])

    fixes = Counter()
    for (changes,) in db.execute("SELECT changes FROM dictations WHERE kind IN ('dictate', 'api')"):
        for c in json.loads(changes) or []:
            src, dst = c.get("from", ""), c.get("to", "")
            reworded = set(dst.lower().split()) <= set(src.lower().split())
            if dst and not reworded and key(src) != key(dst) and key(dst) not in known and len(src.split()) <= 4 and len(dst.split()) <= 4:
                fixes[src, dst] += 1
    print("# Corrections")
    for (src, dst), n in fixes.most_common():
        print(f"{n}x  {src} -> {dst}")

    folder = git(a.folder, "rev-parse", "--show-toplevel").strip() or os.path.abspath(a.folder)
    me = project_name(folder)
    sessions, projects, count = defaultdict(set), defaultdict(set), Counter()
    spelling, example, seen, total = defaultdict(Counter), {}, set(), 0
    for project, session, text in messages():
        # Resumed sessions repeat their earlier messages.
        if (project, text) in seen:
            continue
        seen.add((project, text))
        total += project == me
        for w, around in words_of(text):
            k = key(w)
            projects[k].add(project)
            if project == me:
                sessions[k].add(session)
                count[k] += 1
                spelling[k][w] += 1
                example.setdefault(k, " ".join(around.split()))
    in_repo = repo_words(folder)
    n = len(set().union(*projects.values())) if projects else 0
    score = lambda k: math.log2(1 + len(sessions[k])) * math.log2(n / len(projects[k]) + 0.01) * (1.5 if k in in_repo else 1)
    ordinary = ordinary_words()
    # Names that are also words ("Expo", "Swift") are kept when mostly written as names.
    named = lambda k: sum(c for w, c in spelling[k].items() if not w.islower()) > count[k] / 2
    keep = lambda k: len(k) > 1 and k not in known and count[k] >= a.min and (k not in ordinary or named(k))
    ranked = sorted(filter(keep, count), key=score, reverse=True)
    print(f"\n# Words from {total} messages in project {me} (said N times, in S sessions, in P of {n} projects)")
    for k in ranked[: a.limit]:
        print(f"{spelling[k].most_common(1)[0][0]}  N={count[k]} S={len(sessions[k])} P={len(projects[k])} {'repo' if k in in_repo else '-'}  | {example[k]}")


def ordinary_words():
    """Words any recognizer knows. Uses the dictionaries that happen to be available."""
    out = set()
    # resolve(): the skill is normally a link into the cheapspr repository
    cmu = Path(__file__).resolve().parents[2] / "crates/phonetics/data/cmudict.dict.gz"
    if cmu.exists():
        with gzip.open(cmu, "rt", errors="ignore") as f:
            out.update(key(line.split("(")[0].split(" ")[0]) for line in f)
    else:
        print("note: cheapspr repository not found next to this skill, ordinary words are not filtered", file=sys.stderr)
    for f in [Path("/usr/share/hunspell") / n for n in ("en_US.dic", "pl_PL.dic")]:
        if f.exists():
            out.update(key(line.split("/")[0]) for line in f.read_text(errors="ignore").splitlines() if line[:1].islower())
    return out


@contextmanager
def sandbox(config=""):
    """Run cheapspr on an empty dictionary and history, with the installed models."""
    with tempfile.TemporaryDirectory(prefix="cheapspr-harvest-") as d:
        for name in ("models", "lib"):
            if (DATA / name).exists():
                (Path(d) / name).symlink_to(DATA / name)
        conf = Path(d) / "config.toml"
        conf.write_text(config)
        env = {**os.environ, "CHEAPSPR_DATA_DIR": d, "CHEAPSPR_CONFIG_DIR": d, "CHEAPSPR_CONFIG": str(conf)}

        def run(*args):
            r = subprocess.run(["cheapspr", *args], env=env, capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"cheapspr {args[0]} failed: {r.stderr.strip()}")
            return r.stdout

        yield Path(d), run


def cmd_hear(a):
    if not shutil.which("espeak-ng"):
        sys.exit("espeak-ng is not installed; skip this step")
    before, after = ("Please check the", "again before we continue") if a.lang == "en" else ("Sprawdź proszę", "jeszcze raz")
    with sandbox() as (d, run):
        voice = "en-us" if a.lang == "en" else a.lang
        wavs = [str(d / f"{i}.wav") for i in range(len(a.terms))]
        for term, wav in zip(a.terms, wavs):
            subprocess.run(["espeak-ng", "-v", voice, "-s", "145", "-w", wav, "--", f"{before} {term} {after}"], check=True)
        # One call, because loading the speech model takes seconds.
        lines = run("transcribe", *wavs, "--stage", "asr").split("\n")
        for term, heard in zip(a.terms, lines):
            ok = key(term) in map(key, heard.split()) or f" {term} ".lower() in heard.lower()
            print(f"{'ok   ' if ok else 'WRONG'}  {term}: {heard}")


def cmd_check(a):
    texts = dictations(database())
    with sandbox("[dictionary]\nmax_spans = 1000000\n") as (_, run):
        run("dict", "import", a.file)
        terms = [t["canonical"] for t in json.loads(run("dict", "list", "--json"))]
        hits = defaultdict(Counter)
        chunk = []
        for t in [*texts, None]:
            if t is not None:
                chunk.append(t)
            if chunk and (t is None or sum(map(len, chunk)) > 50_000):
                for s in json.loads(run("dict", "match", "\n".join(chunk)))["spans"]:
                    for c in s["candidates"]:
                        if key(s["text"]) != key(c["canonical"]):
                            hits[c["canonical"]][s["text"].lower()] += 1
                chunk = []
    print(f"suggestions over {len(texts)} past dictations (exact spellings not counted)")
    for t in sorted(terms, key=lambda t: -hits[t].total()):
        print(f"{hits[t].total():4}  {t}: " + ", ".join(f"{w} ({n})" for w, n in hits[t].most_common(8)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    w = sub.add_parser("words", help="list candidate words for a project")
    w.add_argument("folder", nargs="?", default=".")
    w.add_argument("--limit", type=int, default=150)
    w.add_argument("--min", type=int, default=2, help="times a word must have been said")
    w.set_defaults(run=cmd_words)
    h = sub.add_parser("hear", help="speak terms and show what the recognizer writes")
    h.add_argument("terms", nargs="+")
    h.add_argument("--lang", default="en", choices=["en", "pl"])
    h.set_defaults(run=cmd_hear)
    c = sub.add_parser("check", help="count what a terms file would be suggested for in past dictations")
    c.add_argument("file")
    c.set_defaults(run=cmd_check)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
