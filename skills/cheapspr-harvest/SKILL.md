---
name: cheapspr-harvest
description: Find words for the cheapspr dictation dictionary (project names, tools, people, jargon) in the user's own messages and dictations for a project, and add the approved ones. Use when asked to fill, harvest or scrape the dictation dictionary, or to teach cheapspr a project's vocabulary.
argument-hint: [project folder, default the current one]
---

Add the few terms that this user says about this project and that speech recognition gets wrong.
A term that is never said, or is recognized correctly anyway, only adds false suggestions. Expect
to propose 5 to 20 terms. Proposing none is a valid result.

`harvest.py` is next to this file. It reads local files only and changes nothing outside a
temporary folder. Run it with `python3 <skill folder>/harvest.py`.

## 1. Collect

```sh
python3 harvest.py words [project folder]
```

It prints two lists, with terms that are already in the dictionary left out:

- **Corrections**: what was recognized → what it was corrected to, from past dictations in all
  projects. This is the best evidence, because the word was said and was misheard. Skip rewording
  and removed fillers.
- **Words**: what the user wrote or dictated to Claude Code in this project and rarely elsewhere.
  `repo` means the same spelling occurs in the project's files. Claude's replies and tool output
  are not included.

A word without `repo` can itself be a recognition error, because many of these messages were
dictated. Read its example. If it sounds like something in the project, the project's spelling is
the term and the word is one of its mishearings. Confirm the spelling in the project (`git grep`).

Use the README, docs and dependency list to find correct spellings and meanings. Do not take terms
from them that the user has not said.

## 2. Choose

Keep names of projects, services, tools, people and customers, acronyms, and jargon.

Drop:
- ordinary words in any language, and words that only look technical in the code (`userId`)
- file names, branch names, ticket numbers, and anything that could be a password, key or token
- short words that sound like an everyday word (NAT and "not", Vite and "wait"), unless the
  corrections show they are misheard

## 3. Check

Find out which of them are recognized correctly already:

```sh
python3 harvest.py hear "Grafana" "worktree" "Ansible"
```

Pass all terms in one call. This speaks each term with espeak-ng and prints what the recognizer
wrote. Drop terms that come back right, unless the corrections list shows them misheard. The voice is
synthetic, so the result is only a hint. Use it as a mishearing only if a person could plausibly be heard that way ("work tree", not
"knocker"), and never when it is a common word on its own. For Polish terms add `--lang pl`.

Then count false suggestions. Put the remaining terms in a file in the temporary folder:

```toml
[[term]]
canonical = "worktree"
sounds_like = ["work tree"]
```

```sh
python3 harvest.py check terms.toml
```

It matches the terms against all past dictations and prints what each would have been suggested for.
Drop a term, or the mishearing that causes it, when it mostly matches unrelated words.

## 4. Propose and add

Show a table: term, mishearings, note, and the evidence (how often it was said, what it was heard as).
The note tells the correction model when the term is meant, so say what it is and what it
relates to: "Ansible, the automation tool that sets up the servers". Ask which to
add, and wait for the answer.

Remove the rejected terms from the file, add the notes and a project tag, and import it once:

```toml
[[term]]
canonical = "Ansible"
sounds_like = ["ann sible", "and cyble"]
context = "automation tool, sets up the servers"
tags = ["<project>"]
```

```sh
cheapspr dict import terms.toml
```

The import keeps the note, mishearings and tags of terms that already exist. To change a note, use
`cheapspr dict add "<term>" -c "<new note>"`. Never set `force`. `cheapspr dict log` lists the additions and
`cheapspr dict revert <id>` undoes one.
