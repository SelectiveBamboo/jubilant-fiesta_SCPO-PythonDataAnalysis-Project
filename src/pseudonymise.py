"""Pseudonymise the interviews: one token per name in all files, identifying details blurred.

Run from the project root::

    .venv/bin/python -m src.pseudonymise

Reads ``config/pseudonymisation.yaml`` (versioned, no personal data) and its ``local_rules`` file
(local: real names, blur rules). Writes the pseudonymised copies to ``target`` (versioned) and a
report to ``report`` (local). The originals in ``source`` are only read: nothing is ever written there.

NER proposes, the rules decide, a person checks: spaCy reads mixed French–English transcripts badly
(``Instagram`` as a person, ``Ok`` as a place, some first names as MISC), so a name is replaced only if NER
found it as PER/LOC/ORG and it is not in ``keep``, or if the local file lists it. The report lists
what was replaced, what NER proposed but was kept, and the lowercase words unknown to the model
(a first name typed in lowercase escapes NER), so that every kind of error can be checked.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from src.config import CONFIG, config

ROOT = CONFIG.parent
UNSAFE = re.compile(r"[\n:?!()*\[\].…\"«»]")      # a candidate with these is a parsing error, not a name


def ner_view(text):
    """The text NER reads: Markdown bold and escapes removed (the surface forms are unchanged).

    >>> ner_view(r"**V: c’était Margot** \\[ami de Hugo\\]")
    'V: c’était Margot [ami de Hugo]'
    """
    return re.sub(r"\\([\[\]\-_*()!])", r"\1", text).replace("**", "")


def is_candidate(name, keep, max_words):
    """Whether a name proposed by NER is to be replaced.

    >>> keep = {"instagram", "okay", "genre"}
    >>> [n for n in ["Margot", "Instagram", "Okay cool", "P", "ma copin", "V: Ok", "Lycée Exemple",
    ...              "If you’re comfortable showing me"] if is_candidate(n, keep, 3)]
    ['Margot', 'Lycée Exemple']
    """
    words = name.split()
    return (len(name) > 1 and name[0].isupper() and not UNSAFE.search(name) and len(words) <= max_words
            and name.casefold() not in keep and words[0].casefold() not in keep)


def names_regex(names):
    """One regex for all names, longest first, matched as whole words (case-sensitive).

    >>> rx = names_regex(["Margot", "Lycée Exemple", "Hugo"])
    >>> rx.sub("#", "rires de Margot, Margoton, pendant Lycée Exemple ; Hugolin, Hugo.")
    'rires de #, Margoton, pendant # ; Hugolin, #.'
    """
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")


def relabel(text, speakers):
    """Speaker labels (initials of real first names) → neutral letters; ``A:`` only when it is a label.

    >>> relabel("**V: Bonjour.** E: Salut. **A:** plan A ? E:", {"V": "Q", "E": "R"})
    '**Q: Bonjour.** R: Salut. **A:** plan A ? R:'
    """
    if not speakers:
        return text
    rx = re.compile(rf"(?<![\w])({'|'.join(map(re.escape, speakers))})(?=\s*\**\s*:)")
    return rx.sub(lambda m: speakers[m.group(1)], text)


def context(text, start, end, width=90):
    """A passage around a match, on one line."""
    return re.sub(r"\s+", " ", text[max(0, start - width):end + width]).strip()


def main():
    cfg = config("pseudonymisation")
    local = yaml.safe_load((ROOT / cfg["local_rules"]).read_text(encoding="utf-8"))
    source, target, report = ROOT / cfg["source"], ROOT / cfg["target"], ROOT / cfg["report"]
    for out in (target, report):
        if out.resolve().is_relative_to(source.resolve()):
            raise SystemExit(f"Refused: {out} is inside {source}, where the originals are.")

    files = sorted(source.glob("*.md"))
    keys = [f"itw{n}" for n in range(1, len(files) + 1)]                    # same keys as notebook 02
    texts = dict(zip(keys, (f.read_text(encoding="utf-8") for f in files)))
    keep = {k.casefold() for k in cfg["keep"]}

    # 1. NER proposes names; the local file adds those it misses
    import spacy
    nlp = spacy.load(cfg["model"])
    found, dropped = defaultdict(Counter), defaultdict(Counter)
    for key, text in texts.items():
        for ent in nlp(ner_view(text)).ents:
            name = ent.text.strip()
            if ent.label_ in cfg["labels"]:
                (found if is_candidate(name, keep, cfg["max_words"]) else dropped)[name][ent.label_] += 1
    label = {name: labels.most_common(1)[0][0] for name, labels in found.items()}
    origin = {name: "NER, not in the local file: CHECK" for name in label}
    for name in local.get("people", []):
        label[name], origin[name] = "PER", "local file" + (" + NER" if name in found else "")
    for name in local.get("entities", {}):
        label[name], origin[name] = "LOC/ORG", "local file" + (" + NER" if name in found else "")
    aliases = local.get("aliases", {})                       # other spellings of a person: same token
    unknown = set(aliases.values()) - set(label)
    if unknown:
        raise SystemExit(f"Aliases of names that are not listed: {len(unknown)}")

    # 2. Tokens: people numbered in order of first appearance across the files
    rx_all = names_regex([*label, *aliases])
    first_seen = {}
    for i, key in enumerate(keys):
        for m in rx_all.finditer(texts[key]):
            first_seen.setdefault(aliases.get(m.group(0), m.group(0)), (i, m.start()))
    people = sorted((n for n in label if label[n] == "PER" and n in first_seen), key=first_seen.get)
    token = {n: f"[{cfg['labels']['PER']}_{i}]" for i, n in enumerate(people, 1)}
    for name, lab in label.items():
        if name not in token:
            token[name] = f"[{local.get('entities', {}).get(name) or cfg['labels'].get(lab, 'NOM')}]"
    for alias, name in aliases.items():
        token[alias], origin[alias] = token[name], "local file (alias)"

    # 3. Blur, relabel speakers, replace names (one pass: a token is never re-read)
    blur_counts, speaker_counts, name_counts, out_texts = defaultdict(Counter), {}, defaultdict(Counter), {}
    for key, text in texts.items():
        for pattern, replacement in local.get("blur", []):
            text, n = re.subn(pattern, replacement, text)
            blur_counts[pattern][key] = n
        speakers = local.get("speakers", {}).get(key, {})
        speaker_counts[key] = Counter(re.findall(rf"(?<![\w])({'|'.join(speakers)})(?=\s*\**\s*:)", text)) if speakers else {}
        text = relabel(text, speakers)

        def swap(m, key=key):
            name_counts[m.group(0)][key] += 1
            return token[m.group(0)]
        out_texts[key] = rx_all.sub(swap, text)

    # 4. Checks: no replaced name left, even in another case
    residual = []
    for key, text in out_texts.items():
        for name in token:
            for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags=re.I):
                residual.append((key, name, context(text, m.start(), m.end(), 40)))

    # 5. Third net: lowercase words unknown to the model's vocabulary. NER and the lists above rely on capitals;
    #    a first name typed in lowercase ("lydiane") is caught here, among English words and rare verb forms.
    unknown = defaultdict(set)
    for key, text in out_texts.items():
        for tok in nlp(ner_view(text)):
            if tok.is_alpha and tok.text.islower() and len(tok) > 2 and tok.is_oov:
                unknown[tok.text].add(key)

    target.mkdir(parents=True, exist_ok=True)
    for key, text in out_texts.items():
        (target / f"{key}.md").write_text(text, encoding="utf-8")

    # 6. Report (local): everything a person needs to check the result
    def row(*cells):
        return "| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |"
    lines = ["# Pseudonymisation report — LOCAL, excluded from Git (it names real people)", "",
             f"Originals: `{cfg['source']}` → copies: `{cfg['target']}`. Model: `{cfg['model']}`.", "",
             "## Files", "", row("original", "copy"), row("---", "---")]
    lines += [row(f.name, f"{key}.md") for f, key in zip(files, keys)]
    lines += ["", "## Names replaced", "", row("name", "token", "source", *keys, "total"), row(*["---"] * (len(keys) + 4))]
    for name in sorted(token, key=lambda n: (token[n], n)):
        c = name_counts[name]
        lines.append(row(name, token[name], origin[name], *(c[k] for k in keys), sum(c.values())))
    lines += ["", "## Blur rules", "", row("pattern", "replacement", *keys), row(*["---"] * (len(keys) + 2))]
    lines += [row(f"`{p}`", r, *(blur_counts[p][k] for k in keys)) for p, r in local.get("blur", [])]
    lines += ["", "## Speaker labels", ""]
    lines += [f"- {key}: " + ", ".join(f"{a} → {b} ({speaker_counts[key].get(a, 0)})"
                                       for a, b in local.get("speakers", {}).get(key, {}).items()) for key in keys]
    lines += ["", "## Proposed by NER but kept (keep list or filters): are any of them people or places to hide?", ""]
    lines += [f"- {name} ({', '.join(f'{l}×{n}' for l, n in labels.items())})"
              for name, labels in sorted(dropped.items(), key=lambda x: x[0].casefold())]
    lines += ["", "## Passages to read: are they still identifying?", ""]
    for what, pattern in cfg["review_patterns"].items():
        lines += [f"### {what}", ""]
        for key, text in out_texts.items():
            lines += [f"- {key}: …{context(text, m.start(), m.end())}…" for m in re.finditer(pattern, text, flags=re.I)]
        lines.append("")
    lines += ["## Lowercase words unknown to the model: is any of them a name typed in lowercase?", ""]
    lines += [f"- {w} ({', '.join(sorted(k))})" for w, k in sorted(unknown.items())] or ["None."]
    lines += ["", "## Residual check: replaced names still present (any case)", ""]
    lines += [f"- {k}: {n} — …{c}…" for k, n, c in residual] or ["None."]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Summary without any name: the terminal output may be pasted elsewhere
    to_check = sum(1 for o in origin.values() if o.startswith("NER, not"))
    print(f"{len(files)} files → {target.relative_to(ROOT)}/  |  {len(people)} people, "
          f"{len(token) - len(people) - len(aliases)} places/organisations, {sum(map(sum, map(Counter.values, name_counts.values())))} replacements")
    print(f"blur: {sum(sum(c.values()) for c in blur_counts.values())} replacements  |  "
          f"names found by NER only, to check: {to_check}  |  residual names: {len(residual)}")
    print(f"lowercase words unknown to the model, to read in the report: {len(unknown)}")
    print(f"Report (local, to read before any commit): {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
