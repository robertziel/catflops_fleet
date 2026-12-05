"""THE PANEL'S WORDS say `server` (docs/design/load-balancers.md, D6 as built: `server` on every surface).

What a person reads on the gateway's pages — the text of the HTML, and the sentences its scripts write — names the
fleet's unit a server. The word `cluster` stays where it is not that unit, each listed here with its reason; an
identifier (an element id, a status key, a route, a kind) is not a sentence and is not read by this test."""
from __future__ import annotations

import pathlib
import re

STATIC = pathlib.Path(__file__).resolve().parents[1] / "vllm_lb" / "static"

#: Sentences that keep the word, and why: (file, a pattern the whole sentence matches). The operator's vocabulary
#: (2026-12-04): the FLEET is every box, a CLUSTER a smaller group of boxes in it (a box_group) — so "cluster" on screen
#: names a box group, never a server; the board, which draws the box groups, is titled Cluster. The board's band ("cluster <name>") is a template whose literal part is the one
#: word, not a sentence; the two below are the board's details of a box group and of a box in one.
KEPT = {
    # the board's name (operator, 2026-12-04: the section of every box is the Fleet, the board the Cluster) — and the
    # dock's landmark, the board's summary (one name per landmark, review 2026-12-05)
    ("index.html", r"Cluster( network| summary)?"),
    # a box's details: its mates of one box group with no fast link between them
    ("fleet_board.js", r"\(same cluster, not linked\)"),
    # the link's details: the box group it joins, under "Cluster"
    ("fleet_board.js", r"These boxes are joined by a fast direct cable, .*\bCluster\s+Together\b.*"),
}
WORD = re.compile(r"(?<![\w./`_\-#'\"=\[{$])[Cc]lusters?(?![\w./`_\-\]}(='\"])")


def html_text(src: str):
    body = re.sub(r"<!--.*?-->|<script.*?</script>|<style.*?</style>", "", src, flags=re.S)
    for m in re.finditer(r">([^<>]+)<|(?:title|placeholder|aria-label|alt|data-ly-label)=\"([^\"]*)\"", body):
        yield (m.group(1) or m.group(2) or "").strip()


def js_sentences(src: str):
    """Every string of a script that reads as a sentence (it has a space): quoted strings and the literal parts of a
    template — never a comment, and never what a template computes (`${…}`, read for the strings inside it)."""
    out, i, n = [], 0, len(src)

    def string(i: int, quote: str) -> int:
        """Reads the string opened just before `i`; returns the index after its close."""
        buf, opened = [], i
        while i < n and src[i] != quote:
            if src[i] == "\n" and quote != "`":
                return opened                              # no string spans a line: a quote inside a regex literal
            if src[i] == "\\":
                buf.append(src[i:i + 2])
                i += 2
            elif quote == "`" and src.startswith("${", i):
                buf.append(" ")
                i = code(i + 2, "}")
            else:
                buf.append(src[i])
                i += 1
        text = re.sub(r"<[^>]*>", " ", "".join(buf)).strip()   # its tags and their attributes are not its words
        if " " in text:
            out.append(text)
        return i + 1

    def code(i: int, until: str | None) -> int:
        depth = 0
        while i < n:
            ch = src[i]
            if src.startswith("//", i):
                i = src.find("\n", i) if "\n" in src[i:] else n
            elif src.startswith("/*", i):
                i = src.find("*/", i) + 2
            elif ch in "'\"`":
                i = string(i + 1, ch)
            elif ch == "{":
                depth += 1
                i += 1
            elif ch == "}":
                if depth == 0 and until == "}":
                    return i + 1
                depth -= 1
                i += 1
            else:
                i += 1
        return i
    code(0, None)
    return out


def offenders() -> list[str]:
    found = []
    for path in sorted(STATIC.rglob("*")):
        if path.suffix not in (".html", ".js"):
            continue
        texts = html_text(path.read_text()) if path.suffix == ".html" else js_sentences(path.read_text())
        for text in texts:
            if WORD.search(text) and not any(name == path.name and re.fullmatch(pattern, text, re.S)
                                             for name, pattern in KEPT):
                found.append(f"{path.name}: {text[:120]}")
    return found


def test_no_sentence_of_the_panel_calls_a_server_a_cluster():
    assert offenders() == []


def test_the_reader_sees_a_sentence_and_not_an_identifier():
    got = js_sentences("const a = `the cluster is ${x.cluster ? 'a cluster' : `no ${y} cluster`} now`; // cluster c\n"
                       "b('cluster-id', 'cluster'); /* a cluster */ c = 'it\\'s a cluster: yes';")
    assert got == ["a cluster", "no   cluster", "the cluster is   now", "it\\'s a cluster: yes"], got
    assert js_sentences("x = s.replace(/'/g, '');\ny = 'a cluster b';") == ["a cluster b"]
    assert WORD.search("the cluster is off") and WORD.search("Clusters") and WORD.search("no cluster: none")
    assert not WORD.search("launch.cluster is set") and not WORD.search("id cluster-model")
    assert not WORD.search("status.cluster.effective")
    assert "Cluster" in list(html_text('<h2 title="x">Cluster</h2><!-- cluster -->'))
