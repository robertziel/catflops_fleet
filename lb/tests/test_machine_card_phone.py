"""A machine card at phone width (gateway.css; the power control that lands on it is the power service's button.js).

At 390 px the card's head held the box's name, its server tags, the check / history buttons and the power control on
one line: the name broke in the middle of a word and the pills ran off the edge. The head WRAPS: the name keeps a line
(it wraps at spaces only), and the pills take the next line under it.
"""
import pathlib
import re

STATIC = pathlib.Path(__file__).resolve().parents[1] / "vllm_lb" / "static"


def _phone(css: str) -> str:
    """The body of every `@media (max-width: 640px)` block of the sheet."""
    out = []
    for m in re.finditer(r"@media \(max-width: 640px\) \{", css):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(css[i], 0)
            i += 1
        out.append(css[m.end():i - 1])
    return "\n".join(out)


def test_a_machine_cards_name_never_breaks_inside_a_word():
    css = (STATIC / "gateway.css").read_text()
    rule = re.search(r"^\.card\.machine \.box-name \{([^}]*)\}", css, re.M)
    assert rule, "the machine card states its own name rule"
    assert "overflow-wrap: normal" in rule.group(1) and "word-break: normal" in rule.group(1)


def test_at_phone_width_the_head_wraps_and_the_pills_go_under_the_name():
    phone = _phone((STATIC / "gateway.css").read_text())
    head = re.search(r"\.card\.machine \.card-head \{([^}]*)\}", phone)
    name = re.search(r"\.card\.machine \.box-id \{([^}]*)\}", phone)
    assert head and "flex-wrap: wrap" in head.group(1)
    assert name and "flex: 1 1 100%" in name.group(1), "the name's block takes the whole first line"
