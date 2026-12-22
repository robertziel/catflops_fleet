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
    # `break-word`, not `normal`: a name with no space that cannot fit its head breaks rather than running under the
    # head's controls (a 15-letter name stood under "check"); unlike `anywhere` it does not shrink the name's own
    # min-content, so a name that fits is never broken — and `min-width: 0` lets the block give way at all
    assert "overflow-wrap: break-word" in rule.group(1) and "word-break: normal" in rule.group(1)
    assert "min-width: 0" in rule.group(1)
    assert "anywhere" not in rule.group(1)


def test_at_phone_width_the_head_wraps_and_the_pills_go_under_the_name():
    phone = _phone((STATIC / "gateway.css").read_text())
    head = re.search(r"\.card\.machine \.card-head \{([^}]*)\}", phone)
    name = re.search(r"\.card\.machine \.box-id \{([^}]*)\}", phone)
    assert head and "flex-wrap: wrap" in head.group(1)
    assert name and "flex: 1 1 100%" in name.group(1), "the name's block takes the whole first line"


def test_a_machine_cards_controls_stand_on_its_first_line():
    """UX audit 2026-12-22: the head centred its controls on the name's block, so "0 · check · history" stood at a
    different height in every card of one row — beside the name where a box ran one server, between the second and
    the third line where its server tags wrapped. On the name's BASELINE they share its line in every card, the count
    and the two buttons level with each other (top-aligned, the smaller count stood higher than the buttons)."""
    css = (STATIC / "gateway.css").read_text()
    head = re.search(r"^\.card\.machine \.card-head \{([^}]*)\}", css, re.M)
    assert head, "the machine card states its own head rule"
    assert "align-items: baseline" in head.group(1) and "align-items: center" not in head.group(1)


def test_the_cpu_gpu_mem_strip_stacks_the_label_over_the_figure():
    """UX audit 2026-12-22: side by side in a third of a 290 px card "GPU" was cut to "G…"; whole, a longer label
    ("GPU 0" on a box of several cards) ran under its figure ("GPU 688%"). The strip stacks, in every tile alike:
    the label is never clipped, whatever it says."""
    css = (STATIC / "gateway.css").read_text()
    label = re.search(r"^\.card\.machine \.tiles3 \.t-label \{([^}]*)\}", css, re.M)
    head = re.search(r"^\.card\.machine \.tiles3 \.t-head \{([^}]*)\}", css, re.M)
    assert label and head, "the strip states its own label and head rules"
    assert "overflow: visible" in label.group(1) and "ellipsis" not in label.group(1)
    assert "flex-direction: column" in head.group(1) and "flex-wrap: nowrap" in head.group(1)
    assert "--t-head-h: var(--t-head-stacked)" in head.group(1), "the head is as tall as its two lines"
    assert not re.search(r"^\.card\.machine \.tiles3 \.t-val \{", css, re.M), "the figure keeps the tiles' size"
