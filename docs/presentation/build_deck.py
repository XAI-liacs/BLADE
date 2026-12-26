"""Build the BLADE talk (36 slides, about 40 minutes, then 3 of references) from the template.

    uv run --with python-pptx python docs/presentation/build_deck.py

Text, tables, diagrams and charts are native PowerPoint objects; colours come
from the theme. Speaker notes hold the narration and a target time per slide.
"""

from __future__ import annotations

import re
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_THEME_COLOR as T
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

VIOLET, PINK, AMBER, MINT, SOFT = (
    T.ACCENT_1,
    T.ACCENT_2,
    T.ACCENT_3,
    T.ACCENT_4,
    T.ACCENT_5,
)
MUTED, LIGHT, WHITE, DARK = T.ACCENT_6, T.TEXT_2, T.TEXT_1, T.BACKGROUND_1
MONO = "Courier New"
DOCS = "xai-liacs.github.io/BLADE"

prs = Presentation(HERE / "blade-leiden-template.pptx")
LAYOUTS = {l.name.split(" |")[0]: l for m in prs.slide_masters for l in m.slide_layouts}
LAYOUTS |= {
    l.name.split("| ")[1]: l
    for l in prs.slide_masters[1].slide_layouts
    if l.name.startswith("Inhoud")
}
seconds: list[int] = []


# ------------------------------------------------------------- helpers ---
def alpha(fill_format, percent: float) -> None:
    clr = fill_format._xPr.find(qn("a:solidFill"))[0]
    etree.SubElement(clr, qn("a:alpha")).set("val", str(int(percent * 1000)))


def new(layout: str, title: str, time: int, notes: str):
    s = prs.slides.add_slide(LAYOUTS[layout])
    s.shapes.title.text_frame.text = title
    seconds.append(time)
    s.notes_slide.notes_text_frame.text = f"[{time // 60}:{time % 60:02d}] " + re.sub(
        r"[ \n]+", " ", notes.strip()
    ).replace(" // ", "\n\n")
    return s


def ph(s, idx):
    return next(p for p in s.placeholders if p.placeholder_format.idx == idx)


def drop_body(s) -> None:
    for p in list(s.placeholders):
        if p.placeholder_format.type.name in ("BODY", "OBJECT"):
            p._element.getparent().remove(p._element)


def canvas(title: str, time: int, notes: str):
    """A content slide with only a title; the rest is drawn on it."""
    s = new("Geen achtergrond", title, time, notes)
    drop_body(s)
    return s


def write(tf, paras, size=14, color=WHITE, align=None, font=None, after=0, line=None):
    """Fill a text frame. A paragraph is a string or a list of runs; a run is
    a string or (text, {color, bold, size, font, italic})."""
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if align:
            p.alignment = align
        p.space_after, p.space_before = Pt(after), Pt(0)
        if line:
            p.line_spacing = line
        for run in [para] if isinstance(para, (str, tuple)) else para:
            text, style = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = text
            f = r.font
            f.size = Pt(style.get("size", size))
            f.bold = style.get("bold", False)
            f.italic = style.get("italic", False)
            f.color.theme_color = style.get("color", color)
            if style.get("font", font):
                f.name = style.get("font", font)


def text(s, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None, **kw):
    box = s.shapes.add_textbox(*map(Inches, (x, y, w, h)))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    write(tf, [paras] if isinstance(paras, (str, tuple)) else paras, **kw)
    if name:
        box.name = name
    return box


def card(s, x, y, w, h, color=SOFT, tint=10, radius=0.12, width=1.5, name="Card"):
    """A rounded card: dark, tinted with its outline colour."""
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *map(Inches, (x, y, w, h)))
    shape.adjustments[0] = min(0.5, radius / min(w, h))
    shape.name = name
    shape.shadow.inherit = False
    shape.fill.solid()
    shape.fill.fore_color.theme_color = color
    alpha(shape.fill, tint)
    shape.line.color.theme_color = color
    shape.line.width = Pt(width)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    return shape


def labelled(s, x, y, w, h, color, paras, anchor=MSO_ANCHOR.MIDDLE, tint=10, **kw):
    """A card with its text inside the shape."""
    shape = card(s, x, y, w, h, color, tint)
    shape.text_frame.vertical_anchor = anchor
    kw.setdefault("align", PP_ALIGN.CENTER)
    write(shape.text_frame, paras, **kw)
    return shape


def disc(s, x, y, d, label, color=AMBER, size=16):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, *map(Inches, (x, y, d, d)))
    c.shadow.inherit = False
    c.fill.solid()
    c.fill.fore_color.theme_color = color
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ink = WHITE if color == VIOLET else DARK
    write(tf, [(label, {"bold": True, "color": ink})], size=size, align=PP_ALIGN.CENTER)
    return c


def arrow(s, points, color=LIGHT, width=2.5):
    """A line through the points with an arrow head at the end."""
    scale = 914400
    b = s.shapes.build_freeform(
        int(points[0][0] * scale), int(points[0][1] * scale), scale=1.0
    )
    b.add_line_segments(
        [(int(x * scale), int(y * scale)) for x, y in points[1:]], close=False
    )
    shape = b.convert_to_shape()
    shape.name = "Arrow"
    shape.shadow.inherit = False
    shape.fill.background()
    shape.line.color.theme_color = color
    shape.line.width = Pt(width)
    shape.line._get_or_add_ln().append(
        parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>')
    )
    return shape


def code(s, x, y, w, h, title, lines, size=12, spacing=1.0):
    """An editor or terminal window. A line is a string or a list of runs."""
    win = card(s, x, y, w, h, MUTED, 100, 0.12, 1, name=f"Window {title}")
    win.fill.solid()
    win.fill.fore_color.theme_color = DARK
    for k, c in enumerate((PINK, AMBER, MINT)):
        dot = s.shapes.add_shape(
            MSO_SHAPE.OVAL,
            Inches(x + 0.18 + 0.2 * k),
            Inches(y + 0.15),
            Inches(0.12),
            Inches(0.12),
        )
        dot.shadow.inherit = False
        dot.fill.solid()
        dot.fill.fore_color.theme_color = c
        dot.line.fill.background()
    text(
        s,
        x + 0.9,
        y + 0.1,
        w - 1.1,
        0.22,
        (title, {"color": LIGHT}),
        size=11,
        font=MONO,
    )
    return text(
        s,
        x + 0.2,
        y + 0.45,
        w - 0.3,
        h - 0.55,
        lines,
        size=size,
        font=MONO,
        line=spacing,
        name=f"Code {title}",
    )


def picture(s, name, x, y, w=None, h=None, alt="", opacity=None, back=False):
    pic = s.shapes.add_picture(
        str(ASSETS / name), Inches(x), Inches(y), w and Inches(w), h and Inches(h)
    )
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    if opacity:
        blip = pic._element.find(f".//{qn('a:blip')}")
        etree.SubElement(blip, qn("a:alphaModFix")).set("amt", str(opacity * 1000))
    if back:
        tree = s.shapes._spTree
        tree.remove(pic._element)
        tree.insert(2, pic._element)
    return pic


def fill_picture(s, idx, name, alt):
    pic = ph(s, idx).insert_picture(str(ASSETS / name))
    pic._element.nvPicPr.cNvPr.set("descr", alt)


def section(title, sub, time, notes):
    s = new("Sectie", title, time, notes)
    ph(s, 1).text_frame.text = sub
    picture(s, "curves.png", 2.6, 0.6, 10.7, alt="", opacity=12, back=True)
    return s


def style_axis(axis, size=12, grid=False):
    axis.tick_labels.font.size = Pt(size)
    axis.tick_labels.font.color.theme_color = WHITE
    axis.format.line.color.theme_color = MUTED
    axis.has_major_gridlines = grid
    if grid:
        line = axis.major_gridlines.format.line
        line.color.theme_color = MUTED
        line.width = Pt(0.5)
        clr = line._get_or_add_ln().find(qn("a:solidFill"))[0]
        etree.SubElement(clr, qn("a:alpha")).set("val", "35000")


def axis_title(axis, label):
    axis.has_title = True
    tf = axis.axis_title.text_frame
    write(tf, [(label, {"color": LIGHT})], size=12)


def cite(s, source, y=6.68):
    """A small source line at the foot of a slide."""
    text(s, 0.76, y, 11.8, 0.24, source, size=10, color=LIGHT, name="Source")


def figure(s, name, x, y, w, h, alt):
    """A figure from a paper, on a white panel, fitted into the box."""
    with Image.open(ASSETS / name) as image:
        ratio = image.width / image.height
    fw, fh = (w, w / ratio) if w / h < ratio else (h * ratio, h)
    left = x + (w - fw) / 2
    panel = card(s, left - 0.08, y - 0.08, fw + 0.16, fh + 0.16, WHITE, 100, 0.08)
    panel.name = "Figure panel"
    picture(s, name, left, y, fw, fh, alt=alt)


K = lambda t: (t, {"color": SOFT})  # noqa: E731  keys / keywords
P_ = lambda t: (t, {"color": PINK})  # noqa: E731
A_ = lambda t: (t, {"color": AMBER})  # noqa: E731
G_ = lambda t: (t, {"color": MINT})  # noqa: E731
M_ = lambda t: (t, {"color": MUTED})  # noqa: E731
B = lambda t, c=WHITE: (t, {"color": c, "bold": True})  # noqa: E731


# ================================================================ slides ===
# 1 ------------------------------------------------------------------ title
s = new(
    "Geen afbeelding",
    "BLADE",
    30,
    """Welcome. AI chatbots can write computer code. We use them to invent
    algorithms for hard problems: the model writes one, we test it, and it uses
    the result to write a better one. BLADE is the benchmark suite we built to
    find out how well that works. //
    TODO before presenting: add the event and date under your name if you want them.""",
)
ph(s, 1).text_frame.text = "Benchmarking LLM-driven automated algorithm design"
picture(
    s,
    "curves.png",
    3.1,
    1.75,
    10.2,
    alt="Four best-so-far curves climbing towards the BLADE leaf",
    back=True,
)
text(
    s,
    0.8,
    2.75,
    5,
    0.8,
    [[B("Niki van Stein")], ("LIACS, Leiden University", {"color": LIGHT})],
    size=18,
    after=3,
)

# 2 ---------------------------------------------------------------- roadmap
s = new(
    "Content 3a",
    "What we cover today",
    45,
    """The one thing to remember: BLADE compares LLM-driven design methods under
    the same conditions, and it keeps everything, so we can also see what was
    designed. // We start with why this needs a benchmark and what BLADE is. Then
    a first experiment, then adding your own problem or method, and at the end
    what we learned from the leaderboard. The parts follow the video tutorials,
    so you can look up any step again later.""",
)
fill_picture(s, 16, "arc-roadmap.jpg", "Landscape of a many-affine BBOB function")
drop_body(s)
for k, (head, sub, c) in enumerate(
    [
        (
            "Why benchmark algorithm design",
            "The design loop, the methods and what BLADE fixes",
            VIOLET,
        ),
        ("Your first experiment", "One YAML file and four commands", PINK),
        ("Make it your own", "Your problem, your method, a coding agent", AMBER),
        ("What we learn", "Code evolution, the leaderboard and related research", MINT),
    ]
):
    y = 2.05 + 1.12 * k
    disc(s, 0.85, y, 0.6, str(k + 1), c, 20)
    text(
        s,
        1.75,
        y - 0.06,
        7.6,
        0.8,
        [[B(head)], (sub, {"color": LIGHT, "size": 16})],
        size=20,
        after=2,
        anchor=MSO_ANCHOR.TOP,
    )

# 3 ---------------------------------------------------------------- part 1
section(
    "Why benchmark algorithm design?",
    "LLMs can write algorithms. Which way of asking works best?",
    15,
    """Part one: what LLM-driven algorithm design is, and why comparing these
    methods is harder than it looks.""",
)

# 4 ------------------------------------------------------------------- loop
s = canvas(
    "LLMs can design algorithms in a loop",
    70,
    """This is the core idea. We describe a problem in a prompt. The LLM writes a
    complete algorithm as code. We run it on the problem and score it. The best
    ones are kept, and their code, score and feedback go into the next prompt, so
    the model improves or combines them. // For this audience: it is an
    evolutionary algorithm in which the individuals are programs and the LLM is
    the mutation and crossover operator. // It stops when the budget is used, and
    the budget counts evaluated algorithms, not time.""",
)
xs = [0.76, 3.93, 7.1, 10.27]
for x, (head, sub, c) in zip(
    xs,
    [
        ("Task prompt", "problem, interface, example", SOFT),
        ("LLM writes code", "a complete algorithm", VIOLET),
        ("Run and score", "on the problem", MINT),
        ("Keep the best", "selection", PINK),
    ],
):
    labelled(
        s,
        x,
        2.3,
        2.3,
        1.5,
        c,
        [[B(head)], (sub, {"color": LIGHT, "size": 14})],
        size=16,
        after=4,
        tint=16,
    )
for x, c in zip(xs[:3], (SOFT, VIOLET, MINT)):
    arrow(s, [(x + 2.35, 3.05), (x + 3.1, 3.05)], c, 3)
arrow(s, [(11.42, 3.85), (11.42, 5.1), (5.08, 5.1), (5.08, 3.9)], PINK, 3)
text(
    s,
    5.4,
    4.62,
    5.7,
    0.35,
    "code, score and feedback go into the next prompt",
    size=16,
    color=PINK,
    align=PP_ALIGN.CENTER,
)
text(
    s,
    0.76,
    5.75,
    11.8,
    0.7,
    [
        [
            "The LLM is the ",
            B("mutation and crossover", AMBER),
            " operator. The loop stops at a ",
            B("fixed budget", AMBER),
            ".",
        ]
    ],
    size=18,
    align=PP_ALIGN.CENTER,
)

cite(
    s,
    "FunSearch: Romera-Paredes et al. 2024 · EoH: Liu et al. 2024 · LLaMEA: van Stein & Bäck 2025 · Review: Chauhan et al., Computer Science Review 2027",
)

# 5 --------------------------------------------------------- what goes in/out
s = canvas(
    "The LLM reads a task and writes a whole algorithm",
    70,
    """A concrete example, taken from the template that ships with BLADE. The
    prompt has three parts: the task, a working example so the model knows the
    interface, and the answer format. // The answer is a class. Here you see
    random search, which is the example we give the model, so the starting point is
    deliberately simple. // The evaluation returns a score and one sentence of
    feedback. If the code crashes, the error message is the feedback.""",
)
W3 = 3.72
for k, (head, c) in enumerate(
    [("Prompt", SOFT), ("Generated code", VIOLET), ("Score and feedback", MINT)]
):
    disc(s, 0.76 + k * 4.06, 1.78, 0.42, str(k + 1), c, 15)
    text(
        s,
        1.3 + k * 4.06,
        1.78,
        3.2,
        0.42,
        [[B(head)]],
        size=18,
        anchor=MSO_ANCHOR.MIDDLE,
    )
card(s, 0.76, 2.4, W3, 4.2, SOFT)
text(
    s,
    0.96,
    2.6,
    W3 - 0.4,
    3.9,
    [
        [
            B("Task  ", SOFT),
            "Write a Python class that minimises a black-box function of 5 variables in [-5, 5] using at most 200 function evaluations.",
        ],
        [B("Example  ", SOFT), "A working class, so the interface is clear."],
        [B("Format  ", SOFT), "Give the full class in one Python code block."],
    ],
    size=15,
    after=12,
)
code(
    s,
    4.82,
    2.4,
    W3,
    4.2,
    "answer",
    [
        [P_("class"), " RandomSearch:"],
        [P_("  def"), " __init__(self,"],
        "        budget, dim):",
        "    self.budget = budget",
        "    self.dim = dim",
        "",
        [P_("  def"), " __call__(self, func):"],
        [P_("    for"), " _ ", P_("in"), " range("],
        "          self.budget):",
        "      x = np.random.uniform(",
        "          -5, 5, self.dim)",
        "      f = func(x)",
        "      ...",
        [P_("    return"), " best_f, best_x"],
    ],
    size=12,
    spacing=1.05,
)
labelled(
    s,
    8.88,
    2.4,
    W3,
    1.95,
    MINT,
    [[B("-3.34", MINT)], ("fitness (higher is better)", {"color": LIGHT, "size": 14})],
    size=40,
)
labelled(
    s,
    8.88,
    4.6,
    W3,
    2.0,
    AMBER,
    [
        ("“Best value found: 3.337.”", {"italic": True, "size": 17}),
        (
            "goes into the next prompt; a crash returns its error message",
            {"color": LIGHT},
        ),
    ],
    size=14,
    after=6,
)

# 6 ---------------------------------------------------------------- methods
s = canvas(
    "Nine built-in methods search in different ways",
    80,
    """These are the nine methods in BLADE. The colours group them by search
    idea. // Violet: population-based evolution. LLaMEA, EoH and ReEvo, and MoEH
    for several objectives. // Pink: islands of programs: FunSearch and
    ShinkaEvolve. // Amber: local search and tree search: LHNS and MCTS-AHD. //
    Mint: random search, which asks for independent algorithms and never uses
    feedback. It is the baseline every method should beat. // Disclosure: LLaMEA
    is our own method.""",
)
METHODS = [
    ("LLaMEA", "Refines and combines parents with configurable prompts", VIOLET),
    ("EoH", "Evolves a thought and its code together", VIOLET),
    ("ReEvo", "Reflects on pairs of solutions to guide variation", VIOLET),
    ("MoEH", "Evolves a Pareto front over several objectives", VIOLET),
    ("FunSearch", "Islands; the prompt shows earlier versions", PINK),
    ("ShinkaEvolve", "Islands, code patches and novelty rejection", PINK),
    ("LHNS", "Deletes lines and lets the LLM repair the code", AMBER),
    ("MCTS-AHD", "Tree search that can return to weaker branches", AMBER),
    ("Random search", "Independent algorithms, no feedback: the baseline", MINT),
]
SOURCES = [
    "van Stein & Bäck 2025",
    "Liu et al. 2024",
    "Ye et al. 2024",
    "Yao et al. 2024",
    "Romera-Paredes et al. 2024",
    "Lange et al. 2025",
    "Xie et al. 2025",
    "Zheng et al. 2025",
    "",
]
for k, (name, idea, c) in enumerate(METHODS):
    i, j = divmod(k, 3)
    labelled(
        s,
        0.76 + j * 4.0,
        1.8 + i * 1.45,
        3.8,
        1.25,
        c,
        [
            [B(name), (f"   {SOURCES[k]}", {"color": SOFT, "size": 11})],
            (idea, {"color": LIGHT, "size": 14}),
        ],
        size=18,
        after=3,
        align=PP_ALIGN.LEFT,
    )
for x, label, c in [
    (0.76, "evolution", VIOLET),
    (2.55, "islands", PINK),
    (4.1, "local and tree search", AMBER),
    (7.15, "baseline", MINT),
]:
    dot = disc(s, x, 6.34, 0.16, "", c)
    text(
        s,
        x + 0.25,
        6.26,
        2.8,
        0.32,
        label,
        size=14,
        color=LIGHT,
        anchor=MSO_ANCHOR.MIDDLE,
    )

# ---------------------------------------------------------------- LLaMEA
s = canvas(
    "LLaMEA evolves complete algorithms",
    90,
    """A closer look at one of these, our own method. LLaMEA is an evolution
    strategy in which the LLM is the variation operator. It keeps the best algorithms,
    asks the model to refine one, to write a new one or to simplify one, evaluates the
    result, and returns the score and any error message to the model. It evolves whole
    classes, not a single function inside a fixed template. // In the first paper, with
    GPT-4, it found algorithms that beat CMA-ES and differential evolution on the BBOB
    suite in 5 dimensions, and they stayed competitive in 10 and 20 dimensions, which
    they had never seen. // Two follow-ups. LLaMEA-HPO hands parameter tuning to a
    hyper-parameter optimiser, so the LLM spends its queries on structure. And we
    control how much the model changes per mutation, with a heavy-tailed rate: GPT-4o
    follows such instructions, GPT-3.5 did not.""",
)
for k, (head, sub, c) in enumerate(
    [
        ("Select", "Keep the best algorithms (elitist μ+λ)", VIOLET),
        ("Vary", "The LLM refines, simplifies or writes anew", PINK),
        ("Evaluate", "Score and errors go back into the prompt", AMBER),
    ]
):
    x = 0.76 + k * 4.0
    labelled(
        s,
        x,
        1.75,
        3.55,
        1.15,
        c,
        [[B(head)], (sub, {"size": 14, "color": LIGHT})],
        size=20,
        after=3,
    )
    if k:
        arrow(s, [(x - 0.4, 2.32), (x - 0.06, 2.32)])
arrow(s, [(10.55, 2.95), (10.55, 3.2), (2.55, 3.2), (2.55, 2.98)])
labelled(
    s,
    0.76,
    3.5,
    11.81,
    1.0,
    MINT,
    [
        [
            "Found algorithms that ",
            B("outperform CMA-ES and differential evolution", MINT),
            " on 5-D BBOB, and stay competitive in 10-D and 20-D",
        ]
    ],
    size=17,
)
for k, (head, sub, c) in enumerate(
    [
        (
            "LLaMEA-HPO",
            "A hyper-parameter optimiser tunes each candidate, so the LLM can focus on structure: "
            "superior or comparable results at much lower query cost",
            SOFT,
        ),
        (
            "Mutation control",
            "The prompt sets how much code to change, drawn from a heavy-tailed distribution: "
            "faster convergence with GPT-4o; GPT-3.5 ignored the instruction",
            SOFT,
        ),
    ]
):
    labelled(
        s,
        0.76 + k * 6.0,
        4.75,
        5.81,
        1.75,
        c,
        [[B(head)], (sub, {"size": 14, "color": LIGHT})],
        size=18,
        after=4,
        align=PP_ALIGN.LEFT,
    )
cite(
    s,
    "van Stein & Bäck, IEEE TEVC 2025 · van Stein, Vermetten & Bäck, ACM TELO 2025 (LLaMEA-HPO) · "
    "Yin et al., 2025 (mutation control)",
)

# 7 --------------------------------------------------------------- fairness
s = canvas(
    "A fair comparison keeps everything but the method equal",
    80,
    """Suppose two papers each report a better method. If they used a different
    LLM, a different number of evaluations or different problems, we cannot tell
    which method is better. // BLADE fixes these five things. Same model. Same
    number of evaluated algorithms. Suites with fixed instances, and separate test instances for BBOB. Several
    seeds, because LLM-driven search is noisy. And always random search, because a
    method that does not beat it is not using its feedback.""",
)
rows = [
    ("", "What can go wrong", "What BLADE does"),
    (
        "LLM",
        "A stronger model hides a weaker method",
        "Every method gets the same model",
    ),
    (
        "Budget",
        "More attempts look like a better method",
        "Same number of evaluated algorithms",
    ),
    (
        "Problems",
        "Results overfit the instances used in the search",
        "BBOB suites split training and test instances",
    ),
    ("Luck", "One good run says little", "Several seeds per method and problem"),
    (
        "Baseline",
        "No sign that the feedback helps",
        "Random search with the same budget",
    ),
]
frame = s.shapes.add_table(
    len(rows), 3, Inches(0.76), Inches(1.85), Inches(11.81), Inches(4.6)
)
table = frame.table
frame._element.find(f".//{qn('a:tblPr')}").attrib.clear()
style = frame._element.find(f".//{qn('a:tableStyleId')}")
style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # no style, no grid
frame._element.find(f".//{qn('a:tblPr')}").set("firstRow", "1")
for col, w in zip(table.columns, (1.8, 5.1, 4.91)):
    col.width = Inches(w)
for i, row in enumerate(rows):
    for j, value in enumerate(row):
        cell = table.cell(i, j)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.15)
        cell.fill.solid()
        cell.fill.fore_color.theme_color = VIOLET if i == 0 else SOFT
        alpha(cell.fill, 45 if i == 0 else (12 if i % 2 else 5))
        head = i == 0 or j == 0
        c = WHITE if i == 0 else {0: AMBER, 1: LIGHT, 2: WHITE}[j]
        write(cell.text_frame, [(value, {"bold": head, "color": c})], size=16)

cite(s, "BLADE: van Stein, Kononova, Yin & Bäck, GECCO Companion 2025")

# 8 ----------------------------------------------------------- five stages
STAGES = [
    (
        "Define",
        SOFT,
        ["YAML experiment", "iohblade command", "Python API", "Coding-agent skill"],
    ),
    ("Components", VIOLET, ["Problems", "Methods", "LLMs", "Default suites"]),
    (
        "Run",
        AMBER,
        ["Seeds and repeats", "Parallel runs", "Isolated evaluation", "Exact budgets"],
    ),
    (
        "Record",
        MINT,
        ["Code and scores", "Prompts, feedback", "Configurations", "MLflow, Trackio"],
    ),
    ("Analyse", PINK, ["Convergence", "Compare methods", "Code evolution", "Web app"]),
]
s = canvas(
    "BLADE covers an experiment from definition to analysis",
    70,
    """From left to right. You define an experiment, normally in one YAML file. You
    pick components: problems, methods and LLMs, by name or your own. BLADE runs
    every combination with several seeds, each generated algorithm in its own
    process. It records every algorithm with its code, score, prompt and parent. And
    you analyse the results in a web app or in Python. // The rest of the talk
    walks through these stages.""",
)
for k, (name, c, items) in enumerate(STAGES):
    x = 0.76 + k * 2.42
    card(s, x, 1.9, 2.13, 4.5, c, 12)
    disc(s, x + 0.15, 2.1, 0.42, str(k + 1), c, 15)
    text(s, x + 0.65, 2.1, 1.48, 0.42, [[B(name)]], size=15, anchor=MSO_ANCHOR.MIDDLE)
    for j, item in enumerate(items):
        labelled(
            s, x + 0.12, 2.8 + j * 0.86, 1.89, 0.66, c, [item], size=14, tint=8
        ).line.fill.background()
    if k < 4:
        arrow(s, [(x + 2.15, 4.15), (x + 2.4, 4.15)], LIGHT, 2)

# 9 --------------------------------------------------------------- problems
s = new(
    "Afbeeldingsgalerij",
    "Problems range from test functions to GPU kernels",
    70,
    """BLADE has 26 built-in problem types. // Continuous black-box optimisation:
    BBOB, its box-constrained version SBOX-COST, and the many-affine
    combinations. // Packing and other geometry. // Mathematical problems from the
    AlphaEvolve work, such as the kissing number and spherical codes. //
    Combinatorial problems: travelling salesman, vehicle routing, graph colouring. //
    And applications: tuning GPU kernels, photonic structures, machine-learning
    pipelines. // In most of these the model writes the solver; the solver is what
    gets scored.""",
)
TILES = [
    (
        13,
        23,
        "tile-continuous.jpg",
        "Continuous",
        "BBOB, SBOX-COST, MA-BBOB",
        "Many-affine BBOB landscape",
    ),
    (
        15,
        24,
        "tile-packing.jpg",
        "Geometry",
        "Circle and hexagon packing, Heilbronn problems",
        "Circles packed in a square",
    ),
    (
        17,
        25,
        "tile-spheres.jpg",
        "Mathematics",
        "Kissing number, spherical codes, inequalities",
        "Points spread over a sphere",
    ),
    (
        19,
        26,
        "tile-routing.jpg",
        "Combinatorial",
        "TSP, vehicle routing, Steiner trees, colouring",
        "Vehicle routes from a depot",
    ),
    (
        21,
        27,
        "tile-kernels.jpg",
        "Applications",
        "GPU kernel tuning, photonics, AutoML",
        "Heat map of kernel configurations",
    ),
]
for (pic, cap, name, head, sub, alt), c in zip(TILES, (SOFT, AMBER, LIGHT, MINT, PINK)):
    fill_picture(s, pic, name, alt)
    write(
        ph(s, cap).text_frame,
        [[B(head, c)], (sub, {"color": WHITE, "size": 14})],
        size=18,
        after=4,
    )

# 10 ---------------------------------------------------------------- suites
s = new(
    "Content 4a",
    "Suites fix the problems, so results stay comparable",
    65,
    """You can pick single problems, but for a paper use a suite. A suite is a
    named set of problems with fixed instances and settings. // quick has five
    problems, to try out a setup. default combines the BBOB groups, the AlphaEvolve
    mathematics and the combinatorial problems: 28 in total, and the leaderboard uses
    it. full has 55. // For the BBOB suites the training and test instances are
    separate, so we can check whether an algorithm generalises.""",
)
fill_picture(s, 16, "arc-f16.jpg", "Two-dimensional landscape of BBOB function 16")
drop_body(s)
data = CategoryChartData()
SUITES = [
    ("quick", 5),
    ("bbob_groups", 5),
    ("combinatorial", 6),
    ("alphaevolve_math", 17),
    ("bbob", 24),
    ("default", 28),
    ("continuous_bbo", 30),
    ("full", 55),
]
data.categories = [n for n, _ in SUITES]
data.add_series("Problems", [v for _, v in SUITES])
chart = s.shapes.add_chart(
    XL_CHART_TYPE.BAR_CLUSTERED, *map(Inches, (0.7, 1.75, 5.75, 4.4)), data
).chart
chart.has_legend = False
chart.has_title = True
write(chart.chart_title.text_frame, [("Problems per suite", {"color": LIGHT})], size=14)
chart.font.size = Pt(12)
plot = chart.plots[0]
plot.gap_width = 45
plot.has_data_labels = True
plot.data_labels.font.size = Pt(12)
plot.data_labels.font.color.theme_color = WHITE
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
chart.category_axis.reverse_order = True
style_axis(chart.category_axis)
chart.value_axis.visible = False
chart.value_axis.has_major_gridlines = False
chart.value_axis.maximum_scale = 62
for i, (name, _) in enumerate(SUITES):
    fill = plot.series[0].points[i].format.fill
    fill.solid()
    fill.fore_color.theme_color = AMBER if name == "default" else VIOLET
text(
    s,
    0.8,
    6.25,
    5.6,
    0.5,
    [[B("default", AMBER), " is the leaderboard suite"]],
    size=16,
)

cite(
    s,
    "BBOB: Hansen et al. 2009 · MA-BBOB: Vermetten et al. 2023 · AlphaEvolve: Novikov et al. 2025",
)

# 11 ------------------------------------------------------------------ LLMs
s = canvas(
    "Any LLM works, hosted or on your own GPUs",
    65,
    """The LLM is the engine of every method, and BLADE treats them all the same
    way. Hosted models need a key, which comes from the environment and never goes
    into the YAML file. // For reproducibility we like local models: the model does not
    change under you between experiments. Ollama is the easiest start; for larger
    experiments vLLM is much faster. Anything that speaks the OpenAI protocol works
    through a base URL. // With provider multi you spread the calls over several
    servers.""",
)
for x, head, c, icons in [
    (
        0.76,
        "Hosted APIs",
        VIOLET,
        [
            ("openai", "OpenAI"),
            ("claude-color", "Claude"),
            ("gemini-color", "Gemini"),
            ("deepseek-color", "DeepSeek"),
        ],
    ),
    (
        6.82,
        "Local, on your own hardware",
        AMBER,
        [
            ("ollama", "Ollama"),
            ("vllm-color", "vLLM"),
            ("lmstudio", "LM Studio"),
            ("qwen-color", "Open models"),
        ],
    ),
]:
    card(s, x, 1.85, 5.75, 2.95, c, 12)
    text(s, x + 0.3, 2.05, 5.2, 0.4, [[B(head)]], size=18)
    for k, (icon, label) in enumerate(icons):
        picture(
            s, f"icon-{icon}.png", x + 0.38 + k * 1.34, 2.75, 1.0, alt=f"{label} logo"
        )
        text(
            s,
            x + 0.2 + k * 1.34,
            3.92,
            1.36,
            0.35,
            label,
            size=14,
            align=PP_ALIGN.CENTER,
        )
for k, (head, sub, c) in enumerate(
    [
        ("Keys stay out of the file", "${env:OPENAI_API_KEY}", MINT),
        ("Your own server", "base_url: http://localhost:8000/v1", AMBER),
        ("Spread the load", "provider: multi", PINK),
    ]
):
    labelled(
        s,
        0.76 + k * 4.0,
        5.1,
        3.8,
        1.3,
        c,
        [[B(head)], (sub, {"font": MONO, "size": 12, "color": c})],
        size=16,
        after=6,
    )

# 12 ------------------------------------------------------------- isolation
s = canvas(
    "Generated code can crash, so each evaluation is isolated",
    70,
    """The model writes code that nobody has read. It can crash, loop forever or
    use all memory. So each evaluation runs in a separate process, with its own virtual
    environment and a time limit. // Whatever happens, the experiment continues: a
    score, an error or a timeout, and the last two become feedback for the LLM. // If the
    benchmark itself is broken, BLADE notices: after three such failures in a row the
    run stops, so you do not burn the budget. // If asked: this is process isolation,
    not a security sandbox against malicious code. On main, generated code also no longer
    sees your environment variables, so it cannot read API keys; that is newer than
    release 1.3.0.""",
)
code(
    s,
    0.76,
    2.35,
    3.7,
    3.0,
    "generated code",
    [
        [P_("class"), " AdaptiveDE:"],
        [P_("  def"), " __call__(self, f):"],
        "    pop = np.random",
        "      .uniform(-5, 5,",
        "        (20, self.dim))",
        [P_("    while True"), ":"],
        "      ...",
    ],
    size=14,
    spacing=1.2,
)
card(s, 5.1, 1.95, 3.3, 3.8, VIOLET, 14)
text(s, 5.1, 2.12, 3.3, 0.4, [[B("One evaluation")]], size=18, align=PP_ALIGN.CENTER)
for k, item in enumerate(
    ["separate process", "own virtual environment", "time limit", "output captured"]
):
    labelled(
        s, 5.3, 2.7 + k * 0.72, 2.9, 0.58, SOFT, [item], size=15, tint=12
    ).line.fill.background()
for k, (head, sub, c) in enumerate(
    [
        ("Score", "ranks the algorithm", MINT),
        ("Error", "the message becomes feedback", PINK),
        ("Timeout", "stopped and reported as feedback", AMBER),
    ]
):
    y = 1.95 + k * 1.32
    labelled(
        s, 9.1, y, 3.47, 1.15, c, [[B(head, c)], (sub, {"size": 14})], size=18, after=2
    )
    arrow(
        s, [(8.45, 3.85), (8.72, 3.85), (8.72, y + 0.575), (9.05, y + 0.575)], c, 2.25
    )
arrow(s, [(4.51, 3.85), (5.05, 3.85)], LIGHT, 3)
text(
    s,
    0.76,
    6.1,
    11.81,
    0.4,
    [
        [
            "If the ",
            B("benchmark itself", AMBER),
            " is broken, the run stops early instead of using up the budget.",
        ]
    ],
    size=16,
    align=PP_ALIGN.CENTER,
)

# 13 --------------------------------------------------------------- part 2
section(
    "Your first experiment",
    "One YAML file and four commands",
    15,
    """Part two: how you run this yourself. Episodes one to three of the video
    tutorials show the same steps live.""",
)

# 14 -------------------------------------------------------------- commands
s = canvas(
    "Four commands take you from nothing to results",
    70,
    """Install the package, and you have the iohblade command. init writes a
    starter experiment. validate reads the file and reports every mistake with its line
    number. check runs a smoke test without calling an LLM. run starts the
    experiment. // The first three are free. Only run spends LLM calls. // The starter
    uses a local model through Ollama and packs circles into a circle, so you can try
    it on a laptop without an API key.""",
)
labelled(
    s,
    0.76,
    1.85,
    11.81,
    0.75,
    MUTED,
    [
        [
            ("pip install iohblade", {"font": MONO, "color": AMBER, "bold": True}),
            ("     or     ", {"color": LIGHT, "size": 14}),
            ("uv add iohblade", {"font": MONO, "color": AMBER, "bold": True}),
        ]
    ],
    size=18,
)
for k, (cmd, sub, c) in enumerate(
    [
        ("init", "Creates a starter experiment and a reference solution", LIGHT),
        ("validate", "Reports every mistake with its line number", SOFT),
        ("check", "Tests the whole setup without LLM calls", MINT),
        ("run", "Runs the experiment; run it again to resume", AMBER),
    ]
):
    x = 0.76 + k * 3.02
    card(s, x, 2.95, 2.75, 3.0, c, 12)
    disc(s, x + 0.2, 3.15, 0.5, str(k + 1), c, 17)
    text(
        s,
        x + 0.2,
        3.85,
        2.4,
        0.7,
        [
            ("iohblade", {"color": LIGHT, "size": 14}),
            (cmd, {"bold": True, "color": c, "size": 20}),
        ],
        font=MONO,
    )
    text(s, x + 0.2, 4.75, 2.4, 1.1, sub, size=15)
    if k < 3:
        arrow(s, [(x + 2.77, 4.45), (x + 3.0, 4.45)], LIGHT, 2)
text(
    s,
    0.76,
    6.2,
    11.81,
    0.4,
    [["Only ", B("run", AMBER), " spends LLM calls."]],
    size=16,
    align=PP_ALIGN.CENTER,
)

# 15 ------------------------------------------------------------------ YAML
s = canvas(
    "One YAML file describes the whole experiment",
    80,
    """This is the complete file from episode two. Four sections. // Experiment:
    five runs with seeds zero to four, a budget of a hundred algorithms per run, four runs
    in parallel. // LLMs: names of our own choice. The key comes from the
    environment. // Methods: LLaMEA gets a list of two models, which makes two methods. We
    add ShinkaEvolve and random search. // Problems: the five BBOB groups in five
    dimensions, and circle packing. // The file is also the record: you can share it or put
    it in the appendix of a paper.""",
)
code(
    s,
    0.76,
    1.7,
    7.3,
    5.0,
    "experiment.yml",
    [
        [K("version: "), "1"],
        [G_("experiment:")],
        "  {output_dir: results/compare,",
        "   runs: 5, budget: 100, n_jobs: 4}",
        [A_("llms:")],
        "  qwen: {provider: ollama,",
        '         model: "qwen2.5-coder:14b"}',
        "  gemini: {provider: gemini,",
        "           model: gemini-2.5-flash,",
        '           api_key: "${env:GEMINI_API_KEY}"}',
        [P_("methods:")],
        '  - {type: llamea, name: "LLaMEA-{llm}",',
        "     llm: [qwen, gemini]}",
        '  - {type: shinka_evolve, name: "Shinka-{llm}",',
        "     llm: qwen}",
        '  - {type: random_search, name: "RS-{llm}",',
        "     llm: qwen}",
        [K("problems:")],
        "  - suite: bbob_groups",
        "    params: {dim: 5, budget_factor: 1000}",
        "  - type: circle_packing",
    ],
    size=13,
    spacing=0.98,
)
for k, (head, sub, c) in enumerate(
    [
        ("Experiment", "5 seeds, 100 algorithms per run, 4 runs in parallel", MINT),
        ("LLMs", "Named once, used by any method", AMBER),
        ("Methods", "A list of LLMs gives one method per model", PINK),
        ("Problems", "Single problems or whole suites", SOFT),
    ]
):
    labelled(
        s,
        8.35,
        1.7 + k * 1.275,
        4.22,
        1.175,
        c,
        [[B(head, c)], (sub, {"size": 14})],
        size=17,
        after=3,
        align=PP_ALIGN.LEFT,
    )

# 16 -------------------------------------------------------------- validate
s = canvas(
    "Validate finds mistakes before you spend a token",
    70,
    """Two typos in the file. validate gives the file, line and column, and
    suggests the right name. Parameters are checked against the actual code, so a typo
    never silently falls back to a default. That matters for research: otherwise you
    would report a setting you did not run. // When the file is valid, you see the plan.
    Four methods, six problems, five seeds: 120 runs, each with a budget of a hundred. Look
    at that number before you start.""",
)
code(
    s,
    0.76,
    1.8,
    11.81,
    2.5,
    "iohblade validate typos.yml",
    [
        [P_("Invalid experiment configuration (2 issues):")],
        [A_("typos.yml:23:5"), "  methods[1].type:"],
        ["  Unknown method 'shinka_evolv'. ", G_("Did you mean 'shinka_evolve'?")],
        [A_("typos.yml:32:14"), "  problems[0].params.dims:"],
        [
            "  Unknown parameter 'dims' for suite 'bbob_groups'. ",
            G_("Did you mean 'dim'?"),
        ],
    ],
    size=16,
    spacing=1.2,
)
text(
    s,
    0.76,
    4.55,
    8,
    0.35,
    "After fixing them, validate shows the plan:",
    size=16,
    color=LIGHT,
)
for k, (n, label, c) in enumerate(
    [
        ("4", "methods", PINK),
        ("6", "problems", SOFT),
        ("5", "seeds", MINT),
        ("120", "runs", AMBER),
    ]
):
    x = 0.76 + k * 3.1
    labelled(s, x, 5.05, 2.51, 1.55, c, [[B(n, c)], (label, {"size": 16})], size=44)
    if k < 3:
        text(
            s,
            x + 2.51,
            5.05,
            0.59,
            1.55,
            "×" if k < 2 else "=",
            size=28,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )

# 17 ----------------------------------------------------------------- check
s = canvas(
    "Check tests the full setup without calling an LLM",
    60,
    """check is a smoke test. It scores a known reference solution on the problem, so
    we know the evaluation works. Then it runs every method for two steps with a stand-in
    for the LLM, which catches crashes and interface mistakes. // This takes seconds and is
    free. The first time takes longer, because BLADE builds the evaluation environment. //
    With the llm option, it also sends each model one short prompt, so a wrong key shows up
    now and not two hours into a run.""",
)
code(
    s,
    0.76,
    1.8,
    11.81,
    2.75,
    "iohblade check my-first-benchmark/experiment.yml",
    [
        [G_("[OK  ]"), " problem circle_packing_n40: evaluated smoke_test_solution"],
        "       reference_solution.py in 0.8s, fitness 579.05",
        [
            G_("[OK  ]"),
            " method LLaMEA-local: ran on 'circle_packing_n40' with budget 2",
        ],
        [G_("[OK  ]"), " method RS-local: ran on 'circle_packing_n40' with budget 2"],
        "",
        [G_("3 ok - ready to run.")],
    ],
    size=16,
    spacing=1.1,
)
for k, (head, sub, c) in enumerate(
    [
        (
            "Problem",
            "A known reference solution is scored, so the evaluation works",
            SOFT,
        ),
        ("Methods", "Each runs two steps with a stand-in LLM", MINT),
        ("LLMs", "Add --llm to send each model one short prompt", AMBER),
    ]
):
    labelled(
        s,
        0.76 + k * 4.0,
        4.9,
        3.8,
        1.6,
        c,
        [[B(head, c)], (sub, {"size": 15})],
        size=18,
        after=4,
        align=PP_ALIGN.LEFT,
    )

# 18 ---------------------------------------------------------------- resume
s = canvas(
    "Stopped runs resume, and setups never mix",
    65,
    """Long experiments get interrupted: a reboot, a time limit on the cluster, an API
    outage. Run the same command again: finished runs are skipped and the rest starts. You
    can also add seeds, methods or problems later, and only the new ones run. // What BLADE
    refuses is mixing setups. Here the folder has runs with a budget of 10 and the file says
    20. Continuing would compare them as if they were the same, so it stops and says what
    differs. // The dry-run option shows all this without starting anything. // If asked: the
    development version can also extend recorded runs to a larger budget with --extend.""",
)
for x, head, c in [
    (0.76, "Same setup: continue", MINT),
    (6.82, "Different budget: refuse", PINK),
]:
    text(s, x, 1.8, 5.75, 0.4, [[B(head, c)]], size=20)
code(
    s,
    0.76,
    2.4,
    5.75,
    2.75,
    "iohblade run --dry-run",
    [
        "Runs: 2 methods x 1 problems",
        "      x 3 seeds = 6",
        "",
        [G_("Resuming: 2 of 6 runs already")],
        [G_("finished and will be skipped;")],
        [G_("4 will run.")],
    ],
    size=16,
    spacing=1.15,
)
code(
    s,
    6.82,
    2.4,
    5.75,
    2.75,
    "iohblade run --dry-run",
    [
        [P_("Cannot resume:"), " The output"],
        "directory holds runs with another",
        "budget than this configuration.",
        "",
        "seed 0: 10 recorded, 20 planned",
    ],
    size=16,
    spacing=1.15,
)
labelled(
    s,
    0.76,
    5.5,
    11.81,
    0.95,
    AMBER,
    [
        [
            "Every run also stores the ",
            B("exact configuration", AMBER),
            " it used, so a result can always be traced back.",
        ]
    ],
    size=17,
)

# 19 --------------------------------------------------------------- part 3
section(
    "Make it your own",
    "Your problem, your method, and help from a coding agent",
    15,
    """Part three. The built-in parts are good for comparing methods, but most people
    come with a problem or a method of their own.""",
)

# 20 ----------------------------------------------------------- own problem
s = canvas(
    "Your own problem is one Python class",
    80,
    """A problem is a class with prompts and an evaluate method. The task prompt is the only
    thing the LLM knows about your problem, so spend time on it. // evaluate gets the
    generated code, runs it and sets a score with feedback. Make the feedback useful: not just
    a number, but what went wrong. // You do not have to protect yourself against bad code;
    that is what the isolation is for. // Start from the template: iohblade init with template
    custom-problem. The code here is shortened from that template.""",
)
code(
    s,
    0.76,
    1.7,
    7.6,
    5.0,
    "my_problem.py (shortened)",
    [
        [P_("class"), " MyProblem(Problem):"],
        [P_("  def"), " __init__(self, dim=5, budget=200):"],
        "    super().__init__(name=",
        '        "MyProblem", eval_timeout=60)',
        "    self.dim, self.budget = dim, budget",
        [G_("    self.task_prompt"), " = ", '"Write a class that..."'],
        [G_("    self.example_prompt"), " = EXAMPLE"],
        [G_("    self.format_prompt"), " = ", '"One code block."'],
        "",
        [P_("  def"), " evaluate(self, solution):"],
        "    namespace = {}",
        "    exec(solution.code, namespace)",
        "    name = first_class_name(solution.code)",
        "    algorithm = namespace[name](",
        "        budget=self.budget, dim=self.dim)",
        "    best_f, _ = algorithm(func)",
        [A_("    solution.set_scores"), "(-best_f,"],
        '        f"Best value found: {best_f:.4g}.")',
        [P_("    return"), " solution"],
    ],
    size=13,
    spacing=1.05,
)
for k, (head, sub, c) in enumerate(
    [
        (
            "Three prompts",
            "All the LLM knows about your problem: task, example and format",
            MINT,
        ),
        (
            "A score with feedback",
            "Say what went wrong, not only how good it was",
            AMBER,
        ),
        (
            "A reference solution",
            "iohblade check uses it to test the problem first",
            SOFT,
        ),
    ]
):
    labelled(
        s,
        8.65,
        1.7 + k * 1.7,
        3.92,
        1.6,
        c,
        [[B(head, c)], (sub, {"size": 15})],
        size=17,
        after=4,
        align=PP_ALIGN.LEFT,
    )

# 21 ------------------------------------------------------------ own method
s = canvas(
    "Your own method is one loop around two calls",
    70,
    """If you develop methods, this is the slide for you. It is a complete (1+1)
    strategy. Ask for a first solution. Then keep showing the best one with its feedback and
    ask for an improvement, and keep the child if it is better. // Two calls do the work.
    The helper message() stands for building the prompt text. sample_solution asks the LLM and turns the answer into a solution. Calling the problem
    evaluates it, isolated and logged. // Because it is a BLADE method, you can run it
    against the other nine on every suite by adding it to the YAML file.""",
)
code(
    s,
    0.76,
    1.75,
    7.6,
    4.75,
    "my_method.py (shortened)",
    [
        [P_("class"), " MyMethod(Method):"],
        [P_("  def"), " __call__(self, problem):"],
        "    minimise = problem.minimisation",
        "    prompt = [message(problem)]",
        ["    best = ", A_("problem"), "(", G_("self.llm.sample_solution"), "("],
        "        prompt))",
        "",
        [P_("    for"), " _ ", P_("in"), " range(self.budget - 1):"],
        "      prompt = [message(problem, best)]",
        ["      child = ", A_("problem"), "(", G_("self.llm.sample_solution"), "("],
        "          prompt))",
        [P_("      if"), " better(child.fitness,"],
        "                best.fitness, minimise):",
        "        best = child",
        "",
        [P_("    return"), " best"],
    ],
    size=13,
    spacing=1.12,
)
labelled(
    s,
    8.65,
    1.75,
    3.92,
    1.5,
    MINT,
    [
        [
            (
                "sample_solution()",
                {"font": MONO, "bold": True, "color": MINT, "size": 16},
            )
        ],
        "asks the LLM and extracts code, name and description",
    ],
    size=15,
    after=4,
    align=PP_ALIGN.LEFT,
)
labelled(
    s,
    8.65,
    3.375,
    3.92,
    1.5,
    AMBER,
    [
        [("problem()", {"font": MONO, "bold": True, "color": AMBER, "size": 16})],
        "evaluates in isolation, counts the budget and logs",
    ],
    size=15,
    after=4,
    align=PP_ALIGN.LEFT,
)
labelled(
    s,
    8.65,
    5.0,
    3.92,
    1.5,
    SOFT,
    [
        [B("Compare at once", SOFT)],
        "Add it to the YAML file next to the built-in methods",
    ],
    size=15,
    after=4,
    align=PP_ALIGN.LEFT,
)

# 22 ----------------------------------------------------------------- rules
s = new(
    "Content 2a",
    "Three rules keep your method’s comparison fair",
    55,
    """Three rules for your own method. // One: every call to the problem is one
    evaluation. When the budget is used up, further calls return a failure score, so going over
    gains nothing. // Two: respect the direction. Most problems are maximised, some are
    minimised; the problem tells you which. // Three: return the best solution you found, because
    that is what the run reports. // And one habit: always include random search. If you do not
    beat it with the same budget, you want to know that early.""",
)
fill_picture(
    s, 15, "arc-f8.jpg", "Two-dimensional landscape of the Rosenbrock function, BBOB f8"
)
drop_body(s)
for k, (head, sub, c) in enumerate(
    [
        ("Stay within the budget", "Each problem() call is one evaluation", VIOLET),
        (
            "Respect the direction",
            "problem.minimisation says which way is better",
            PINK,
        ),
        ("Return the best solution", "It is the result that the run reports", AMBER),
    ]
):
    y = 2.1 + 1.45 * k
    disc(s, 6.6, y, 0.6, str(k + 1), c, 20)
    text(
        s,
        7.5,
        y - 0.04,
        5.0,
        1.1,
        [[B(head)], (sub, {"color": LIGHT, "size": 16})],
        size=20,
        after=3,
    )

# 23 ----------------------------------------------------------------- agent
s = canvas(
    "A coding agent can do the setup, and you review it",
    70,
    """BLADE comes with a skill: a short manual that a coding agent such as Claude Code
    reads. One command installs it. Then you ask in plain words. // The agent starts from the
    template, writes the problem and the experiment, and fixes what validate and check report.
    The error messages say exactly what is wrong, so it can correct itself. It does a short
    trial run and then hands you the command for the full run. // Two things you must
    read yourself: the task prompt and the evaluate method. An agent can write a score that
    runs fine but measures the wrong thing, and then every method optimises for that.""",
)
code(
    s,
    0.76,
    1.8,
    11.81,
    1.75,
    "your request",
    [
        [
            M_("$ "),
            A_("iohblade skill"),
            M_("      # installs the manual for your agent"),
        ],
        [M_("> "), "Benchmark my scheduling heuristic problem with LLaMEA and"],
        "  ShinkaEvolve on a local Qwen model, 5 runs each.",
    ],
    size=15,
    spacing=1.15,
)
steps = [
    ("Template", "init", SOFT),
    ("Write", "problem, YAML", VIOLET),
    ("Fix", "validate, check", MINT),
    ("Trial run", "small budget", PINK),
]
for k, (head, sub, c) in enumerate(steps):
    x = 0.76 + k * 2.3
    labelled(
        s,
        x,
        4.15,
        1.95,
        1.3,
        c,
        [[B(head)], (sub, {"size": 14, "color": LIGHT})],
        size=17,
        after=3,
    )
    arrow(s, [(x + 1.98, 4.8), (x + 2.27, 4.8)], LIGHT, 2)
labelled(
    s,
    9.96,
    3.85,
    2.61,
    1.9,
    AMBER,
    [
        [B("You review", AMBER)],
        ("task prompt and evaluate(), then start the full run", {"size": 14}),
    ],
    size=18,
    after=4,
    tint=20,
)
text(
    s,
    0.76,
    5.65,
    8.85,
    0.35,
    "done by the agent",
    size=14,
    color=LIGHT,
    align=PP_ALIGN.CENTER,
)
text(
    s,
    0.76,
    6.2,
    11.81,
    0.4,
    [
        [
            "A wrong score still runs, and ",
            B("every method then optimises for it", AMBER),
            ".",
        ]
    ],
    size=17,
    align=PP_ALIGN.CENTER,
)

# 24 --------------------------------------------------------------- part 4
section(
    "What we learn",
    "How algorithms evolve, and which methods work",
    15,
    """Part four: the results. First how to look inside a run, then the leaderboard.""",
)

# 25 ------------------------------------------------------------------- CEG
s = canvas(
    "See how an algorithm evolved, not only its score",
    90,
    """This is my favourite view, the code evolution graph, here for one real run from
    the leaderboard: LLaMEA with Qwen3.8-27B on the first group of BBOB functions. Every
    dot is an algorithm the LLM wrote, linked to its parent. Left to right is the order of
    evaluation, the colour is the score, and the height is the number of code tokens. //
    Of the 200 algorithms, 83 failed, the open circles. The best one, with a score of
    0.70, appeared at evaluation 151. The pink line is its ancestry: eight algorithms.
    An early one, number 8, is the parent of many others. // Look at the height: the
    path stays near 900 to 1400 tokens for a long time, and the final step jumps to about
    2200. Longer code is not automatically better: many of the longest algorithms score low
    or fail.""",
)
picture(
    s,
    "ceg.png",
    0.6,
    1.65,
    8.3,
    alt="Code evolution graph of a real LLaMEA run: 200 algorithms by evaluation and code size",
)
for k, (head, sub, c) in enumerate(
    [
        ("Dot", "one algorithm; larger with more children", AMBER),
        ("Line", "links it to its parent", SOFT),
        ("Colour", "violet is worse, mint is best", MINT),
        ("Open circle", "failed: 83 of 200", MUTED),
        ("Pink path", "ancestry of the best one", PINK),
    ]
):
    text(
        s,
        9.4,
        1.85 + k * 0.92,
        3.17,
        0.85,
        [[B(head, LIGHT if c == MUTED else c)], (sub, {"size": 14})],
        size=17,
        after=2,
    )
cite(
    s,
    "LLaMEA (5+5), Qwen3.8-27B, BBOB group 1, seed 0; raw data doi:10.5281/zenodo.25082696 · "
    "Code evolution graphs: van Stein et al., GECCO 2025",
)

# ------------------------------------------------------- CEG across LLMs
s = canvas(
    "Each LLM writes code in its own style",
    80,
    """From the code evolution graph paper. We extract features from the syntax tree
    of every generated algorithm. On the left, a t-SNE projection of those features:
    the colours are different LLMs, plus random search, and they occupy largely separate
    regions. So each model has its own coding style. // In the middle, the graphs
    themselves, one row per LLM and one column per run, with code size on the vertical
    axis. With GPT-4o the code keeps growing during a run. // Does complexity help? It
    depends on the problem: on black-box optimisation and bin packing, more complex code
    went with better scores; on the travelling salesperson problem, simpler code did
    better.""",
)
figure(
    s,
    "paper-tsne.png",
    0.72,
    1.85,
    4.0,
    4.55,
    "t-SNE of code features, one colour per LLM",
)
figure(
    s,
    "paper-cegs.png",
    4.95,
    1.85,
    4.25,
    4.55,
    "Code evolution graphs for three LLMs and three runs each",
)
for k, (head, sub, c) in enumerate(
    [
        ("Own style", "LLMs fill different regions of code-feature space", VIOLET),
        ("Code grows", "steadily during a run, most with GPT-4o", PINK),
        ("It depends", "complexity helped on BBOB and bin packing, not on TSP", AMBER),
    ]
):
    text(
        s,
        9.55,
        1.9 + k * 1.55,
        3.02,
        1.4,
        [[B(head, c if c != VIOLET else SOFT)], (sub, {"size": 15})],
        size=19,
        after=3,
    )
cite(
    s,
    "van Stein, Kononova, Kotthoff & Bäck, Code Evolution Graphs, GECCO 2025 (figures 1 and 2) · doi:10.1145/3712256.3726328",
)

# ------------------------------------------------------- behaviour space
s = canvas(
    "Behaviour explains why a variant wins",
    80,
    """Code is one side; what the algorithm does when it runs is the other. Here we
    compared six LLaMEA variants on ten BBOB functions and logged behaviour metrics for
    every generated algorithm: how much it explores, exploits, converges and stagnates.
    // The pictures are search trajectory networks in that behaviour space, one per
    variant. The best variant was an elitist 1+1 strategy that alternates a
    simplification prompt and a new-random prompt. The better algorithms exploit more,
    converge faster and stagnate less. // BLADE computes these behaviour metrics for your
    own runs.""",
)
figure(
    s,
    "paper-stn.png",
    0.75,
    1.85,
    7.4,
    4.6,
    "Search trajectory networks of six LLaMEA variants",
)
for k, (head, sub, c) in enumerate(
    [
        (
            "Six variants",
            "different mutation prompts and selection, 10 BBOB functions",
            SOFT,
        ),
        ("Best one", "elitist 1+1 with simplify and random-new prompts", PINK),
        ("Why", "more exploitation, faster convergence, less stagnation", AMBER),
    ]
):
    text(
        s,
        8.65,
        1.9 + k * 1.55,
        3.9,
        1.4,
        [[B(head, c)], (sub, {"size": 15})],
        size=19,
        after=3,
    )
cite(
    s,
    "van Stein, Yin, Kononova, Bäck & Ochoa, Behaviour space analysis of LLM-driven meta-heuristic discovery, 2025 (figure 5) · arXiv:2507.03605",
)

# ------------------------------------------------------------------ SAGE
s = canvas(
    "Code features can steer the next mutation",
    80,
    """We can also use the code features while searching. LLaMEA-SAGE learns, from all
    algorithms evaluated so far, which syntax-tree and complexity features go with good
    scores, explains that model with SHAP, and turns the most important feature into one
    sentence in the mutation prompt, for example to reduce the cyclomatic complexity.
    // It reaches the same performance sooner in a small controlled experiment. The
    figure is the larger MA-BBOB experiment: its mean is highest. Be careful: with five
    seeds the difference with plain LLaMEA is not statistically significant.""",
)
figure(
    s,
    "paper-sage.png",
    0.75,
    1.85,
    6.0,
    4.6,
    "Best score over evaluations for four methods on MA-BBOB",
)
for k, (label, head) in enumerate(
    [
        ("1", "Extract features from the code of each algorithm"),
        ("2", "Fit a surrogate and explain it with SHAP"),
        ("3", "Say it in words in the next mutation prompt"),
    ]
):
    disc(s, 7.2, 1.95 + k * 0.82, 0.5, label, AMBER, 16)
    text(s, 7.9, 1.95 + k * 0.82, 4.67, 0.6, head, size=16, anchor=MSO_ANCHOR.MIDDLE)
labelled(
    s,
    7.2,
    4.6,
    5.37,
    1.85,
    VIOLET,
    [
        [B("On MA-BBOB")],
        (
            "Highest mean score of LLaMEA-SAGE, LLaMEA, LHNS and MCTS-AHD. "
            "Against LLaMEA not significant with 5 seeds (p = 0.44).",
            {"size": 15},
        ),
    ],
    size=18,
    after=4,
    tint=22,
    align=PP_ALIGN.LEFT,
)
cite(
    s,
    "van Stein, Kononova, Kotthoff & Bäck, LLaMEA-SAGE, 2026 (figure 7) · arXiv:2601.21511",
)

# 26 -------------------------------------------------------------- analysis
s = canvas(
    "Explore in the web app, make figures in Python",
    65,
    """Two ways to analyse. The web app shows all runs, also while they are running:
    convergence per method, the evolution graph, the full LLM conversations, and the best
    algorithms, ready to download. Read them: often you recognise known ideas, sometimes there
    is something new. // For a paper, open the same folder in Python. Three calls give the
    convergence plot, the box plots and the table with means, standard deviations and significance.
    // For continuous problems, the behaviour metrics describe how an algorithm searches, for
    example how much it explores.""",
)
card(s, 0.76, 1.8, 4.6, 4.8, PINK, 12)
text(
    s,
    1.0,
    2.0,
    4.2,
    0.7,
    [
        [B("Web app", PINK)],
        ("iohblade-webapp", {"font": MONO, "size": 14, "color": LIGHT}),
    ],
    size=20,
    after=3,
)
for k, (head, sub) in enumerate(
    [
        ("Convergence", "best score so far, per method"),
        ("Code evolution", "every algorithm and its parent"),
        ("Conversations", "each prompt and each answer"),
        ("Top solutions", "download the best algorithms"),
    ]
):
    text(
        s,
        1.0,
        3.0 + k * 0.88,
        4.2,
        0.8,
        [[B(head)], (sub, {"size": 14, "color": LIGHT})],
        size=16,
        after=1,
    )
code(
    s,
    5.65,
    1.8,
    6.92,
    3.3,
    "analysis.py",
    [
        [P_("from"), " iohblade.loggers ", P_("import"), " ExperimentLogger"],
        [P_("from"), " iohblade.plots ", P_("import"), " ("],
        "    fitness_table, plot_boxplot_fitness,",
        "    plot_convergence)",
        "",
        "logger = ExperimentLogger(",
        '    "results/compare", read=True)',
        [A_("plot_convergence"), "(logger)"],
        [A_("plot_boxplot_fitness"), "(logger)"],
        [A_("fitness_table"), "(logger)"],
    ],
    size=14,
    spacing=1.05,
)
labelled(
    s,
    5.65,
    5.4,
    6.92,
    1.2,
    AMBER,
    [
        [
            "The table marks a method in ",
            B("bold", AMBER),
            " only when it is significantly better than all others.",
        ]
    ],
    size=16,
    align=PP_ALIGN.LEFT,
)

# 27 ----------------------------------------------------------- leaderboard
RESULTS = [  # docs/leaderboard.rst, Qwen3.8-27B: rank, AUC@200, 95% CI
    ("LLaMEA", 2.89, 0.660, 0.649, 0.670),
    ("EoH", 3.25, 0.632, 0.617, 0.648),
    ("MCTS-AHD", 3.54, 0.630, 0.610, 0.649),
    ("FunSearch", 4.39, 0.602, 0.585, 0.620),
    ("ShinkaEvolve", 4.71, 0.593, 0.571, 0.612),
    ("ReEvo", 5.43, 0.532, 0.506, 0.558),
    ("Random search", 5.71, 0.554, 0.539, 0.571),
    ("LHNS-VNS", 6.07, 0.500, 0.479, 0.523),
]
s = canvas(
    "LLaMEA ranks first, but the top five are close",
    90,
    """The leaderboard: eight methods, the 28 problems of the default suite, 200 evaluated
    algorithms per run and 5 seeds, here with Qwen3.8-27B. The score is the area under the
    best-so-far curve: 0 is the example in the prompt, 1 is the reference value. Higher is
    better. // LLaMEA has the best mean rank. But mean ranks closer than 1.98 do not differ
    significantly, so the violet bars, the first five, are statistically tied with it. // The three
    in grey-blue are significantly behind LLaMEA, and random search is one of them. ReEvo and
    LHNS score below random search here. // Disclosure: LLaMEA is our own method; all
    configurations and raw data are public, so you can check. // If asked about statistics:
    Friedman test, p below 10 to the minus 6, then Nemenyi at 0.05. The bars are sorted by mean
    rank, which is why random search stands below ReEvo although its average score is higher.""",
)
data = CategoryChartData(number_format="0.00")
data.categories = [f"{n} ({r:.2f})" for n, r, *_ in RESULTS]
data.add_series("AUC@200", [v for _, _, v, *_ in RESULTS])
chart = s.shapes.add_chart(
    XL_CHART_TYPE.BAR_CLUSTERED, *map(Inches, (0.6, 1.7, 8.3, 4.75)), data
).chart
chart.has_legend = False
chart.has_title = False
chart.font.size = Pt(13)
plot = chart.plots[0]
plot.gap_width = 40
chart.category_axis.reverse_order = True
style_axis(chart.category_axis, 13)
axis = chart.value_axis
style_axis(axis, 12, grid=True)
axis.minimum_scale, axis.maximum_scale, axis.major_unit = 0, 0.8, 0.2
axis.tick_labels.number_format, axis.tick_labels.number_format_is_linked = "0.0", False
axis_title(axis, "Mean AUC@200 over 28 problems, with 95% confidence interval")
# reverse_order moves the value axis to the top; put it back at the bottom
axis._element.find(qn("c:crosses")).set("val", "max")
series = plot.series[0]
for i, _ in enumerate(RESULTS):
    fill = series.points[i].format.fill
    fill.solid()
    fill.fore_color.theme_color = VIOLET if i < 5 else MUTED


def cache(tag, values):
    pts = "".join(
        f'<c:pt idx="{i}"><c:v>{v:.3f}</c:v></c:pt>' for i, v in enumerate(values)
    )
    return (
        f"<c:{tag}><c:numLit><c:formatCode>General</c:formatCode>"
        f'<c:ptCount val="{len(values)}"/>{pts}</c:numLit></c:{tag}>'
    )


bars = parse_xml(
    f'<c:errBars {nsdecls("c", "a")}><c:errBarType val="both"/>'
    f'<c:errValType val="cust"/><c:noEndCap val="0"/>'
    + cache("plus", [hi - v for _, _, v, _, hi in RESULTS])
    + cache("minus", [v - lo for _, _, v, lo, _ in RESULTS])
    + '<c:spPr><a:ln w="19050"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill>'
    "</a:ln></c:spPr></c:errBars>"
)
series._element.find(qn("c:cat")).addprevious(bars)
labelled(
    s,
    9.2,
    1.85,
    3.37,
    1.95,
    VIOLET,
    [
        [B("Violet: top five")],
        (
            "the other four do not differ significantly from LLaMEA in mean rank",
            {"size": 15},
        ),
    ],
    size=18,
    after=4,
    tint=22,
    align=PP_ALIGN.LEFT,
)
labelled(
    s,
    9.2,
    4.05,
    3.37,
    1.95,
    MUTED,
    [
        [B("Grey-blue: bottom three")],
        ("significantly behind LLaMEA, including random search", {"size": 15}),
    ],
    size=18,
    after=4,
    tint=22,
    align=PP_ALIGN.LEFT,
)
text(
    s,
    0.76,
    6.5,
    11.8,
    0.3,
    "Mean rank in brackets, lower is better. Qwen3.8-27B, budget 200, 5 seeds; Friedman and Nemenyi tests, α = 0.05.",
    size=12,
    color=LIGHT,
)

cite(
    s,
    "Leaderboard: xai-liacs.github.io/BLADE/leaderboard.html · raw data doi:10.5281/zenodo.25082696",
    y=6.76,
)

# 28 ---------------------------------------------------------- LLM vs method
s = canvas(
    "Reasoning models raise scores and narrow the gap",
    80,
    """Now the same comparison across four LLMs, for the three methods that ran with all of
    them. // Going from left to right, every method improves. With the two reasoning models on
    the right, random search almost catches up: its distance to LLaMEA is 0.11 with plain
    Qwen, and 0.03 and 0.02 with the reasoning models. With Mistral, the weakest model, it is
    also small: 0.04. // This costs: those models use 2.4 to 7.1
    times the tokens per run of plain Qwen. // So the choice of LLM matters at least as much as the choice of
    method: LLaMEA moves by 0.29 across the four LLMs, while the eight methods with plain Qwen
    span 0.16. And a comparison that changes both at once says little. // If asked: ReEvo is the
    exception. With Inkling 2 Mini most of its runs ended early, because the replies ran out of
    tokens before any code was written.""",
)
data = CategoryChartData(number_format="0.00")
data.categories = [
    "Mistral Small 4",
    "Qwen3.8-27B",
    "Qwen3.8-27B thinking",
    "Inkling 2 Mini",
]
data.add_series("LLaMEA", (0.467, 0.660, 0.726, 0.759))
data.add_series("EoH", (0.477, 0.632, 0.707, 0.734))
data.add_series("Random search", (0.423, 0.554, 0.693, 0.737))
chart = s.shapes.add_chart(
    XL_CHART_TYPE.COLUMN_CLUSTERED, *map(Inches, (0.6, 1.7, 8.5, 4.8)), data
).chart
chart.font.size = Pt(13)
chart.font.color.theme_color = WHITE
chart.has_title = False
chart.has_legend = True
chart.legend.position = XL_LEGEND_POSITION.TOP
chart.legend.include_in_layout = False
chart.legend.font.size = Pt(14)
chart.legend.font.color.theme_color = WHITE
plot = chart.plots[0]
plot.gap_width, plot.overlap = 55, -5
plot.has_data_labels = True
plot.data_labels.font.size = Pt(12)
plot.data_labels.font.color.theme_color = WHITE
plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.00", False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
for ser, c in zip(plot.series, (VIOLET, PINK, MINT)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.theme_color = c
style_axis(chart.category_axis, 13)
style_axis(chart.value_axis, 12, grid=True)
axis = chart.value_axis
axis.minimum_scale, axis.maximum_scale, axis.major_unit = 0, 1.0, 0.2
axis.tick_labels.number_format, axis.tick_labels.number_format_is_linked = "0.0", False
axis_title(axis, "Mean AUC@200")
text(s, 9.4, 1.85, 3.17, 0.7, [[B("LLaMEA’s lead over random search")]], size=16)
labelled(
    s,
    9.4,
    2.65,
    3.17,
    1.2,
    VIOLET,
    [[B("0.11", WHITE)], ("Qwen3.8-27B", {"size": 14, "color": LIGHT})],
    size=30,
)
labelled(
    s,
    9.4,
    4.0,
    3.17,
    1.2,
    MINT,
    [
        [B("0.03 and 0.02", MINT)],
        ("the two reasoning models", {"size": 14, "color": LIGHT}),
    ],
    size=24,
)
labelled(
    s,
    9.4,
    5.35,
    3.17,
    1.15,
    AMBER,
    [
        [B("2.4 to 7.1×", AMBER)],
        ("the tokens of plain Qwen", {"size": 14, "color": LIGHT}),
    ],
    size=24,
)
text(
    s,
    0.76,
    6.55,
    11.8,
    0.3,
    "The two models on the right are reasoning models. 28 problems of the default suite, budget 200, 5 seeds.",
    size=12,
    color=LIGHT,
)

# ------------------------------------------------------- prompts, operators
s = canvas(
    "What goes into the prompt matters too",
    80,
    """Besides the method and the model, there is the prompt. Two recent studies of
    ours. // First: we traced which tokens of the prompt drive the generated code. The
    code examples, with their strategy instructions, have the strongest influence. So we
    put known benchmark algorithms in as priors. A simple 1+1 search with those priors
    had the best average rank in five of six settings, against six other methods.
    // Second: LLM-OpBench measures mutation and crossover prompts one parent and child
    at a time, which is cheaper than full runs. No operator is best throughout, and
    choosing operators adaptively beats choosing them at random.""",
)
for k, (head, question, points, c) in enumerate(
    [
        (
            "Strong priors",
            "Which part of the prompt shapes the code?",
            [
                "The code examples and their instructions, most of all",
                "A simple (1+1) search seeded with benchmark algorithms: best average rank in 5 of 6 settings",
            ],
            PINK,
        ),
        (
            "LLM-OpBench",
            "Which mutation or crossover prompt should be used?",
            [
                "Ten operators, compared on parent and child pairs: none is best throughout",
                "Adaptive operator selection beats uniform random selection",
            ],
            AMBER,
        ),
    ]
):
    x = 0.76 + k * 6.0
    card(s, x, 1.8, 5.81, 4.65, c, 12)
    text(s, x + 0.3, 2.05, 5.2, 0.5, [[B(head, c)]], size=22)
    text(s, x + 0.3, 2.7, 5.2, 0.8, question, size=17, color=LIGHT)
    for j, point in enumerate(points):
        disc(s, x + 0.32, 3.75 + j * 1.25 + 0.08, 0.16, "", c)
        text(s, x + 0.7, 3.75 + j * 1.25, 4.8, 1.1, point, size=16)
cite(
    s,
    "Huang et al., LLMs benefit from strong priors, 2026, arXiv:2603.02792 · Kovalchyk et al., LLM-OpBench, 2026, arXiv:2612.11438",
)

# ---------------------------------------------------------- applications
s = canvas(
    "The same loop designs far more than heuristics",
    90,
    """The design loop is general: you only need something to generate and a way to
    score it. Some examples from our group and collaborators. // Bayesian optimisation
    algorithms, single and multi objective. Photonic structures, such as mirrors and solar
    cell coatings. Complete AutoML pipelines. Cheap proxy functions that stand in for an
    expensive real problem. And even the benchmark problems themselves. // Any of these can
    become a BLADE problem.""",
)
for k, (head, body, source, c) in enumerate(
    [
        (
            "Bayesian optimisation",
            "LLaMEA-BO beats state-of-the-art baselines on 19 of 24 BBOB functions in 5-D",
            "Li et al., 2025",
            VIOLET,
        ),
        (
            "Multi-objective BO",
            "Synthetic tests: hypervolume 0.97 against 0.87 for qParEGO, about 60× less run time",
            "Laskaris et al., 2026",
            VIOLET,
        ),
        (
            "Photonics",
            "Generated optimisers match or surpass established methods on large inverse-design cases",
            "Yin et al., GECCO 2025",
            PINK,
        ),
        (
            "AutoML pipelines",
            "LACE evolves whole programs; significantly better than auto-sklearn and H2O on 68 tasks",
            "Kitharidis et al., 2026",
            PINK,
        ),
        (
            "Expensive problems",
            "Design on cheap proxy functions with a similar landscape, then validate on the real problem",
            "Yin et al., 2026",
            AMBER,
        ),
        (
            "Benchmark design",
            "Generate test functions with chosen properties, such as multimodality",
            "Skvorc et al., EvoApplications 2026",
            MINT,
        ),
    ]
):
    i, j = divmod(k, 3)
    labelled(
        s,
        0.76 + j * 4.0,
        1.8 + i * 2.35,
        3.8,
        2.15,
        c,
        [
            [B(head)],
            (body, {"size": 14, "color": LIGHT}),
            (source, {"size": 11, "color": SOFT}),
        ],
        size=18,
        after=6,
        align=PP_ALIGN.LEFT,
    )
cite(s, "Full references follow the questions slide.")

# 29 ------------------------------------------------------------- takeaways
s = canvas(
    "Compare fairly, look inside, and try it today",
    70,
    """Three things to take home. // One: compare design methods with the same LLM, budget
    and problems, and always include random search. // Two: look at what was designed, not only at
    the score. // Three: the LLM matters as much as the method, so report it and vary one thing at a
    time. // To start: install the package, run init, check and run. You can have a first result
    today with a local model. The video tutorials and the documentation go through every step.""",
)
for k, (head, sub, c) in enumerate(
    [
        (
            "Compare fairly",
            "Same LLM, budget and problems, with random search as the baseline",
            VIOLET,
        ),
        (
            "Look inside",
            "The code, its ancestry and the prompts explain the score",
            PINK,
        ),
        (
            "Vary one thing",
            "The LLM matters as much as the method, so do not change both",
            AMBER,
        ),
    ]
):
    y = 1.95 + k * 1.52
    disc(s, 0.8, y + 0.05, 0.6, str(k + 1), c, 20)
    text(
        s,
        1.7,
        y,
        4.7,
        1.3,
        [[B(head)], (sub, {"size": 16, "color": LIGHT})],
        size=20,
        after=3,
    )
code(
    s,
    6.82,
    1.85,
    5.75,
    2.65,
    "start today",
    [
        [M_("$ "), A_("pip install iohblade")],
        [M_("$ "), "iohblade init my-exp"],
        [M_("$ "), "iohblade check my-exp/experiment.yml"],
        [M_("$ "), "iohblade run my-exp/experiment.yml"],
        [G_("Results: my-exp/results/...")],
    ],
    size=15,
    spacing=1.4,
)
card(s, 6.82, 4.75, 5.75, 1.75, SOFT, 12)
text(
    s,
    7.05,
    4.92,
    5.3,
    1.5,
    [
        [B("Please cite", SOFT)],
        "N. van Stein, A. V. Kononova, H. Yin, T. Bäck. BLADE: Benchmark suite for LLM-driven Automated Design and Evolution of iterative optimisation heuristics. GECCO ’25 Companion.",
        [("doi.org/10.1145/3712255.3734347", {"color": LIGHT})],
    ],
    size=14,
    after=2,
)

# 30 --------------------------------------------------------------- closing
s = new(
    "Eindtitel",
    "Questions?",
    30,
    """Thank you. The code goes to the documentation, which links to the GitHub repository,
    the leaderboard and the tutorials. We are curious what you will build with it, so let us know
    on GitHub. // Leave this slide up during the questions.""",
)
ph(s, 1).text_frame.text = "Tell us what you build with BLADE"
picture(s, "curves.png", 2.6, 0.6, 10.7, alt="", opacity=14, back=True)
picture(s, "qr-docs.png", 5.57, 3.0, 2.2, alt="QR code for the BLADE documentation")
text(
    s,
    4.65,
    5.4,
    6.9,
    1.4,
    [
        [B("Docs and leaderboard  "), (DOCS, {"color": SOFT})],
        [B("Code  "), ("github.com/XAI-liacs/BLADE", {"color": MINT})],
        [B("Install  "), ("pip install iohblade", {"color": AMBER, "font": MONO})],
    ],
    size=17,
    after=6,
)

# ------------------------------------------------------------ references
OURS = [
    "N. van Stein, T. Bäck. LLaMEA: a large language model evolutionary algorithm for automatically generating metaheuristics. IEEE Trans. Evolutionary Computation, 2025. doi:10.1109/TEVC.2024.3497793",
    "N. van Stein, D. Vermetten, T. Bäck. In-the-loop hyper-parameter optimization for LLM-based automated design of heuristics. ACM TELO, 2025. doi:10.1145/3731567",
    "H. Yin, A. V. Kononova, T. Bäck, N. van Stein. Controlling the mutation in large language models for the efficient evolution of algorithms. 2025. arXiv:2412.03250",
    "N. van Stein, A. V. Kononova, H. Yin, T. Bäck. BLADE: benchmark suite for LLM-driven automated design and evolution of iterative optimisation heuristics. GECCO Companion, 2025. doi:10.1145/3712255.3734347",
    "N. van Stein, A. V. Kononova, L. Kotthoff, T. Bäck. Code evolution graphs: understanding large language model driven design of algorithms. GECCO, 2025. doi:10.1145/3712256.3726328",
    "N. van Stein, H. Yin, A. V. Kononova, T. Bäck, G. Ochoa. Behaviour space analysis of LLM-driven meta-heuristic discovery. 2025. arXiv:2507.03605",
    "N. van Stein, A. V. Kononova, L. Kotthoff, T. Bäck. LLaMEA-SAGE: guiding automated algorithm design with structural feedback from explainable AI. 2026. arXiv:2601.21511",
    "Q. Huang, F. Ye, A. Shahane, T. Bäck, N. van Stein. From heuristic selection to automated algorithm design: LLMs benefit from strong priors. 2026. arXiv:2603.02792",
    "I. Kovalchyk, K. Simonides, T. Rios, T. Bäck, A. V. Kononova, N. van Stein. LLM-OpBench: efficient benchmarking and selection of LLM operators. 2026. arXiv:2612.11438",
    "W. Li, N. van Stein, T. Bäck, E. Raponi. LLaMEA-BO: a large language model evolutionary algorithm for automatically generating Bayesian optimization algorithms. 2025. arXiv:2505.21034",
    "G. Laskaris, R. Brasher, N. van Stein, E. Raponi, T. Bäck, F. Neukart. LLM-driven evolutionary generation of multi-objective Bayesian optimization algorithms. 2026. arXiv:2607.08791",
    "H. Yin, A. V. Kononova, T. Bäck, N. van Stein. Optimizing photonic structures with large language model driven algorithm discovery. GECCO Companion, 2025. doi:10.1145/3712255.3734288",
    "S. Kitharidis, C. J. Veenman, J. N. van Rijn, T. Bäck, N. van Stein. Evolving executable pipeline programs for AutoML with language models. 2026. arXiv:2608.16416",
    "H. Yin, S. Pan, Z. Wei, J. C. Wong, Y.-S. Ong, A. V. Kononova, T. Bäck, N. van Stein. Landscape-aware automated algorithm design. 2026. arXiv:2602.04529",
    "U. Skvorc, N. van Stein, M. Seiler, B. Grimme, T. Bäck, H. Trautmann. LLM driven design of continuous optimization problems with controllable high-level properties. EvoApplications, 2026. arXiv:2601.18846",
    "D. Chauhan, B. Dutta, I. Bala, N. van Stein, T. Bäck, A. Yadav. Large language models and evolutionary computation: a critical review. Computer Science Review 63, 2027. doi:10.1016/j.cosrev.2026.101050",
]
OTHERS = [
    "F. Liu et al. Evolution of heuristics: towards efficient automatic algorithm design using large language model. ICML, 2024. arXiv:2401.02051",
    "H. Ye et al. ReEvo: large language models as hyper-heuristics with reflective evolution. NeurIPS, 2024. arXiv:2402.01145",
    "S. Yao et al. Multi-objective evolution of heuristic using large language model. 2024. arXiv:2409.16867",
    "B. Romera-Paredes et al. Mathematical discoveries from program search with large language models. Nature 625, 2024.",
    "R. T. Lange, Y. Imajuku, E. Cetin. ShinkaEvolve: towards open-ended and sample-efficient program evolution. 2025. arXiv:2509.19349",
    "Z. Xie, F. Liu, Z. Wang, Q. Zhang. LLM-driven neighborhood search for efficient heuristic design. IEEE CEC, 2025.",
    "Z. Zheng, Z. Xie, Z. Wang, B. Hooi. Monte Carlo tree search for comprehensive exploration in LLM-based automatic heuristic design. ICML, 2025. arXiv:2501.08603",
    "A. Novikov et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. 2025. arXiv:2506.13131",
    "N. Hansen, S. Finck, R. Ros, A. Auger. Real-parameter black-box optimization benchmarking 2009: noiseless functions definitions. INRIA RR-6829, 2009.",
    "D. Vermetten, F. Ye, T. Bäck, C. Doerr. MA-BBOB: a problem generator for black-box optimization using affine combinations and shifts. 2023. arXiv:2312.11083",
]
for title, entries, size in [
    ("References: our work", OURS[:8], 13),
    ("References: our work, continued", OURS[8:], 13),
    ("References: methods and benchmarks", OTHERS, 13),
]:
    s = canvas(title, 0, """Backup slide with the sources cited in the talk.""")
    text(s, 0.76, 1.7, 11.81, 5.0, entries, size=size, after=7)

# ---------------------------------------------------------------- finish ---
for number, slide in enumerate(prs.slides, 1):  # slide numbers, as in the template
    if slide.slide_layout.name.endswith(("3a", "4a")):  # readable on the picture
        plate = card(slide, 12.12, 6.94, 0.6, 0.38, DARK, 75, name="Number plate")
        plate.line.fill.background()
    slide.shapes._spTree.append(
        parse_xml(
            f"<p:sp {nsdecls('p', 'a')}><p:nvSpPr><p:cNvPr id=\"9{number:03d}\" "
            f'name="Slide number"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{Inches(11.9)}" y="{Inches(6.98)}"/>'
            f'<a:ext cx="{Inches(0.67)}" cy="{Inches(0.3)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"/>'
            f'<a:lstStyle/><a:p><a:pPr algn="r"/>'
            f'<a:fld id="{{5EE7099E-8998-4851-915A-4F48318082E0}}" type="slidenum">'
            f'<a:rPr lang="en-GB" sz="1100"><a:solidFill><a:schemeClr val="tx1"/>'
            f"</a:solidFill></a:rPr><a:t>{number}</a:t></a:fld></a:p></p:txBody></p:sp>"
        )
    )
core = prs.core_properties
core.title = "BLADE: benchmarking LLM-driven automated algorithm design"
core.author = core.last_modified_by = "Niki van Stein"
core.subject, core.keywords, core.comments = "BLADE talk", "", ""
out = HERE / "blade-talk.pptx"
prs.save(out)
total = sum(seconds)
print(f"wrote {out}: {len(seconds)} slides, {total // 60}:{total % 60:02d} min")
