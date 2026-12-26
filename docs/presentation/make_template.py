"""Restyle the Universiteit Leiden template with the BLADE visuals.

    uv run --with python-pptx python docs/presentation/make_template.py \\
        path/to/leiden-template.pptx

Kept from Leiden: the logo, the arc-shaped picture layouts, Merriweather and
Arial, and navy and light blue as theme colours. From BLADE: the dark glow
background, the violet/pink/amber/mint accents and the leaf.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

COLORS = {
    "dk1": "0B0D12",  # BLADE background
    "lt1": "FFFFFF",
    "dk2": "001158",  # Leiden navy
    "lt2": "BCD2FF",  # Leiden light blue
    "accent1": "7C5CFF",  # violet
    "accent2": "FF7AB6",  # pink
    "accent3": "FFB547",  # amber
    "accent4": "8EE6C0",  # mint
    "accent5": "B8A9FF",  # soft violet
    "accent6": "8592BC",  # Leiden muted blue
    "hlink": "B8A9FF",
    "folHlink": "8592BC",
}
KEEP = [
    "Geen afbeelding",
    "2_Meerdere",
    "Eindtitel",
    "Inhoud | Content",
    "Geen achtergrond",
    "Twee blokken",
    "Afbeeldingsgalerij",
    "Text 100%",
]


def restyle_theme(master) -> None:
    rel = next(r for r in master.part.rels.values() if r.reltype.endswith("/theme"))
    part = rel.target_part
    root = etree.fromstring(part.blob)
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    root.set("name", "BLADE x Universiteit Leiden")
    scheme = root.find(f".//{a}clrScheme")
    scheme.set("name", "BLADE x Leiden")
    for name, value in COLORS.items():
        slot = scheme.find(a + name)
        for child in list(slot):
            slot.remove(child)
        etree.SubElement(slot, a + "srgbClr").set("val", value)
    root.find(f".//{a}majorFont/{a}latin").attrib.clear()
    root.find(f".//{a}majorFont/{a}latin").set("typeface", "Merriweather")
    root.find(f".//{a}minorFont/{a}latin").attrib.clear()
    root.find(f".//{a}minorFont/{a}latin").set("typeface", "Arial")
    part._blob = etree.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone=True
    )


def recolour(element) -> None:
    """Text: white titles and body, light blue subtitles, theme fonts."""
    for node in list(element.iter(qn("a:srgbClr"))):
        scheme = {"001158": "tx1", "0C2577": "tx1", "BCD2FF": "tx2"}.get(
            node.get("val")
        )
        if scheme:
            node.tag = qn("a:schemeClr")
            node.set("val", scheme)
    for rpr in element.iter(qn("a:defRPr"), qn("a:rPr")):
        for clr in rpr.iter(qn("a:schemeClr")):
            if clr.get("val") == "bg1":
                clr.set("val", "tx1")
    for latin in element.iter(qn("a:latin")):
        latin.attrib.clear()
        latin.set("typeface", "+mn-lt")


def background(part, slide_element, image: str) -> None:
    _, rid = part.get_or_add_image_part(str(ASSETS / image))
    csld = slide_element.find(qn("p:cSld"))
    old = csld.find(qn("p:bg"))
    if old is not None:
        csld.remove(old)
    csld.insert(
        0,
        parse_xml(
            f"<p:bg {nsdecls('p', 'a', 'r')}><p:bgPr><a:blipFill>"
            f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch>'
            f"</a:blipFill><a:effectLst/></p:bgPr></p:bg>"
        ),
    )


def set_size(shape, size, color=None, align=None, anchor=None) -> None:
    """Size, colour and alignment of a layout placeholder's first level."""
    body = shape._element.txBody
    style = body.find(qn("a:lstStyle"))
    lvl = style.find(qn("a:lvl1pPr"))
    if lvl is None:
        lvl = etree.SubElement(style, qn("a:lvl1pPr"))
    if align:
        lvl.set("algn", align)
    rpr = lvl.find(qn("a:defRPr"))
    if rpr is None:
        rpr = etree.SubElement(lvl, qn("a:defRPr"))
    rpr.set("sz", str(int(size * 100)))
    if color:
        for fill in rpr.findall(qn("a:solidFill")):
            rpr.remove(fill)
        rpr.insert(
            0,
            parse_xml(
                f"<a:solidFill {nsdecls('a')}><a:schemeClr val=\"{color}\"/></a:solidFill>"
            ),
        )
    if anchor:
        body.find(qn("a:bodyPr")).set("anchor", anchor)


def place(shape, x, y, w, h) -> None:
    shape.left, shape.top, shape.width, shape.height = map(Inches, (x, y, w, h))


def by_type(layout, *types):
    return [
        s
        for s in layout.placeholders
        if s.placeholder_format.type is not None
        and s.placeholder_format.type.name in types
    ]


def add_brand(master) -> None:
    """The leaf and BLADE at the bottom left of every content slide."""
    _, rid = master.part.get_or_add_image_part(str(ASSETS / "leaf.png"))
    emu = lambda v: int(v * 914400)  # noqa: E731
    tree = master.shapes._spTree
    tree.append(
        parse_xml(
            f"<p:pic {nsdecls('p', 'a', 'r')}><p:nvPicPr>"
            f'<p:cNvPr id="901" name="BLADE leaf" descr="BLADE logo"/>'
            f'<p:cNvPicPr/><p:nvPr userDrawn="1"/></p:nvPicPr><p:blipFill>'
            f'<a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch>'
            f"</p:blipFill><p:spPr><a:xfrm>"
            f'<a:off x="{emu(0.76)}" y="{emu(6.98)}"/>'
            f'<a:ext cx="{emu(0.17)}" cy="{emu(0.3)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
        )
    )
    tree.append(
        parse_xml(
            f"<p:sp {nsdecls('p', 'a')}><p:nvSpPr>"
            f'<p:cNvPr id="902" name="BLADE name"/><p:cNvSpPr txBox="1"/>'
            f'<p:nvPr userDrawn="1"/></p:nvSpPr><p:spPr><a:xfrm>'
            f'<a:off x="{emu(1.0)}" y="{emu(6.98)}"/>'
            f'<a:ext cx="{emu(4)}" cy="{emu(0.3)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>'
            f'<p:txBody><a:bodyPr lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"/>'
            f'<a:lstStyle/><a:p><a:r><a:rPr lang="en-GB" sz="1100" b="1">'
            f'<a:solidFill><a:schemeClr val="tx1"/></a:solidFill>'
            f'<a:latin typeface="+mn-lt"/></a:rPr><a:t>BLADE</a:t></a:r>'
            f'<a:r><a:rPr lang="en-GB" sz="1100"><a:solidFill>'
            f'<a:schemeClr val="accent6"/></a:solidFill><a:latin typeface="+mn-lt"/>'
            f"</a:rPr><a:t>  |  Universiteit Leiden</a:t></a:r></a:p></p:txBody></p:sp>"
        )
    )


def make(source: str) -> Presentation:
    prs = Presentation(source)
    ids = prs.slides._sldIdLst
    for sld in list(ids):  # drop the example slides
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    for ext in prs.part._element.findall(qn("p:extLst")):  # their sections
        for section in ext.findall(qn("p:ext")):
            if b"sectionLst" in etree.tostring(section):
                ext.remove(section)

    fonts = prs.part._element.find(qn("p:embeddedFontLst"))
    for font in list(fonts):  # only Merriweather is used
        if font.find(qn("p:font")).get("typeface") != "Merriweather":
            for face in list(font)[1:]:
                prs.part.drop_rel(face.get(qn("r:id")))
            fonts.remove(font)
    for rel in list(prs.part.package._rels.values()):
        if rel.reltype.endswith("/thumbnail"):  # shows the old design
            prs.part.package._rels.pop(rel.rId)

    for number, master in enumerate(prs.slide_masters):
        for layout in list(master.slide_layouts):
            if not any(layout.name.startswith(k) for k in KEEP):
                master.slide_layouts.remove(layout)
        restyle_theme(master)
        clr = master._element.find(qn("p:clrMap"))
        for key, value in (
            ("bg1", "dk1"),
            ("tx1", "lt1"),
            ("bg2", "dk2"),
            ("tx2", "lt2"),
        ):
            clr.set(key, value)
        recolour(master._element)
        for latin in master._element.find(
            f"{qn('p:txStyles')}/{qn('p:titleStyle')}"
        ).iter(qn("a:latin")):
            latin.set("typeface", "+mj-lt")
        background(
            master.part, master._element, ["bg-title.jpg", "bg-content.jpg"][number]
        )

        for layout in master.slide_layouts:
            recolour(layout._element)
            csld = layout._element.find(qn("p:cSld"))
            if csld.find(qn("p:bg")) is not None:
                csld.remove(csld.find(qn("p:bg")))
            for title in by_type(layout, "TITLE", "CENTER_TITLE"):
                for latin in title._element.iter(qn("a:latin")):
                    latin.set("typeface", "+mj-lt")
                if number == 1:
                    left, width = title.left, title.width
                    title.top, title.height = Inches(0.42), Inches(1.15)
                    title.left, title.width = left, width
                    narrow = width < Inches(7)
                    set_size(title, 24 if narrow else 28, "tx1", anchor="ctr")
                    title._element.txBody.find(qn("a:bodyPr")).set("lIns", "0")
            if number == 1:
                for body in by_type(layout, "BODY", "OBJECT"):
                    if "galerij" not in layout.name:
                        left, width = body.left, body.width
                        body.top, body.height = Inches(1.85), Inches(4.85)
                        body.left, body.width = left, width
                        set_size(body, 18, "tx1")

    title_layouts = {
        l.name.split(" |")[0]: l for l in prs.slide_masters[0].slide_layouts
    }

    # Deck title: wordmark at the top left, as in the video intro.
    layout = title_layouts["Geen afbeelding"]
    (title,), (sub,) = by_type(layout, "CENTER_TITLE"), by_type(layout, "SUBTITLE")
    place(title, 0.7, 0.55, 8, 1.35)
    title._element.txBody.find(qn("a:bodyPr")).set("lIns", "91440")
    set_size(title, 72, "tx1", "l")
    place(sub, 0.7, 1.95, 9.5, 0.45)
    set_size(sub, 22, "accent3", "l")

    # Section divider, from the "multiple logos" layout.
    layout = title_layouts["2_Meerdere logo's"]
    layout._element.find(qn("p:cSld")).set("name", "Sectie | Section")
    for pic in by_type(layout, "PICTURE"):
        pic._element.getparent().remove(pic._element)
    (title,), (sub,) = by_type(layout, "CENTER_TITLE"), by_type(layout, "SUBTITLE")
    place(title, 1.51, 1.75, 10.32, 1.7)
    set_size(title, 36, "tx1", "ctr", "b")
    for side in ("lIns", "rIns"):
        title._element.txBody.find(qn("a:bodyPr")).set(side, "0")
    place(sub, 1.51, 3.6, 10.32, 0.5)
    set_size(sub, 22, "accent3", "ctr")

    layout = title_layouts["Eindtitel"]
    (title,), (sub,) = by_type(layout, "CENTER_TITLE"), by_type(layout, "SUBTITLE")
    place(title, 1.51, 0.9, 10.32, 1.3)
    set_size(title, 44, "tx1", "ctr")
    place(sub, 1.51, 2.2, 10.32, 0.5)
    set_size(sub, 20, "accent3", "ctr")

    # Gallery: square tiles instead of portrait photos.
    layout = next(l for l in prs.slide_masters[1].slide_layouts if "galerij" in l.name)
    xs = [0.76 + k * 2.4 for k in range(5)]
    for x, pic in zip(xs, sorted(by_type(layout, "PICTURE"), key=lambda s: s.left)):
        place(pic, x, 1.95, 2.2, 2.2)
    for x, cap in zip(xs, sorted(by_type(layout, "BODY"), key=lambda s: s.left)):
        place(cap, x, 4.35, 2.2, 1.9)
        set_size(cap, 14, "tx1", "l", "t")
        frame = cap._element.txBody.find(qn("a:bodyPr"))
        for side in ("lIns", "tIns", "rIns", "bIns"):
            frame.set(side, "0")
        level = cap._element.txBody.find(f"{qn('a:lstStyle')}/{qn('a:lvl1pPr')}")
        level.set("marL", "0")
        level.set("indent", "0")
        for spacing in level.findall(qn("a:lnSpc")):
            level.remove(spacing)
        level.insert(
            0,
            parse_xml(f'<a:lnSpc {nsdecls("a")}><a:spcPct val="100000"/></a:lnSpc>'),
        )
    title = by_type(layout, "TITLE")[0]
    title.left, title.width = Inches(0.76), Inches(12.03)
    add_brand(prs.slide_masters[1])
    return prs


if __name__ == "__main__":
    out = HERE / "blade-leiden-template.pptx"
    make(sys.argv[1]).save(out)
    print("wrote", out)
