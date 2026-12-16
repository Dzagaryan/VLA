"""Build an editable .pptx from the per-slide layouts that pptx_extract.js measured in the rendered deck:
text boxes with styled runs, native tables, pictures, the three videos, filled boxes and rule lines,
speaker notes from each slide's <aside>.

usage: python3 make_pptx_native.py LAYOUT_DIR PROJECT_DIR ASSET_DIR OUT.pptx [FONT]
LAYOUT_DIR holds sNN_<id>.json, ASSET_DIR the images and videos named as the slides reference them.
"""
import html, json, os, re, struct, sys, zipfile
from xml.sax.saxutils import escape

import make_pptx as base

LAY, PROJ, ASSETS, OUT = sys.argv[1:5]
FONT = sys.argv[5] if len(sys.argv) > 5 else "Calibri"
W, H, PX = base.W, base.H, base.PX
R, NS, HDR = base.R, base.NS, base.HDR


def E(v):
    return int(round(v * PX))


def esc(t):
    return escape(t, {'"': "&quot;"})


def img_size(path):
    with open(path, "rb") as f:
        d = f.read(65536)
    if d[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", d[16:24])
    i = 2
    while i < len(d):
        if d[i] != 0xFF:
            i += 1; continue
        m = d[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", d[i + 5:i + 9]); return w, h
        i += 2 + struct.unpack(">H", d[i + 2:i + 4])[0]
    return None


def rpr(r):
    b = ' b="1"' if r.get("b") else ""
    it = ' i="1"' if r.get("i") else ""
    sup = ' baseline="30000"' if r.get("sup") else ""
    return (f'<a:rPr lang="en-US" sz="{int(round(r["s"] * 50))}"{b}{it}{sup} dirty="0"><a:solidFill><a:srgbClr val="{r["c"]}"/></a:solidFill>'
            f'<a:latin typeface="{FONT}"/><a:cs typeface="{FONT}"/></a:rPr>')


ALIGN = {"right": "r", "end": "r", "center": "ctr", "justify": "just"}


def paragraph(runs, align, lh, bullet=None, ind=0):
    ppr = f'<a:pPr algn="{ALIGN.get(align, "l")}"'
    if bullet:
        ppr += f' marL="{E(ind)}" indent="{-E(ind)}"'
    ppr += f'><a:lnSpc><a:spcPts val="{int(round(lh * 50))}"/></a:lnSpc>'
    if bullet == "dot":
        ppr += f'<a:buFont typeface="Arial"/><a:buChar char="•"/>'
    elif bullet == "num":
        ppr += '<a:buFont typeface="+mj-lt"/><a:buAutoNum type="arabicPeriod"/>'
    else:
        ppr += "<a:buNone/>"
    ppr += "</a:pPr>"
    body, last = "", next((x for x in runs if x.get("t")), None)
    for r in runs:
        if r.get("br"):
            body += f"<a:br>{rpr(last)}</a:br>" if last else ""
        elif r.get("t"):
            last = r
            body += f'<a:r>{rpr(r)}<a:t>{esc(r["t"])}</a:t></a:r>'
    end = next((x for x in reversed(runs) if x.get("t")), None)
    endp = f'<a:endParaRPr lang="en-US" sz="{int(round(end["s"] * 50))}"/>' if end else ""
    return f"<a:p>{ppr}{body}{endp}</a:p>"


class Slide:
    def __init__(self):
        self.shapes, self.rels, self.nid = [], [], 2

    def rid(self, typ, target):
        for i, t, g in self.rels:
            if t == typ and g == target:
                return i
        i = f"rId{len(self.rels) + 1}"
        self.rels.append((i, typ, target))
        return i

    def id(self):
        self.nid += 1
        return self.nid


def text_shape(sl, o):
    x, w = o["x"], o["w"]
    slack = w * 0.04 + 6
    if o.get("align") in ("right", "end"):
        x -= slack
    elif o.get("align") == "center":
        x -= slack / 2
    w += slack
    if o.get("bullet"):
        x -= o["ind"]; w += o["ind"]
    x = max(0, x); w = min(w, 1920 - x)
    i = sl.id()
    p = paragraph(o["runs"], o.get("align"), o["lh"], o.get("bullet"), o.get("ind", 0))
    name = "Footer" if o.get("footer") else f"Text {i}"
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="{name}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(o["y"])}"/><a:ext cx="{E(w)}" cy="{E(max(o["h"], 1))}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"><a:noAutofit/></a:bodyPr><a:lstStyle/>{p}</p:txBody></p:sp>')


def ln(w, c):
    if not w:
        return "<a:noFill/>"
    return f'<a:solidFill><a:srgbClr val="{c or "DDE1E6"}"/></a:solidFill>'


def table_shape(sl, o):
    rows = o["rows"]
    grid_row = max(rows, key=lambda r: sum(1 for _ in r["cells"]))
    cols = [c["w"] for c in grid_row["cells"]]
    starts = [c["x"] for c in grid_row["cells"]]
    xml = ""
    for r in rows:
        xml += f'<a:tr h="{E(r["h"])}">'
        for c in r["cells"]:
            k0 = min(range(len(starts)), key=lambda k: abs(starts[k] - c["x"]))
            span = 1
            while k0 + span < len(starts) and starts[k0 + span] < c["x"] + c["w"] - 2:
                span += 1
            p = paragraph(c["runs"], c["align"], c["lh"]) if c["runs"] else '<a:p><a:endParaRPr lang="en-US"/></a:p>'
            gs = f' gridSpan="{span}"' if span > 1 else ""
            anchor = "ctr" if c["valign"] == "middle" else "t"
            tcpr = (f'<a:tcPr marL="{E(c["pl"])}" marR="{E(c["pr"])}" marT="{E(c["pt"])}" marB="{E(c["pb"])}" anchor="{anchor}">'
                    f'<a:lnL w="0"><a:noFill/></a:lnL><a:lnR w="0"><a:noFill/></a:lnR>'
                    f'<a:lnT w="{E(c["bt"])}">{ln(c["bt"], c["btc"])}</a:lnT><a:lnB w="{E(c["bb"])}">{ln(c["bb"], c["bbc"])}</a:lnB><a:noFill/></a:tcPr>')
            xml += f'<a:tc{gs}><a:txBody><a:bodyPr/><a:lstStyle/>{p}</a:txBody>{tcpr}</a:tc>'
            xml += '<a:tc hMerge="1"><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></a:txBody><a:tcPr/></a:tc>' * (span - 1)
        missing = len(cols) - sum(1 for _ in r["cells"])
        xml += "</a:tr>"
    i = sl.id()
    grid = "".join(f'<a:gridCol w="{E(w)}"/>' for w in cols)
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="Table {i}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{E(o["x"])}" y="{E(o["y"])}"/><a:ext cx="{E(sum(cols))}" cy="{E(o["h"])}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{xml}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')


def fit(o, path):
    sz = img_size(path)
    if not sz or o.get("fit") not in ("contain", "fill", None) and o.get("fit") != "contain":
        return o["x"], o["y"], o["w"], o["h"]
    if o.get("fit") != "contain":
        return o["x"], o["y"], o["w"], o["h"]
    s = min(o["w"] / sz[0], o["h"] / sz[1])
    w, h = sz[0] * s, sz[1] * s
    return o["x"] + (o["w"] - w) / 2, o["y"] + (o["h"] - h) / 2, w, h


def main():
    order = json.load(open(f"{PROJ}/deck.json"))["order"]
    lays = {re.sub(r"^s\d+_|\.json$", "", f): f for f in os.listdir(LAY) if f.endswith(".json")}
    z = zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED)
    media, ct_extra, sld_ids = {}, [], []
    pres_rels = [("rId1", f"{R}/slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", f"{R}/notesMaster", "notesMasters/notesMaster1.xml"),
                 ("rId3", f"{R}/theme", "theme/theme1.xml"), ("rId4", f"{R}/presProps", "presProps.xml"),
                 ("rId5", f"{R}/viewProps", "viewProps.xml"), ("rId6", f"{R}/tableStyles", "tableStyles.xml")]

    def add_media(src):
        fn = os.path.basename(src.split("?")[0])
        if not os.path.splitext(fn)[1]:
            fn = next(f for f in os.listdir(ASSETS) if f.startswith(fn + "."))
        if fn not in media:
            media[fn] = f"m{len(media) + 1}{os.path.splitext(fn)[1].lower()}"
            z.write(f"{ASSETS}/{fn}", f"ppt/media/{media[fn]}")
        return media[fn], f"{ASSETS}/{fn}"

    for n, sid in enumerate(order, 1):
        items = json.load(open(f"{LAY}/{lays[sid]}"))
        sl = Slide()
        sl.rid(f"{R}/slideLayout", "../slideLayouts/slideLayout1.xml")
        vid_id = None
        for o in items:
            k = o["k"]
            if k == "text" and o["runs"]:
                sl.shapes.append(text_shape(sl, o))
            elif k == "table":
                sl.shapes.append(table_shape(sl, o))
            elif k == "rect":
                i = sl.id()
                geom = f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {min(50000, int(o["rad"] / max(1, min(o["w"], o["h"])) * 100000))}"/></a:avLst></a:prstGeom>' if o["rad"] > 1 else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
                fill = f'<a:solidFill><a:srgbClr val="{o["fill"]}"/></a:solidFill>' if o["fill"] else "<a:noFill/>"
                line = f'<a:ln w="{E(o["line"]["all"])}"><a:solidFill><a:srgbClr val="{o["line"]["c"] or "DDE1E6"}"/></a:solidFill></a:ln>' if o["line"] else "<a:ln><a:noFill/></a:ln>"
                sl.shapes.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="Box {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{E(o["x"])}" y="{E(o["y"])}"/><a:ext cx="{E(o["w"])}" cy="{E(o["h"])}"/></a:xfrm>{geom}{fill}{line}</p:spPr></p:sp>')
            elif k == "line":
                i = sl.id()
                x1, y1, x2, y2 = o["x1"], o["y1"], o["x2"], o["y2"]
                sl.shapes.append(f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{i}" name="Line {i}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr><a:xfrm><a:off x="{E(min(x1, x2))}" y="{E(min(y1, y2))}"/><a:ext cx="{E(abs(x2 - x1))}" cy="{E(abs(y2 - y1))}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom><a:ln w="{E(o["w"])}"><a:solidFill><a:srgbClr val="{o["c"]}"/></a:solidFill></a:ln></p:spPr></p:cxnSp>')
            elif k == "img":
                name, path = add_media(o["src"])
                x, y, w, h = fit(o, path)
                rimg = sl.rid(f"{R}/image", f"../media/{name}")
                i = sl.id()
                if o.get("video"):
                    vname, vpath = add_media(o["video"])
                    vs = None
                    rl = sl.rid(f"{R}/video", f"../media/{vname}")
                    rm = sl.rid("http://schemas.microsoft.com/office/2007/relationships/media", f"../media/{vname}")
                    sl.shapes.append(base.video(i, rimg, rl, rm, E(x), E(y), E(w), E(h)))
                    vid_id = i
                else:
                    sl.shapes.append(base.pic(i, f"Picture {i}", rimg, E(x), E(y), E(w), E(h), o.get("alt", "")))
        src = open(f"{PROJ}/slides/{sid}.html").read()
        aside = re.search(r"<aside>(.*?)</aside>", src, flags=re.S)
        note = html.unescape(re.sub(r"<[^>]+>", "", aside.group(1))).strip() if aside else ""
        rn = sl.rid(f"{R}/notesSlide", f"../notesSlides/notesSlide{n}.xml")
        tim = base.timing(vid_id) if vid_id else ""
        z.writestr(f"ppt/slides/slide{n}.xml", HDR + f'<p:sld {NS}><p:cSld><p:spTree>{base.SPTREE0}{"".join(sl.shapes)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>{tim}</p:sld>')
        z.writestr(f"ppt/slides/_rels/slide{n}.xml.rels", base.rels(sl.rels))
        z.writestr(f"ppt/notesSlides/notesSlide{n}.xml", base.notes_xml(note))
        z.writestr(f"ppt/notesSlides/_rels/notesSlide{n}.xml.rels", base.rels([("rId1", f"{R}/notesMaster", "../notesMasters/notesMaster1.xml"), ("rId2", f"{R}/slide", f"../slides/slide{n}.xml")]))
        ct_extra += [f'<Override PartName="/ppt/slides/slide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>',
                     f'<Override PartName="/ppt/notesSlides/notesSlide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>']
        pres_rels.append((f"rId{100 + n}", f"{R}/slide", f"slides/slide{n}.xml"))
        sld_ids.append(f'<p:sldId id="{255 + n}" r:id="rId{100 + n}"/>')

    exts = {os.path.splitext(v)[1] for v in media.values()}
    ctypes = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".mp4": "video/mp4", ".gif": "image/gif"}
    ct = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>', '<Default Extension="xml" ContentType="application/xml"/>']
    ct += [f'<Default Extension="{e[1:]}" ContentType="{ctypes[e]}"/>' for e in sorted(exts)]
    for part, typ in [("presentation.xml", "presentation.main"), ("slideMasters/slideMaster1.xml", "slideMaster"), ("slideLayouts/slideLayout1.xml", "slideLayout"),
                      ("notesMasters/notesMaster1.xml", "notesMaster"), ("presProps.xml", "presProps"), ("viewProps.xml", "viewProps"), ("tableStyles.xml", "tableStyles")]:
        ct.append(f'<Override PartName="/ppt/{part}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.{typ}+xml"/>')
    ct += ['<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
           '<Override PartName="/ppt/theme/theme2.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
           '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
           '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>']
    z.writestr("[Content_Types].xml", HDR + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + "".join(ct + ct_extra) + "</Types>")
    z.writestr("_rels/.rels", base.rels([("rId1", f"{R}/officeDocument", "ppt/presentation.xml"),
                                         ("rId2", "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"),
                                         ("rId3", f"{R}/extended-properties", "docProps/app.xml")]))
    z.writestr("docProps/core.xml", HDR + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Imitation learning on a robot arm</dc:title></cp:coreProperties>')
    z.writestr("docProps/app.xml", HDR + f'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office PowerPoint</Application><Slides>{len(order)}</Slides></Properties>')
    z.writestr("ppt/presentation.xml", HDR + f'<p:presentation {NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
               f'<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>'
               f'<p:sldSz cx="{W}" cy="{H}"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:lvl1pPr><a:defRPr sz="1800"><a:latin typeface="{FONT}"/></a:defRPr></a:lvl1pPr></p:defaultTextStyle></p:presentation>')
    z.writestr("ppt/_rels/presentation.xml.rels", base.rels(pres_rels))
    z.writestr("ppt/presProps.xml", HDR + f'<p:presentationPr {NS}/>')
    z.writestr("ppt/viewProps.xml", HDR + f'<p:viewPr {NS}><p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/></p:normalViewPr><p:gridSpacing cx="76200" cy="76200"/></p:viewPr>')
    z.writestr("ppt/tableStyles.xml", HDR + '<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>')
    z.writestr("ppt/slideMasters/slideMaster1.xml", base.MASTER)
    z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", base.rels([("rId1", f"{R}/slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", f"{R}/theme", "../theme/theme1.xml")]))
    z.writestr("ppt/slideLayouts/slideLayout1.xml", base.LAYOUT)
    z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", base.rels([("rId1", f"{R}/slideMaster", "../slideMasters/slideMaster1.xml")]))
    z.writestr("ppt/notesMasters/notesMaster1.xml", base.NOTESMASTER)
    z.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", base.rels([("rId1", f"{R}/theme", "../theme/theme2.xml")]))
    theme = base.THEME.replace('typeface="Arial"', f'typeface="{FONT}"')
    z.writestr("ppt/theme/theme1.xml", theme)
    z.writestr("ppt/theme/theme2.xml", theme)
    z.close()
    print(OUT, os.path.getsize(OUT) // 1024, "KB,", len(order), "slides")


if __name__ == "__main__":
    main()
