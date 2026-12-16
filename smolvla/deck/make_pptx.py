"""Build a .pptx from the rendered deck: one full-slide picture per slide, the three videos embedded
on top of their stills, speaker notes from each slide's <aside>.

usage: python3 make_pptx.py SHOTS_DIR PROJECT_DIR VIDEO_DIR OUT.pptx
SHOTS_DIR holds sNN_<id>.png (1920x1080), PROJECT_DIR the deck's project/ (deck.json, slides/),
VIDEO_DIR the videos and stills named by their asset ids.
"""
import html, json, os, re, sys, zipfile
from xml.sax.saxutils import escape

W, H = 12192000, 6858000
PX = W // 1920  # 6350 EMU per px

# video slides: (slide id, still, video, x, y, w, h) in slide px; boxes measured in the rendered deck,
# then fitted to the clip's own aspect (object-fit: contain)
VIDEOS = {
    "data": ("b987f01b3d863bef0e6e7bd43971869a.jpg", "0f4adf44c8f19827bdc15750551a5da5.mp4", 100, 193, 1720, 444, 1600, 500),
    "camvideo": ("4763e77f6ac7d99f4a9e4c53a5dbff90.jpg", "0edbba704d3a21c63e4a5cc18360ba92.mp4", 100, 186, 1200, 600, 1600, 800),
    "cmdvideo": ("c6cc76d5ec95bf555e6b17cdd65a092d.jpg", "90add11589c4bf4d08e4670d185c0e1b.mp4", 100, 185, 1200, 600, 1600, 800),
}

NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
HDR = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def rels(items):
    body = "".join(f'<Relationship Id="{i}" Type="{t}" Target="{g}"/>' for i, t, g in items)
    return HDR + f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


THEME = HDR + f'''<a:theme {NS} name="Deck"><a:themeElements>
<a:clrScheme name="Deck"><a:dk1><a:srgbClr val="1B2430"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="4F5A68"/></a:dk2><a:lt2><a:srgbClr val="F5F7F9"/></a:lt2>
<a:accent1><a:srgbClr val="2B5C9E"/></a:accent1><a:accent2><a:srgbClr val="D9622B"/></a:accent2><a:accent3><a:srgbClr val="8A93A0"/></a:accent3><a:accent4><a:srgbClr val="5F6875"/></a:accent4><a:accent5><a:srgbClr val="2F6DB5"/></a:accent5><a:accent6><a:srgbClr val="B5452F"/></a:accent6>
<a:hlink><a:srgbClr val="2B5C9E"/></a:hlink><a:folHlink><a:srgbClr val="5F6875"/></a:folHlink></a:clrScheme>
<a:fontScheme name="Deck"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme>
<a:fmtScheme name="Deck"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>
<a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>
<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>
<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme>
</a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>'''

SPTREE0 = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
           '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')
CLRMAP = '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'

MASTER = HDR + f'''<p:sldMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{SPTREE0}</p:spTree></p:cSld>{CLRMAP}
<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle><a:lvl1pPr><a:defRPr sz="4000"/></a:lvl1pPr></p:titleStyle><p:bodyStyle><a:lvl1pPr><a:defRPr sz="2000"/></a:lvl1pPr></p:bodyStyle><p:otherStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:otherStyle></p:txStyles></p:sldMaster>'''
LAYOUT = HDR + f'<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{SPTREE0}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
NOTESMASTER = HDR + f'''<p:notesMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{SPTREE0}
<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="381000" y="685800"/><a:ext cx="6096000" cy="3429000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:sp>
<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="3"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" y="4343400"/><a:ext cx="5486400" cy="4114800"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>
</p:spTree></p:cSld>{CLRMAP}<p:notesStyle><a:lvl1pPr><a:defRPr sz="1200"/></a:lvl1pPr></p:notesStyle></p:notesMaster>'''


def pic(id_, name, rid, x, y, w, h, descr=""):
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{id_}" name="{name}" descr="{escape(descr, {chr(34): "&quot;"})}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


def video(id_, rid_poster, rid_link, rid_media, x, y, w, h):
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{id_}" name="Video {id_}"><a:hlinkClick r:id="" action="ppaction://media"/></p:cNvPr>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr><a:videoFile r:link="{rid_link}"/>'
            f'<p:extLst><p:ext uri="{{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}}"><p14:media xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" r:embed="{rid_media}"/></p:ext></p:extLst></p:nvPr></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid_poster}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


def timing(vid_id):
    # play the clip when the slide opens
    return (f'<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            f'<p:par><p:cTn id="2" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="4" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="5" dur="1" fill="hold"/><p:tgtEl><p:spTgt spid="{vid_id}"/></p:tgtEl></p:cBhvr></p:cmd>'
            f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
            f'<p:video><p:cMediaNode vol="80000"><p:cTn id="6" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{vid_id}"/></p:tgtEl></p:cMediaNode></p:video>'
            f'</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')


def notes_xml(text):
    paras = "".join(f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{escape(t)}</a:t></a:r></a:p>' for t in text.split("\n") if t.strip()) or '<a:p><a:endParaRPr lang="en-US"/></a:p>'
    return HDR + (f'<p:notes {NS}><p:cSld><p:spTree>{SPTREE0}'
                  '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
                  f'<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{paras}</p:txBody></p:sp>'
                  f'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>')


def main():
    SHOTS, PROJ, VID, OUT = sys.argv[1:5]
    order = json.load(open(f"{PROJ}/deck.json"))["order"]
    shots = {re.sub(r"^s\d+_|\.png$", "", f): f for f in os.listdir(SHOTS) if re.match(r"s\d+_.*\.png$", f)}
    z = zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED)
    ct = ['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
          '<Default Extension="xml" ContentType="application/xml"/>', '<Default Extension="png" ContentType="image/png"/>',
          '<Default Extension="jpg" ContentType="image/jpeg"/>', '<Default Extension="mp4" ContentType="video/mp4"/>',
          '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
          '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
          '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
          '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
          '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
          '<Override PartName="/ppt/theme/theme2.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
          '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
          '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
          '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
          '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
          '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>']
    sld_ids, pres_rels = [], [("rId1", f"{R}/slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", f"{R}/notesMaster", "notesMasters/notesMaster1.xml"),
                              ("rId3", f"{R}/theme", "theme/theme1.xml"), ("rId4", f"{R}/presProps", "presProps.xml"),
                              ("rId5", f"{R}/viewProps", "viewProps.xml"), ("rId6", f"{R}/tableStyles", "tableStyles.xml")]
    for n, sid in enumerate(order, 1):
        z.write(f"{SHOTS}/{shots[sid]}", f"ppt/media/slide{n}.png")
        src = open(f"{PROJ}/slides/{sid}.html").read()
        aside = re.search(r"<aside>(.*?)</aside>", src, flags=re.S)
        note = html.unescape(re.sub(r"<[^>]+>", "", aside.group(1))).strip() if aside else ""
        h2 = re.search(r"<h[12][^>]*>(.*?)</h[12]>", src, flags=re.S)
        title = html.unescape(re.sub(r"<[^>]+>", "", h2.group(1))).strip() if h2 else sid
        srels = [("rId1", f"{R}/slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", f"{R}/image", f"../media/slide{n}.png"),
                 ("rId3", f"{R}/notesSlide", f"../notesSlides/notesSlide{n}.xml")]
        shapes = pic(2, "Slide", "rId2", 0, 0, W, H, f"Slide {n}: {title}")
        tim = ""
        if sid in VIDEOS:
            still, vid, x, y, w, h, vw, vh = VIDEOS[sid]
            s = min(w / vw, h / vh); fw, fh = vw * s, vh * s; fx, fy = x + (w - fw) / 2, y + (h - fh) / 2
            z.write(f"{VID}/{still}", f"ppt/media/still{n}.jpg"); z.write(f"{VID}/{vid}", f"ppt/media/video{n}.mp4")
            srels += [("rId4", f"{R}/image", f"../media/still{n}.jpg"), ("rId5", f"{R}/video", f"../media/video{n}.mp4"),
                      ("rId6", "http://schemas.microsoft.com/office/2007/relationships/media", f"../media/video{n}.mp4")]
            shapes += video(3, "rId4", "rId5", "rId6", int(fx * PX), int(fy * PX), int(fw * PX), int(fh * PX))
            tim = timing(3)
        z.writestr(f"ppt/slides/slide{n}.xml", HDR + f'<p:sld {NS}><p:cSld><p:spTree>{SPTREE0}{shapes}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>{tim}</p:sld>')
        z.writestr(f"ppt/slides/_rels/slide{n}.xml.rels", rels(srels))
        z.writestr(f"ppt/notesSlides/notesSlide{n}.xml", notes_xml(note))
        z.writestr(f"ppt/notesSlides/_rels/notesSlide{n}.xml.rels", rels([("rId1", f"{R}/notesMaster", "../notesMasters/notesMaster1.xml"), ("rId2", f"{R}/slide", f"../slides/slide{n}.xml")]))
        ct += [f'<Override PartName="/ppt/slides/slide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>',
               f'<Override PartName="/ppt/notesSlides/notesSlide{n}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>']
        pres_rels.append((f"rId{100 + n}", f"{R}/slide", f"slides/slide{n}.xml"))
        sld_ids.append(f'<p:sldId id="{255 + n}" r:id="rId{100 + n}"/>')
    z.writestr("[Content_Types].xml", HDR + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + "".join(ct) + "</Types>")
    z.writestr("_rels/.rels", rels([("rId1", f"{R}/officeDocument", "ppt/presentation.xml"),
                                    ("rId2", "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"),
                                    ("rId3", f"{R}/extended-properties", "docProps/app.xml")]))
    z.writestr("docProps/core.xml", HDR + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Imitation learning on a robot arm</dc:title></cp:coreProperties>')
    z.writestr("docProps/app.xml", HDR + f'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office PowerPoint</Application><Slides>{len(order)}</Slides></Properties>')
    z.writestr("ppt/presentation.xml", HDR + f'<p:presentation {NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
               f'<p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>'
               f'<p:sldSz cx="{W}" cy="{H}"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:defaultTextStyle></p:presentation>')
    z.writestr("ppt/_rels/presentation.xml.rels", rels(pres_rels))
    z.writestr("ppt/presProps.xml", HDR + f'<p:presentationPr {NS}/>')
    z.writestr("ppt/viewProps.xml", HDR + f'<p:viewPr {NS}><p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/></p:normalViewPr><p:gridSpacing cx="76200" cy="76200"/></p:viewPr>')
    z.writestr("ppt/tableStyles.xml", HDR + '<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>')
    z.writestr("ppt/slideMasters/slideMaster1.xml", MASTER)
    z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels([("rId1", f"{R}/slideLayout", "../slideLayouts/slideLayout1.xml"), ("rId2", f"{R}/theme", "../theme/theme1.xml")]))
    z.writestr("ppt/slideLayouts/slideLayout1.xml", LAYOUT)
    z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels([("rId1", f"{R}/slideMaster", "../slideMasters/slideMaster1.xml")]))
    z.writestr("ppt/notesMasters/notesMaster1.xml", NOTESMASTER)
    z.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", rels([("rId1", f"{R}/theme", "../theme/theme2.xml")]))
    z.writestr("ppt/theme/theme1.xml", THEME)
    z.writestr("ppt/theme/theme2.xml", THEME)
    z.close()
    print(OUT, os.path.getsize(OUT) // 1024, "KB,", len(order), "slides")


if __name__ == "__main__":
    main()
