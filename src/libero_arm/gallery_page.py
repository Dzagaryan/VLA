"""Assemble the portable gallery from audited trials and encoded movies."""
import csv,hashlib
from pathlib import Path
def read(name):
    with open(name+'.csv',encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def write(name,rows):
    with open(name+'.csv','w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def num(x):return ('%.1f'%float(x)).replace('.',',')
def get(mode,i,obj='all'):
    return next(r for r in read(mode+'/summary') if r['dataset']==str(i) and r['object']==obj)
objects={'fish':'Рыба','pig':'Свинка','corn':'Кукуруза'}
def assemble():
    audit=read('video_audit')
    for video in audit:
        assert hashlib.sha256(Path(video['file']).read_bytes()).hexdigest()==video['sha256']
    allrows=[r for mode in ('trials','adapted','gallery') for r in read(mode+'/episodes')]
    items=[]
    for r in allrows:
        key=r['trial']
        file='movies/'+key+'.mp4'
        if not Path(file).is_file():continue
        row=dict(dataset=int(r['dataset']),trial=key,mode=r['mode'],item=objects[r['object']],
             result='Попадание' if r['success']=='True' else 'Промах',mm=num(r['distance_mm']),
             pct=num(r['error_pct']),file=file)
        assert any(rec['file']==file for rec in audit)
        assert (float(r['error_pct'])<5)==(r['success']=='True')
        items.append(row)
    assert len(items)==27
    for ds in (1,2,3):
        for result in ('Попадание','Промах','Исходная'):
            block=[v for v in items if v['dataset']==ds and ('Исходная' if v['mode']=='trials' else v['result'])==result]
            assert len(block)==3 and (ds!=3 or len({v['item'] for v in block})==3)
    items.sort(key=lambda v:(v['dataset'],v['mode']=='trials',v['result']=='Промах',list(objects.values()).index(v['item']),v['trial']))
    write('clips',items)
    sections=[]
    for ds,title in enumerate(['Рыба · камера на захвате','Рыба · две камеры','Три предмета · две камеры'],1):
        block=[v for v in items if v['dataset']==ds]
        raw=get('trials',ds);reg=get('adapted',ds)
        h=f'<section id="d{ds}"><small>НАБОР  0{ds}</small><h2>{title}</h2><p>Исходная OpenVLA — {raw["hits"]}/50, среднее расстояние {num(raw["mean_distance_mm"])} мм. С регрессией в упрощённых сценах — {reg["hits"]}/50, {num(reg["mean_distance_mm"])} мм.</p>'
        for k,title2 in enumerate(['Попадания с регрессией','Промахи с регрессией','Исходная OpenVLA · промахи']):
            h+=f'<h3>{title2}</h3><div class="grid">'
            for v in block[3*k:3*k+3]:
                f=v['file'];extra=' · доп. серия' if v['mode']=='gallery' else ''
                h+=f"""<article><video controls playsinline preload="none" poster="{f[:-4]}.jpg" src="{f}" aria-label="{v['item']} {v['trial']}"></video>
                <div><strong>{v['item']}</strong><em class="c{k}">{v['mm']} мм · {v['pct']}%</em></div>
                <div><code>{v['trial']}{extra}</code><a href="{f}" download>MP4 ↓</a></div></article>"""
            h+='</div>'
        sections.append(h+'</section>')
    page="""<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiPER · Перенос на тарелку</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#122b3b;background:#f4f7f8;font:16px/1.5 "Segoe UI",Arial,sans-serif}
header{background:#102333;color:#f5fbff;padding:42px 0 34px}main,header>div{width:min(94%,1370px);margin:auto}
small{font-size:13px;font-weight:700;letter-spacing:2px;color:#08795f}header small{color:#71dfbd}
h1,h2,h3,p{margin:0}h1{font-size:clamp(34px,4vw,55px);letter-spacing:-.04em;margin:8px 0 12px;line-height:1.15}
header p{max-width:895px;color:#d0dee7;font-size:17px}
nav{display:flex;flex-wrap:wrap;gap:12px;margin:26px 0 0}a{color:#07567d;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}
nav a{border:1px solid #608093;border-radius:8px;padding:8px 15px;color:#fff;font-size:15px}nav a:first-child{color:#103044;background:#71dfbd;border-color:#71dfbd}
section{padding:34px 0 45px;border-bottom:1px solid #c5d5dc}h2{font-size:30px;letter-spacing:-.025em}section p,footer{color:#405e6c}
h3{margin:26px 0 12px;font-size:18px}article{border-radius:11px;overflow:hidden;background:white;box-shadow:0 2px 6px #19344a12}
video{display:block;width:100%;aspect-ratio:16/9;background:#102333}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
article>div{padding:11px 15px 3px;display:flex;align-items:center;justify-content:space-between;gap:5px}
article>div:last-child{padding:2px 15px 15px;color:#4b6677;font-size:14px}
em{font-style:normal;color:#a23c18;font-weight:600}em.c0{color:#067257}code{font:14px "Segoe UI",sans-serif}footer{padding:25px 0 60px}
@media(max-width:850px){.grid{grid-template-columns:1fr}header{padding-top:25px}main,header>div{width:91%}h2{font-size:24px}article>div{flex-wrap:wrap}}
</style>
<header><div><small>LIBERO &nbsp; / &nbsp; PiPER &nbsp; / &nbsp; OPENVLA-7B</small>
<h1>Перенос на тарелку с крестом</h1>
<p>У исходных адаптеров 0 попаданий в 150 попытках. Успешные переносы показаны для версии с дополнительной регрессией траектории, обученной в симуляции. Она работает в более узком диапазоне расстановок. Два ролика с пометкой «доп. серия» взяты за пределами первых 50 попыток.</p>
<nav><a href="highlights.mp4">▶ Обзор · 1 мин 06 с</a><a href="report.pdf">Отчёт PDF</a><a href="#d1">Набор 01</a><a href="#d2">Набор 02</a><a href="#d3">Набор 03</a><a href="clips.csv">Список видео</a></nav></div></header>
<main><section style="padding:21px 0"><p><b>Критерий попадания</b> — предмет отпущен и остановился на тарелке, а его центр ближе чем на 8,5 мм к кресту. Это 5% диаметра тарелки. Синяя линия показывает захват, оранжевая — предмет. Каждое видео воспроизводит положения из физической симуляции.</p></section>""" + ''.join(sections)+"""
<footer>По 50 попыток на набор &nbsp; · &nbsp; <a href="trials/episodes.csv">Исходная модель</a> &nbsp; · &nbsp; <a href="adapted/episodes.csv">С регрессией</a> &nbsp; · &nbsp; <a href="gallery/episodes.csv">Дополнительный отбор</a></footer>
</main><script>document.addEventListener('play',e=>document.querySelectorAll('video').forEach(v=>{if(v!==e.target)v.pause()}),true)</script></html>"""
    Path('index.html').write_text(page,encoding='utf-8')
    return items

if __name__=='__main__':assemble()
