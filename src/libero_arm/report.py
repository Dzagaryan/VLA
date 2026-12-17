"""Build the Russian lab report from verified CSVs and frames of the recorded trajectories."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
from gallery_page import read, get, num, objects

W,H=620,855
DARK,GRAY,GREEN,CORAL,SOFT='#102637','#496675','#00715e','#af421d','#e9f4f2'
NAMES=['Рыба  /  D405','Рыба  /  D405 + D435','Три предмета  /  D405 + D435']
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10})
def txt(x,y,s,fs=10,col=DARK,b=False,align='left',**kwargs):
    return fig.text(x/W,1-y/H,s,ha=align,va='top',fontsize=fs,color=col,
                    fontweight='bold' if b else 'normal',linespacing=1.48,**kwargs)
def band(x,y,w,h,c=SOFT):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,color=c,linewidth=0,zorder=-2))
def line(y):
    fig.add_artist(Line2D([39/W,581/W],[1-y/H]*2,lw=.6,c='#c7d7dc'))
def box(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def photo(path,x,y,w):
    a=box(x,y,w,w*9/16)
    a.imshow(plt.imread(path),interpolation='lanczos')
    a.axis('off')
def new(i,tag,title):
    global fig
    fig=plt.figure(figsize=(W/72,H/72),dpi=120)
    band(0,0,W,7,GREEN)
    txt(39,30,'LIBERO    /    PiPER    /    OPENVLA-7B',9,GREEN,True)
    txt(581,30,tag,9,GRAY,True,'right')
    txt(38,59,title,24,DARK,True)
    line(806)
    txt(39,820,'Симуляция в MuJoCo     /     Перенос предмета на тарелку с крестом',8.4,GRAY)
    txt(581,820,f'0{i}   /   06',8.4,GREEN,True,'right')
def finish(pdf):
    fig.canvas.draw()
    for t in fig.texts:
        bounds=t.get_window_extent().transformed(fig.transFigure.inverted())
        assert bounds.x0>=.03 and bounds.x1<=.97 and bounds.y0>=0,t.get_text()
    pdf.savefig(fig,dpi=240)
    plt.close(fig)
def tab(y,headers,rows,cols,h=32,accent=1):
    band(39,y,542,26,DARK)
    for i,(x,lab) in enumerate(zip(cols,headers)):
        txt(x,y+8,lab,8.05,'#ffffff',True,'right' if i else 'left')
    for j,row in enumerate(rows):
        top=y+26+j*h
        if not j%2:band(39,top,542,h,'#f1f6f7')
        for k,(x,v) in enumerate(zip(cols,row)):
            txt(x,top+(h-11)/2,v,9.5,GREEN if k==accent else DARK,k==accent,'right' if k else 'left')
    line(top+h)
def fraction(r):
    return r['hits']+' / '+r['n']
def rate(r):
    return num(r['accuracy_pct']).removesuffix(',0')+' %'
def distances(y,mode):
    rows=[]
    for i,name in enumerate(NAMES,1):
        r=get(mode,i)
        rows.append([f'0{i}   '+name,fraction(r),rate(r),*[num(r[k]) for k in ('mean_distance_mm','median_distance_mm','min_distance_mm')]])
    tab(y,['Набор и камеры','Попадания','Точность','Среднее, мм','Медиана, мм','Мин., мм'],rows,[48,285,351,434,508,571])
def by_obj(y,mode):
    rows=[]
    for k,obj in objects.items():
        r=get(mode,3,k)
        rows.append([obj,fraction(r),rate(r),num(r['mean_distance_mm']),num(r['mae_x_mm']),num(r['mae_y_mm'])])
    tab(y,['Предмет','Попадания','Точность','Среднее, мм','MAE по X, мм','MAE по Y, мм'],rows,[48,205,279,377,475,571],h=27)
def main_page(pdf):
    new(1,'01    /    ОСНОВНОЙ ТЕСТ','Перенос на тарелку с крестом')
    band(39,106,542,73)
    txt(52,122,'0 / 150',28,GREEN,True)
    txt(200,121,'Ни в одной попытке рука не подняла предмет на 20 мм.\nБлижайшее конечное положение оказалось в 171,4 мм\nот центра тарелки при пороге 8,5 мм.',10,DARK)
    txt(39,199,'Дообученная OpenVLA с исходным выходом действий',13,DARK,True)
    txt(39,225,'Для каждого набора использовали его LoRA-адаптер. На каждом из 80 шагов модель\nполучала свежий кадр и инструкцию, затем задавала движение на 100 мс.',10,GRAY)
    distances(270,'trials')
    txt(39,414,'На каком расстоянии остановился предмет',13,DARK,True)
    txt(39,437,'Точка обозначает одну попытку. Ромб показывает среднее расстояние до центра тарелки.',9.4,GRAY)
    ax=box(101,470,469,90)
    for i in [1,2,3]:
        a=np.array([float(r['distance_mm']) for r in read('trials/episodes') if int(r['dataset'])==i])
        ax.scatter(a,(4-i)+np.random.default_rng(i).uniform(-.27,.27,len(a)),s=15,c='#2386ad',alpha=.6,linewidths=0)
        ax.scatter([a.mean()],[4-i],c=DARK,marker='D',s=50,zorder=3,edgecolors='white',linewidths=.8)
    ax.set(yticks=[3,2,1],yticklabels=['Набор 01','Набор 02','Набор 03'],ylim=(.42,3.55),
           xlim=(0,605),xticks=np.arange(0,601,100))
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d9e3ea',lw=.6)
    ax.axvline(8.5,color=CORAL,lw=1.4)
    ax.text(13,3.33,'Порог 8,5 мм',color=CORAL,fontsize=8)
    ax.tick_params(length=0,pad=6,colors=GRAY,labelsize=8.6)
    for spine in ax.spines.values():spine.set_visible(False)
    txt(39,596,'Набор 03   /   Предметы меняли местами',13,DARK,True)
    by_obj(626,'trials')
    txt(39,752,'В каждом эпизоде на столе были все три предмета. Запрашиваемый предмет ни разу\nне коснулся обоих пальцев одновременно. По этим попыткам нельзя судить о том,\nразличает ли модель названия предметов.',9.7,GRAY)
    finish(pdf)

def adapted_page(pdf):
    new(2,'02    /    ОТДЕЛЬНЫЙ ТЕСТ','OpenVLA с регрессией траектории')
    txt(39,108,'По признакам первого кадра и инструкции отдельная регрессия предсказывала сразу\n88 положений руки и раскрытий захвата. Её обучили на 300 синтетических примерах\nдля каждого адаптера. Веса OpenVLA и LoRA оставались неизменными.',10,GRAY)
    band(39,174,542,55,'#fff2e9')
    txt(51,185,'В этой серии стартовые позы и расстановки проще. Изменились и модель управления,\nи сцены. Разницу с основной серией нельзя приписать одной лишь регрессии.',9.7,CORAL,True)
    distances(251,'adapted')
    txt(39,398,'Набор 03   /   На свинку пришлось 10 из 14 попаданий',13,DARK,True)
    for i,r in enumerate([r for r in read('clips') if r['dataset']=='3' and r['result']=='Попадание']):
        x=39+i*184
        photo(Path(r['file']).with_suffix('.jpg'),x,431,174)
        txt(x,538,r['item']+'   ·   '+r['mm']+' мм',9.4,GREEN,True)
    by_obj(572,'adapted')
    txt(39,699,'Что можно заключить из роликов',12,DARK,True)
    txt(39,725,'В каждом из трёх примеров рука действительно подняла и отпустила предмет в симуляции.\nНо в наборе 03 цель всегда находилась в одной области стола, а два других предмета\nстояли в фиксированных местах. Этот тест не отделяет понимание инструкции от выбора\nпо положению. Проверка с заменой входного кадра приведена на следующей странице.',9.7,GRAY)
    finish(pdf)

def method_page(pdf):
    new(3,'03    /    МЕТОДИКА','Как проверяли перенос')
    txt(39,108,'Критерий попадания',13,DARK,True)
    txt(39,133,'За 100 % принят диаметр тарелки 170 мм. Через 0,7 с после последней команды измеряли\nрасстояние в плоскости стола между центром предмета и крестом. В таблицах показано\nсреднее этих расстояний. MAE по X и Y усредняет абсолютные ошибки по каждой оси.',9.8,GRAY)
    band(39,192,542,58)
    txt(51,202,'Ошибка < 5 %     ⇔     расстояние < 8,5 мм',12,GREEN,True)
    txt(51,225,'Для обеих серий по 150 попыток проверка отпускания и устойчивости сохранила все попадания.',9,DARK)
    txt(39,270,'Как устроена симуляция',13,DARK,True)
    txt(39,295,'В задаче LIBERO для PiPER применили геометрию руки из URDF, управление суставами\nи физические контакты MuJoCo. Камеры и трение приближённые, тарелка плоская,\nстолкновения предметов упрощены. Начальные углы для основной серии взяты из записей\nробота с небольшим шумом. Перенос в реальную установку требует отдельной проверки.',9.7,GRAY)
    txt(39,373,'Как получены траектории',13,DARK,True)
    txt(39,397,'Адаптеры по наборам — old-wrist (572), paired-both (263) и all-objects (282). Исходная\nмодель предсказывала шесть приращений углов и раскрытие захвата. Во второй серии\nрегрессия училась на движениях, рассчитанных обратной кинематикой. В тесте на вход\nподавали только изображение и текст. Все сохранённые действия повторили в симуляторе.',9.7,GRAY)
    txt(39,475,'Зависит ли регрессия от изображения',13,DARK,True)
    rows=[]
    for tag,label in [('adapted','Кадр текущей сцены'),('shuffled','Кадр другой сцены'),('mean','Средняя обучающая траектория')]:
        vals=[]
        for i in [1,2,3]:
            r=get('adapted',i) if tag=='adapted' else next(v for v in read('ablation') if v['dataset']==str(i) and v['mode']==tag)
            vals.append(fraction(r)+'  ·  '+num(r['mean_distance_mm']))
        rows.append([label]+vals)
    tab(501,['Режим','01  /  шт. и мм','02  /  шт. и мм','03  /  шт. и мм'],rows,[48,360,464,571],h=25,accent=-1)
    txt(39,617,'При подмене использовали прогноз для другого кадра с тем же предметом и стороной\nтарелки. Во всех трёх наборах среднее расстояние выросло. Это свидетельствует о роли\nизображения. Влияние текста в этой проверке не измеряли.',9.7,GRAY)
    txt(39,680,'Отбор видео',13,DARK,True)
    txt(39,704,'Для галереи проверили ещё по 120 сцен. По расстоянию прошли 9, 12 и 40 попыток,\nпосле проверки устойчивости осталось 9, 11 и 35. Два ролика из этих серий отмечены\nотдельно. Они не входят в показатели на страницах 1 и 2. Отбор иллюстраций даёт\nодинаковое число попаданий и промахов и не отражает частоту успеха.',9.7,GRAY)
    for x,label,url in [(39,'LIBERO  /  исходный код','Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01'),
                        (198,'PiPER  /  модель руки','agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc')]:
        txt(x,781,label+'  ↗',8.5,GREEN,True,url='https://github.com/'+url)
    finish(pdf)

def plates(pdf,ds):
    new(3+ds,'ПРИЛОЖЕНИЕ    /    НАБОР 0'+str(ds),NAMES[ds-1])
    txt(39,107,'OpenVLA с регрессией траектории в упрощённых сценах',12,GREEN,True)
    txt(39,134,'Верхний кадр каждой пары снят через 4,8 с после старта. Нижний кадр показывает итог.\nВ подписи указаны расстояние до центра и доля диаметра тарелки.',9.7,GRAY)
    for y,status,color in [(184,'Попадание',GREEN),(483,'Промах',CORAL)]:
        txt(39,y,'Попадания' if status=='Попадание' else 'Промахи',13,color,True)
        clips=[r for r in read('clips') if r['dataset']==str(ds) and r['mode']!='trials' and r['result']==status]
        for j,r in enumerate(clips):
            x=39+j*184
            photo(Path(r['file']).with_suffix('.jpg'),x,y+25,174)
            photo('endings/'+r['trial']+'.jpg',x,y+127,174)
            txt(x,y+233,r['item']+'   ·   '+r['mm']+' мм   ·   '+r['pct']+' %',9.15,color,True)
            txt(x,y+251,r['trial']+('   /   доп. серия' if r['mode']=='gallery' else ''),8.6,GRAY)
    txt(39,771,'Третий пример попадания взят из дополнительных 120 попыток. В первых 50 было два успеха.'
        if ds<3 else 'Все шесть примеров взяты из первых 50 попыток версии с регрессией.',9,GRAY)
    finish(pdf)

if __name__=='__main__':
    with PdfPages('report.pdf',metadata={'Title':'PiPER и OpenVLA. Перенос на тарелку с крестом'}) as pdf:
        main_page(pdf)
        adapted_page(pdf)
        method_page(pdf)
        for ds in range(1,4):plates(pdf,ds)
