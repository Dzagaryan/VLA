"""Reproduce the report from the local analysis and unmodified camera samples."""
from assess import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib import rcParams
from PIL import Image
rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
ink='#132f46'; blue='#16677c'; teal='#077758'; rust='#b34028'; dim='#435b6c'; pale='#edf4f7'
ru=['Рыба','Свинка','Кукуруза','Пауза']
def text(x,y,s,size=11,c=ink,b=False,right=False):
    fig.text(x,y,s,ha='right' if right else 'left',va='center',color=c,fontsize=size,
             linespacing=1.5,weight='bold' if b else 'normal')
def read(path):
    with open(path,encoding='utf-8') as f:return list(csv.DictReader(f))
def page(n,title,desc):
    global fig
    fig=Figure(figsize=(12,8.5))
    text(.055,.949,'OPENVLA-7B     /     ВЫБОР ПРЕДМЕТА ПО ИНСТРУКЦИИ',10,blue,True)
    text(.945,.949,'Рыба    /    свинка    /    кукуруза',10,dim,right=True)
    text(.055,.875,title,21,ink,True)
    text(.055,.815,desc,10.6,dim)
    text(.055,.041,'Две камеры   /   горизонт 100 мс   /   офлайн-проверка по записям   /   15 декабря 2026',9,dim)
    text(.945,.041,f'{n}    /    4',9,dim,True,True)
def table(y,xs,header,rows,h=.043,size=10.4):
    for i,rec in enumerate([header,*rows]):
        if i%2==0:
            fig.add_artist(Rectangle((.055,y-h*.5),.89,h,transform=fig.transFigure,
                                     color=ink if i==0 else pale,zorder=-2))
        for j,(x,s) in enumerate(zip(xs,rec)):
            text(x,y,str(s),size-.5 if not i else size,'white' if not i else ink,i==0 or j==0,j!=0)
        y-=h
def num(x,d=2):
    return f'{float(x):.{d}f}'.replace('.',',').replace('-','−')
series=read('epochs.csv')
details=read('epoch-directions.csv')
def sel(group,epoch=1):
    row,=[r for r in series if r['group']==group and int(r['epoch'])==epoch]
    return row
def show_scene(i,x,caption):
    ax=fig.add_axes([x,.446,.43,.305])
    with Image.open(f'views/{i}_early_image_secondary.jpg') as im:ax.imshow(im)
    ax.set_axis_off()
    text(x,.407,caption,11,blue,True)
    s=[r for r in details if int(r['id'])==i and r['group']=='test_directed' and r['epoch']=='1']
    for j,r in enumerate(s[:3]+s[-1:]):
        name=['fish','pig','corn','Оператор'][j]
        dest=ru[(objects+['still']).index(r['closest'])]
        y=.353-.042*j
        text(x,y,name,10.4,ink,j==3)
        text(x+.178,y,dest,10.4,teal if j==3 else ink,True,True)
        text(x+.426,y,'ΔY = '+num(r['dy_mm'],1)+' мм',10.4,dim,False,True)

def examples(pdf):
    page(1,'Меняет ли модель цель вслед за инструкцией?',
         'В обеих записях оператор тянется к рыбе. Для каждого кадра меняли только название предмета в одной и той же команде.')
    show_scene(3,.055,'Рыба справа    /    16:38:39    /    +0,50 с')
    show_scene(5,.515,'Рыба слева    /    16:41:24    /    +0,63 с')
    text(.055,.135,'В таблицах указан предмет, ближайший по направлению к горизонтальному шагу руки. Положительное ΔY означает\nсдвиг вправо. В этих двух сценах модель первой эпохи меняет направление между кадрами, но внутри каждого кадра\nвсе три инструкции указывают на один предмет. Оба примера взяты из тестовой выборки.',10.4,dim)
    pdf.savefig(fig)
def scores(pdf):
    page(2,'Девять тестовых сцен и три названия в каждой',
         'Основной результат получен на первом доступном кадре каждого эпизода с весами после первой эпохи, шаг 282.')
    text(.055,.749,'pick up the  [ fish / pig / corn / object ]  from the table and place it on the plate marked with a cross',11,teal,True)
    text(.055,.687,'Для каждой инструкции выбирали предмет, направление к которому ближе всего к прогнозу на 100 мс. Горизонтальный\nшаг меньше 1 мм считали паузой. Нейтральное слово object проверяли отдельно, оно не входит в 27 попыток.',10.3)
    lines=[]
    for i in range(9):
        rr=[r for r in details if int(r['id'])==i and r['epoch']=='1' and r['group']=='test']
        names=[ru[(objects+['still']).index(r['closest'])] for r in rr]
        lines.append([idx[i]['session'][-6:],ru[labels[i]],*names[:3],names[4]])
    table(.606,[.068,.295,.451,.613,.759,.93],
          ['Запись','Цель в записи','fish','pig','corn','Шаг оператора'],lines,.037,10)
    text(.055,.211,'Пять совпадений при ожидаемых 5,33 со случайной перестановкой названий',12,blue,True)
    text(.055,.133,'В 11 из 27 случаев модель предсказала сдвиг меньше 1 мм в плоскости стола. Среди оставшихся 16 шагов совпали 5\n(31,3%). Даже у оператора по первому шагу видна правильная цель лишь в 3 из 9 сцен. Ранний шаг может вести в общую\nзону предметов, поэтому по нему нельзя измерить успешность захвата.',10.2,dim)
    pdf.savefig(fig)

def epochs(pdf):
    page(3,'Проверка по эпохам и на кадрах с явным движением',
         'Для каждой сцены перебирались все шесть перестановок трёх названий. Паузы оставались в числе попыток.')
    def result(r,label):
        return [label,r['scenes'],r['hits']+' / '+r['attempts'],r['abstained'],
                num(r['permutation_expected']),num(r['p_one_sided'],3)]
    lines=[result(sel('test',e),f'Эпоха {e}  ·  шаг {282*e}') for e in (1,2,3)]
    lines+=[result(sel('test_directed',e),f'Явное движение  ·  {e}') for e in (1,2,3)]
    table(.748,[.068,.392,.527,.632,.799,.93],
          ['Модель / выборка','Сцены','Попадания','Паузы','При перестановке','p'],lines)
    text(.055,.432,'p — вероятность получить не меньше совпадений при случайной перестановке слов внутри сцены. На третьей эпохе\nв каждой из шести сцен все три слова дали одну и ту же цель по направлению. Перестановка всегда даёт 6 из 18.',10.25,blue,True)
    text(.055,.353,'Как отбирались кадры с явным движением',12.5,blue,True)
    text(.055,.282,'Для дополнительной проверки взяли по одному раннему кадру из шести сцен. За следующие 100 мс оператор прошёл\nв плоскости стола хотя бы 5 мм, и направление лучше всего совпало с записанной целью. Использован первый такой\nкадр среди проверенных. На каждую цель приходится две сцены. Эти кадры включают уже начатое движение.',10.3)
    text(.055,.199,'Одна и та же команда поворота основания',12.5,blue,True)
    freq=[sel('test',e)['test_j1_below_1mrad'] for e in (1,2,3)]
    text(.055,.13,f'На 23 ранних тестовых кадрах после первой эпохи все 69 прогнозов J1 равны +0,123 мрад. Это центр интервала,\nв который попадает нулевое движение. У оператора в 11 из 23 кадров модуль поворота превышал 10 мрад. Прогнозов\nс модулем меньше 1 мрад по эпохам было {freq[0]}, {freq[1]} и {freq[2]} из 69. Другие суставы тоже влияют на направление.',10.25,dim)
    pdf.savefig(fig)

def transfer(pdf):
    page(4,'Что меняется при обучении на двух объектах',
         'Для каждой записи взяты веса, при дообучении которых целевой предмет этой демонстрации был исключён.')
    data=read('holdout-summary.csv')
    rows=[]
    for group,lab in [('test','Тест, первые кадры'),('test_directed','Явное движение'),('all','Все пригодные записи')]:
        r,=[s for s in data if s['group']==group and float(s['threshold_mm'])==1]
        rows.append([lab,r['scenes'],r['hits']+' / '+r['attempts'],r['abstained'],num(r['permutation_expected']),num(r['p_one_sided'],3)])
    table(.75,[.068,.39,.526,.637,.806,.931],['Выборка','Сцены','Попадания','Паузы','При перестановке','p'],rows)
    text(.055,.544,'На 77 сценах по исходной команде направление совпало с целью 30 раз. С нейтральным object получилось 31 совпадение.\nИз трёх названий в каждой сцене только одно было исключено из дообучения. Результат 58 из 231 относится ко всем\nтрём словам. Выборки пересекаются. Значения p не учитывают множественные проверки.',10.25,dim)
    text(.055,.456,'Геометрия и границы точности',12.5,blue,True)
    text(.055,.378,'Первый доступный кадр использовали, если высота руки до этого не опускалась ниже 280 мм. Взяты 77 из 89 записей.\nНа этапе проверки нескольких кадров дополнительно взяты до трёх наблюдений из первой секунды до того же порога.\nМодель получала только изображения и текст. Суставы и координаты робота использовались для оценки ответа.',10.25)
    text(.055,.266,'Центры предметов размечены вручную на боковой камере. Переход на плоскость стола оценён по 60 обучающим\nзаписям. Медианное расхождение с положением руки при первом опускании на тесте равно 36 мм. При смещении\nкаждой цели на 40 мм в случайную сторону в 95% из 4 000 повторов получилось от 4 до 6 попаданий из 27 на шаге 282.',10.25,dim)
    text(.055,.147,'Переход от углов к XY оценён по обучающей телеметрии. Медианная ошибка воспроизведения смещения на первых\nдевяти тестовых кадрах составила 0,09 мм. Порог паузы 0,5 или 2 мм дал те же 5 попаданий. По одному шагу нельзя\nустановить, какой предмет робот в итоге взял бы. Для этого нужны полные траектории для каждой инструкции.',10.25,dim)
    pdf.savefig(fig)

with PdfPages('grounding.pdf',metadata={'Title':'OpenVLA. Выбор предмета по текстовой инструкции'}) as pdf:
    examples(pdf)
    scores(pdf)
    epochs(pdf)
    transfer(pdf)
