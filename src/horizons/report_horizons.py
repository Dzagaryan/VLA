"""Render the verified offline study. Run in results/study_20261214/horizons."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from score import read
matplotlib.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,
  'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
ink='#102a41'
muted='#465e71'
blue='#2153ae'
green='#007567'
red='#ac451f'
pale='#edf4f8'
W,H=620,840
def fmt(x,n=2):
    return f'{float(x):.{n}f}'.replace('.',',').replace('-','−')
def row(path,**kw):
    r,=[r for r in read(path+'.csv') if all(r[k]==str(v) for k,v in kw.items())]
    return r
def met(model,h=500,p='',a='joints_mrad'):
    return row(p+'metrics',model=model,horizon=h,axis=a)
def comp(base,model,p='',h=500,cluster=False):
    return row(p+('clustered' if cluster else 'contrasts'),model=model,reference=base,horizon=h,axis='joints_mrad')
def gain(r,n=1):
    return fmt(r['gain_pct'],n)+'%'
def ci(r,n=1):
    return '['+fmt(r['pct_ci_low'],n)+' … '+fmt(r['pct_ci_high'],n)+']'
def text(x,y,s,size=10,c=ink,b=False,align='left'):
    return fig.text(x/W,1-y/H,s,fontsize=size,color=c,fontweight='bold' if b else 'normal',
                    va='top',ha=align,linespacing=1.44)
def rect(x,y,w,h,c):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,facecolor=c,edgecolor='none',zorder=-1))
def page(n,tag,title,sub):
    global fig
    fig=plt.figure(figsize=(W/72,H/72),dpi=110)
    rect(0,0,W,7,green)
    text(36,28,'OPENVLA   /   РЕАЛЬНАЯ РУКА     •     '+tag,8.5,green,True)
    text(584,28,'15 ДЕКАБРЯ 2026',8.5,muted,False,'right')
    text(36,51,title,20,ink,True)
    text(36,88,sub,10.5,muted)
    rect(36,796,548,1,'#cbdbe2')
    text(36,807,'Офлайн-оценка   /   две камеры   /   рыба, свинка, кукуруза',8,muted)
    text(584,807,f'{n}   /   4',8,muted,True,'right')
def finish(pdf):
    fig.canvas.draw()
    for t in fig.texts:
        box=t.get_window_extent().transformed(fig.transFigure.inverted())
        assert box.x0>0.02 and box.x1<.98 and box.y0>.01, t.get_text()
    pdf.savefig(fig)
    plt.close(fig)
def table(y,xs,header,rows,marked=(),dy=24,size=10):
    for j,cells in enumerate([header]+rows):
        hi=j-1 in marked
        color='white' if j==0 else green if hi else ink
        rect(36,y+dy*j,548,dy,ink if j==0 else '#e0f3ef' if hi else pale if j%2 else 'white')
        for k,(x,z) in enumerate(zip(xs,cells)):
            text(x,y+dy*j+(dy-size)/2-0.7,z,size-0.6 if not j else size,color,hi or j==0,'right' if k else 'left')
def box(y,h,title,body):
    rect(36,y,548,h,'#edf6f5')
    rect(36,y,3,h,green)
    text(49,y+11,title,10.5,green,True)
    text(49,y+31,body,9.5)
def heading(y,s):
    text(36,y,s,12,ink,True)
def chart(x,y,w,h):
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.tick_params(length=0,labelsize=9,colors=muted,pad=6)
    return ax


def overview(pdf):
    page(1,'ГОРИЗОНТ ПРОГНОЗА','На 500 мс ошибка ниже медианы на 17,5%',
         'Для 5 765 кадров из 89 записей оценили приращения шести суставов. Каждую запись\nпроверили один раз вне обучения. Меньшая средняя абсолютная ошибка (MAE) лучше.')
    heading(143,'Ошибка движения по суставам, мрад')
    models=[('Медиана действий обучения','median'),('Нет движения','still'),('Постоянная скорость','velocity'),
        ('Телеметрия руки','state'),('Зрение без языка','vision'),('OpenVLA','vla'),
        ('Зрение + телеметрия','vision_state'),('OpenVLA + телеметрия','vla_state')]
    table(168,[46,364,469,571],['Прогноз','100 мс','300 мс','500 мс'],
        [[label]+[fmt(met(k,h)['episode_mae']) for h in (100,300,500)] for label,k in models],(5,7),23)
    text(36,386,'OpenVLA на стр. 1–3 — замороженная модель 7B с обученной непрерывной регрессией.\nШтатный декодер с адаптером LoRA оценён отдельно на стр. 4.',9.3,muted)
    heading(433,'Снижение ошибки OpenVLA к медиане, %')
    ax=chart(111,463,417,101)
    ax.set_xlim(0,22)
    ax.set_ylim(-.5,2.5)
    ax.set_yticks([2,1,0],['100 мс','300 мс','500 мс'])
    ax.set_xticks([0,5,10,15,20])
    ax.grid(axis='x',color='#d9e3eb')
    ax.set_axisbelow(True)
    for i,h in enumerate((100,300,500)):
        r=comp('median','vla',h=h)
        value,lo,hi=[float(r[k]) for k in ('gain_pct','pct_ci_low','pct_ci_high')]
        ax.plot([lo,hi],[2-i]*2,color=green,lw=3)
        ax.scatter(value,2-i,color=green,s=47,zorder=3)
        ax.text(hi+.6,2-i,gain(r),va='center',color=green,fontsize=9.6,fontweight='bold')
    text(36,599,'95% интервалы парного бутстрэпа по эпизодам внутри каждого предмета. На 500 мс выигрыш\nравен 17,48% [15,07 … 19,86]. Прирост от 100 до 500 мс — 7,77 п. п. [6,67 … 8,92].',9.3,muted)
    box(646,80,'Сильный ориентир зависит от горизонта',
        'На 100 мс точнее продолжить последнюю скорость. На 500 мс OpenVLA без телеметрии\nуступает этому прогнозу. Добавление признаков OpenVLA к телеметрии снижает ошибку\nс 44,52 до 40,15 мрад. Улучшение наблюдается в 81 из 89 эпизодов.')
    text(36,741,'Горизонт здесь задаёт время до целевого состояния. Модель выдаёт одно приращение.\nПланирование нескольких шагов и успешность захвата на роботе не измерялись.',9.5,muted)
    finish(pdf)


def generalization(pdf):
    page(2,'ПЕРЕНОС','Обучение на двух целях, тест на третьей',
        'Из обучения по очереди исключали все демонстрации для одной цели. Сам предмет\nмог оставаться в поле зрения как отвлекающий. Горизонт во всех строках — 500 мс.')
    heading(144,'Ошибка движения для каждой исключённой цели, мрад')
    rows=[]
    for field,label,n in [('fish','Рыба',29),('pig','Свинка',29),('corn','Кукуруза',31),('episode_mae','Все',89)]:
        rows.append([label,str(n)]+[fmt(met(k,p='transfer/')[field]) for k in ('median','vla','state','vision_state','vla_state')])
    table(169,[46,158,236,300,382,480,573],['Цель','Записей','Медиана','VLA','Рука','Зрение + рука','VLA + рука'],rows,(3,),25,9.3)
    text(36,308,'«Рука» включает углы, положение захвата и изменение углов за прошедшие 100 мс.\nМодель зрения использует визуальный блок OpenVLA без языковых слоёв.',9.6,muted)
    heading(358,'Что добавляет OpenVLA к телеметрии')
    text(36,384,'Снижение MAE против указанного ориентира, %. Интервалы учитывают группы похожих сцен.',9.2,muted)
    rows=[]
    for p,label in [('', 'Новые записи'),('transfer/','Новая цель'),('layouts/','Новая расстановка')]:
        cells=[label]
        for base in ('state','vision_state','generic_state'):
            c=comp(base,'vla_state',p,cluster=True)
            cells.append(gain(c)+'  '+ci(c))
        rows.append(cells)
    table(408,[46,286,427,574],['Проверка','Рука','Зрение + рука','«object» + рука'],rows,(),28,8.9)
    text(36,535,'В режиме «object» одна и та же нейтральная инструкция используется и при обучении,\nи при проверке. Для новой цели выигрыш к зрению с телеметрией составил 2,48%,\nно преимущество правильного названия над нейтральным пока не установлено.',9.7)
    box(600,82,'Как исключали похожие сцены',
        'По ручной разметке на кадрах 338 × 175 объединили сцены, где каждый из трёх центров\nсместился не более чем на 20 пикселей. Связанные цепочки вошли в одну группу. Все\n21 группу распределили по пяти частям, сохранив каждую группу целиком.')
    text(36,703,'При прогнозе поправки к скорости на новых записях получено 39,84 мрад для VLA с рукой\nи 39,60 для зрения с рукой. По раскрытию захвата сохранение текущего положения точнее\nобоих вариантов на 500 мс — 8 112 против 9 021 и 8 949 единиц датчика соответственно.\nСравнения на этой странице исследовательские. Всего проверены три названия.',9.25,muted)
    finish(pdf)

def language(pdf):
    page(3,'ТЕКСТОВАЯ ИНСТРУКЦИЯ','Меняет ли название выбор цели?',
        'Изображения с двух камер и состояние руки оставляли неизменными. В английской\nинструкции меняли только одно слово — fish, pig, corn или нейтральное object.')
    heading(141,'1    Влияет ли слово на ошибку движения?')
    text(36,168,'На 500 мс с правильным названием у OpenVLA с телеметрией MAE равна 40,15 мрад.\nС двумя неверными названиями средняя ошибка выросла до 41,12 мрад. Это показывает\nчувствительность к слову. Для другой команды в записи нет эталонной траектории.',9.8)
    heading(242,'2    Движется ли рука к названному предмету?')
    text(36,268,'Для каждой из 76 сцен взяли первый пригодный кадр до опускания руки и проверили три\nкоманды. Цель определяли по ближайшему углу в плоскости стола. Горизонт — 500 мс.',9.7)
    rows=[]
    for group,label in [('oof','Новые записи'),('transfer','Новая цель'),('layouts','Новая расстановка')]:
        r=row('directional',ms=500,group=group,model='vla_state')
        rows.append([label,r['hits']+' / '+r['attempts'],fmt(r['permutation_expected'],0),
                     r['same_moving']+' / 76',fmt(r['p_one_sided'],3)])
    table(314,[46,268,377,492,572],['VLA + рука','Попаданий','Ожидается','Одна цель¹','p'],rows,(),24,9.5)
    text(36,421,'¹ Во всех трёх прогнозах ближайший предмет одинаков. p получено перестановкой слов\nвнутри сцены. Паузы до 1 мм не считаются попаданием. Калибровка XY приближённая.\nДаже оператор в основной проверке двигался к записанной цели только в 57 из 76 сцен.',9.1,muted)
    heading(487,'3    Можно ли восстановить положение по признакам?')
    text(36,513,'По 77 первым кадрам обучили классификатор определять позицию предмета — слева,\nпосередине или справа. Тестовые группы расстановок целиком исключали из обучения.',9.6)
    labels=['Только изображение','Только название','Зрение + номер цели','Признаки OpenVLA']
    ax=chart(190,567,339,110)
    for j,key in enumerate(['vision','noun','vision_id','vla']):
        r=row('probe',gap_px=1,model=key)
        value=float(r['accuracy_pct'])
        ax.barh(3-j,value,color=green if j==3 else '#88a7be',height=.57)
        ax.text(value+1,3-j,fmt(value,1)+'%',va='center',color=ink,fontsize=9.6,fontweight='bold')
    ax.set_yticks(range(4),labels[::-1])
    ax.set_xlim(0,53)
    ax.set_xticks([])
    ax.axvline(100/3,color=ink,ls='--',linewidth=1.1)
    box(700,78,'Случайный уровень — 33,3% (пунктир)',
        'Признаки OpenVLA дали 104 попадания из 231. Разница с одним названием составляет\n7,8 п. п. с широким интервалом [−3,3 … 22,2]. Устойчивый выбор предмета по тексту\nв прогнозе движения подтвердить не удалось.')
    finish(pdf)


def decoder(pdf):
    page(4,'ШТАТНАЯ OPENVLA','Отдельная проверка адаптера LoRA',
        'Сравнили первые эпохи на 463 одинаковых кадрах девяти тестовых записей. Этот тест\nуже использовали в ранних экспериментах. Он не является новой независимой выборкой.')
    heading(143,'Штатный токенный декодер, MAE в мрад')
    def native(h,k='median',axis='joints_mrad'):
        return row('native_comparison',horizon=h,axis=axis,reference=k)
    def value(h,k='median'):
        return float(native(h,k)['reference_mae'])
    rows=[]
    for h in (100,500):
        r=native(h)
        rows.append([str(h)+' мс',fmt(value(h)),fmt(value(h,'velocity')),fmt(r['model_mae']),gain(r),ci(r)])
    table(169,[46,193,275,367,456,574],['Горизонт','Медиана','Скорость','OpenVLA','Выигрыш¹','95% ДИ, %'],rows,(),27,9.5)
    frame=[gain(row('native_frame_weighted',axis='joints_mrad',horizon=h)) for h in (100,500)]
    text(36,262,'¹ Выигрыш к медиане при равном весе записей. По прежней методике с равным весом кадров\nон составил '+frame[0]+' на 100 мс и '+frame[1]+' на 500 мс. На одну запись приходится 248 из 463 кадров.',9,muted)
    r=native(500)
    grip=native(500,'still','grip_raw')
    delta=row('native_gain',model='native',axis='joints_mrad')
    text(36,298,'На 500 мс декодер опередил медиану в '+r['wins']+' из 9 записей. Прирост выигрыша от 100 до 500 мс\nравен '+fmt(delta['diff_pp'])+' п. п. ['+fmt(delta['ci_low'])+' … '+fmt(delta['ci_high'])+']. Нулевой прирост остаётся возможным. На тех же кадрах\nзрение с телеметрией дало '+fmt(value(500,'vision_state'))+' мрад, VLA с телеметрией — '+fmt(value(500,'vla_state'))+' мрад. По захвату у LoRA\nошибка '+fmt(grip['model_mae'],0)+' единиц датчика, при сохранении текущего раскрытия — '+fmt(grip['reference_mae'],0)+'.',9.4)
    heading(361,'Проверка смены инструкции на первых кадрах')
    rows=[]
    for h in (100,500):
        z=row('directional',model='native',group='test',ms=h)
        rows.append([str(h)+' мс',z['hits']+' / '+z['attempts'],z['abstained'],fmt(z['permutation_expected'],1),
                     z['different_targets']+' / 9',fmt(z['p_one_sided'],3)])
    table(386,[46,191,268,374,494,572],['Горизонт','Попаданий','Паузы','Ожидается','Смена цели²','p'],rows,(),25,9.5)
    text(36,475,'² Хотя бы две из трёх команд дали движение к разным предметам. Проверены все девять сцен,\nкартинки совпадают по SHA-256. Перестановка названий сохраняет число пауз.',9.1,muted)
    heading(526,'Как проводили сравнение')
    text(36,552,'•  В каждой эпохе LoRA использованы те же 4 505 кадров 71 записи и 282 шага, одинаковые\n   расписание скорости обучения, seed 42 и ранг 16. Для 500 мс пересчитали целевые\n   действия и границы дискретизации по обучающей части. На валидации осталось 797 кадров.\n•  В основной проверке на стр. 1 у каждого предмета пять последовательных блоков записей\n   по времени. Сначала усредняли абсолютные ошибки по суставам и кадрам внутри записи,\n   затем по записям. Для 95% интервалов использовали 20 000 парных повторов бутстрэпа.\n•  Отдельные записи похожи. Интервалы характеризуют этот набор, без повторного обучения\n   моделей. Дополнительные проверки приведены без поправки на множественные сравнения.',9.35)
    box(701,77,'Следующая проверка на реальной руке',
        'Для каждой новой расстановки записать три демонстрации из одной стартовой позы,\nменяя только команду. Скрыть целые расстановки до теста и измерять долю правильных\nпервых подходов и успешных захватов отдельно.')
    finish(pdf)


if __name__=='__main__':
    with PdfPages('horizons.pdf',metadata={'Title':'OpenVLA • Горизонт, перенос и выбор цели'}) as pdf:
        overview(pdf)
        generalization(pdf)
        language(pdf)
        decoder(pdf)
