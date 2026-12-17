from summarize import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib import rcParams
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
blue='#116883'; ink='#192f45'; pale='#eaf3f7'; sub='#40586a'; orange='#b64823'; teal='#077962'
colors=[blue,teal,orange]
labels=['Исходный LR 0,0002','LR 0,00005','Без вклада 153735']
epochs=[1,2,3]
def txt(x,y,s,size=11,c=ink,b=False,right=False):
    fig.text(x,y,s,weight='bold' if b else 'normal',ha='right' if right else 'left',va='center',color=c,fontsize=size,linespacing=1.5)
def page(n,title,desc):
    global fig
    fig=Figure(figsize=(12,8.5))
    txt(.055,.945,'OPENVLA-7B     /     ДИАГНОСТИКА ПЕРЕОБУЧЕНИЯ',10,blue,True)
    txt(.945,.945,'Рыба и две тарелки   /   камера на руке и боковой вид',10,sub,False,True)
    txt(.055,.873,title,22,ink,True)
    txt(.055,.817,desc,11,sub)
    fig.add_artist(Line2D([.055,.945],[.075,.075],transform=fig.transFigure,color='#c5d7dc',lw=.8))
    txt(.055,.04,'OpenVLA-7B   /   LoRA r = 16   /   3 эпохи   /   263 шага за эпоху   /   seed 42   /   горизонт 100 мс',9,sub)
    txt(.944,.04,f'{n}   /   6',9,sub,True,True)
def num(x,d=2):return f'{float(x):.{d}f}'.replace('.',',')
def table(y,xs,hdr,rows,h=.044,size=10.4):
    for i,rec in enumerate([hdr,*rows]):
        if i%2==0:
            fig.add_artist(Rectangle((.055,y-h*.5),.89,h,transform=fig.transFigure,color=ink if i==0 else pale,zorder=-2))
        for j,(x,s) in enumerate(zip(xs,rec)):
            txt(x,y,str(s),size if i else size-.35,'white' if i==0 else ink,not i or not j,j!=0)
        y-=h
def graph(x,title,curves):
    ax=fig.add_axes([x,.487,.364,.24])
    for i,(label,vs) in enumerate(curves):
        ax.plot(epochs,np.array(vs,float),marker=['o','s','^'][i],lw=2,ms=5,color=colors[i],label=label)
    ax.set_xticks(epochs,labels=['Эпоха 1','Эпоха 2','Эпоха 3'])
    ax.tick_params(labelsize=9)
    ax.margins(x=.08,y=.12)
    ax.grid(alpha=.22)
    ax.set_title(title,loc='left',size=11,color=ink,weight='bold',pad=8)
    ax.legend(loc='upper left',bbox_to_anchor=(-.04,-.136),ncol=3,fontsize=8.5,frameon=False,columnspacing=1.2,handlelength=1.3)
def token(name,e,part,k,axis='all'):
    return select(tokens,name,e,part,axis)[k]
def mae(name,e,part,k='joint_mrad'):
    return select(actions,name,e,part)[k]
def evidence():
    page(1,'Почему растёт loss на новых эпизодах','За три эпохи модель лучше запоминает обучающие действия. На новых записях растёт уверенность в ошибочных ответах.')
    n=names[0]
    graph(.093,'Кросс-энтропия по кадрам',[(label,[token(n,e,part,'ce') for e in epochs]) for label,part in [('Train','train'),('Validation','val'),('Test','test')]])
    graph(.557,'Точное попадание в токен действия, %',[(label,[token(n,e,part,'accuracy_pct','actions') for e in epochs]) for label,part in [('Train','train'),('Validation','val'),('Test','test')]])
    rows=[]
    for e in epochs:
        r=select(tokens,n,e,'val','actions')
        rows.append([e,num(r['confidence_pct'],1),num(r['accuracy_pct'],1),num(r['high_conf_error_pct']),num(token(n,e,'test','ce')),num(token(n,e,'test','calibrated_ce'))])
    table(.368,[.066,.294,.437,.609,.733,.933],['Эпоха','Уверенность Val, %','Точность Val, %','Ошибки >90%¹, %','Loss Test','После калибровки'],rows)
    txt(.055,.184,'¹ Доля всех токенов действий на validation, для которых вероятность выбранного неверного токена выше 90%.\nТочность рассчитана по 7 токенам действий с подстановкой правильных предыдущих токенов. Loss включает также EOS.',10.4)
    txt(.055,.112,'Температура подобрана на validation для каждой эпохи. На третьей эпохе T = 2,6 снижает loss на тесте с 5,19 до 3,93,\nсохраняя порядок вероятностей токенов. При жадном декодировании предсказываемые действия остаются прежними.',10.1,sub)
    pdf.savefig(fig)
def interventions():
    page(2,'Два контрольных обучения','Каждый запуск меняет один фактор. Все используют одни и те же 10 эпизодов validation и 10 эпизодов test.')
    short=['Исходный','LR × 0,25','Маска']
    for x,title,field,axis in [(.093,'Validation loss','ce','all'),(.557,'Уверенные ошибки на validation, %','high_conf_error_pct','actions')]:
        graph(x,title,[(lab,[token(n,e,'val',field,axis) for e in epochs]) for lab,n in zip(short,names)])
    rows=[]
    for lab,n in zip(labels,names):
        rows.append([lab,*[num(token(n,e,'val','ce'),3) for e in epochs],num(token(n,3,'test','ce'),3),num(token(n,3,'train_other','ce'),3)])
    table(.372,[.066,.373,.497,.617,.751,.93],['Настройка','Val 1','Val 2','Val 3','Test 3','Train 3¹'],rows)
    txt(.055,.186,'¹ Для сравнения train одинаков у всех запусков — 3 989 кадров из 78 эпизодов. В запуске с маской исходный LR сохранён.\nУ 211 кадров эпизода 153735 отключено влияние на градиент. Порядок батчей, шаги и нормализация сохранены.',10.4)
    txt(.055,.11,'Уменьшение начального LR в четыре раза замедлило рост loss. Отключение одной записи эффект не устранило.\nВсе результаты получены при одном seed. Влияние ранга LoRA, аугментации и балансировки отдельно не проверялось.',10.1,sub)
    pdf.savefig(fig)
def decisions():
    page(3,'Ошибка действий без подсказки правильных токенов','MAE по эпизодам. Для суставов указаны миллирадианы, для захвата — единицы датчика. Меньшие значения лучше.')
    rows=[]
    for lab,n in zip(labels,names):
        for e in epochs:
            rows.append([lab if e==1 else '',e,*[num(mae(n,e,p,k),d) for p in ['val','test','test_other'] for k,d in [('joint_mrad',2),('grip_raw',0)]]])
    table(.755,[.065,.315,.409,.496,.602,.693,.82,.932],['Вариант','Эпоха','Val · углы','Захват','Test · углы','Захват','Test 9 · углы','Захват'],rows,.0395,10)
    txt(.055,.339,'Как читать сравнение',13,blue,True)
    txt(.055,.271,'В столбцах Test 9 показан результат без записи 153656. Она даёт 254 из 381 тестового кадра. Размах показаний захвата\nна ней всего 350 единиц. На обучающей записи 153735 он равен нулю. На остальных 97 записях минимум равен 33 670.\nОбе записи оставлены в исходном эксперименте. В столбцах Test учтены все 10 тестовых эпизодов.',10.3)
    txt(.055,.162,'На валидации минимальная ошибка суставов у исходной модели на второй эпохе, захвата — на третьей. Исключение\n153735 из градиента на третьей эпохе снижает тестовую ошибку захвата до 10 128, но на валидации она растёт с 7 445\nдо 8 682. Выбирать этот вариант по тесту нельзя. Меньший LR ухудшил прогноз суставов на всех трёх эпохах.',10.3,sub)
    pdf.savefig(fig)

def coverage_page():
    page(4,'Как формируется выборка из 99 записей','Данные распределены неравномерно. Десять самых длинных обучающих серий дают 50,3% всех примеров.')
    rec=csv_rows('coverage.csv')
    ax=fig.add_axes([.096,.494,.375,.235])
    keys=['frames','ambiguous','missing','unpaired','telemetry','used']
    totals=[sum(int(r[k]) for r in rec) for k in keys]
    sizes=sorted([int(r['used']) for r in rec if r['split']=='train'],reverse=True)
    ax.bar(np.arange(1,80),sizes,color=[orange]*10+[blue]*69,width=.92)
    ax.set_title('Кадры в 79 обучающих эпизодах',loc='left',size=11,color=ink,weight='bold',pad=8)
    ax.set_xticks([1,10,20,40,60,79])
    ax.tick_params(labelsize=9)
    ax.set_xlabel('Эпизоды в порядке убывания числа кадров',size=9)
    ax.set_xlim(0,80)
    ax.grid(axis='y',alpha=.18)
    txt(.526,.746,'Отбор кадров D405 для двух камер',11,ink,True)
    for i,(label,v) in enumerate(zip(['Исходные изображения','Неоднозначный номер','Номер отсутствует в CSV','Нет второй камеры в пределах 40 мс','Нет подходящей телеметрии','Осталось для трёх выборок'],totals)):
        y=.688-.046*i
        txt(.526,y,label,10.3,ink if i in (0,5) else sub,i in (0,5))
        txt(.941,y,('−' if i in range(1,5) else '')+f'{v:,}'.replace(',',' '),10.5,teal if i==5 else ink,True,True)
    txt(.055,.377,'Почему 4 200 обучающих кадров дают меньше разнообразия, чем кажется',13,blue,True)
    txt(.055,.304,'Медиана составляет 20 кадров на запись, диапазон от 4 до 259. У 78,1% соседних пар кадров внутри обучающих\nэпизодов интервалы движения длиной 100 мс пересекаются. При этом медиана самого длинного пропуска внутри\nэпизода составляет 1,50 с. В выборке соседствуют плотные серии и большие пробелы.',10.4)
    txt(.055,.182,'При обычном обучении каждый кадр имеет одинаковый вес. Часто встречающиеся траектории сильнее влияют на\nградиент. Это правдоподобный фактор переобучения. Чтобы проверить его вклад, нужен запуск с балансировкой\nпо эпизодам. Восстанавливать потерянные пары можно только после проверки синхронизации по времени.',10.4,sub)
    pdf.savefig(fig)

def grip_page():
    page(5,'На что приходится рост кросс-энтропии','В исходной модели к третьей эпохе loss вырос во всех 10 эпизодах валидации и во всех 10 тестовых эпизодах.')
    data=csv_rows('ce_breakdown.csv')
    rows=[]
    for split,label in [('val','Валидация'),('test','Тест')]:
        for e in epochs:
            r=select(data,names[0],e,split)
            rows.append([label if e==1 else '',e,*[num(r[k]) for k in ['joint_ce','grip_ce','joint_confident_wrong_pct','grip_confident_wrong_pct']]])
    table(.748,[.065,.268,.42,.56,.749,.931],['Выборка','Эпоха','CE суставов','CE захвата','Ошибки J1–J6¹, %','Ошибки захвата¹, %'],rows,.040,10.3)
    txt(.055,.446,'¹ Доля ошибочных ответов с уверенностью выше 90% среди токенов данной группы. Для каждого сустава и захвата\nмодель получает правильные предшествующие токены. CE суставов усреднена по шести координатам.',10.2,sub)
    txt(.055,.368,'Один токен захвата даёт 37% прироста loss на валидации',13,blue,True)
    txt(.055,.304,'На тесте его вклад достигает 49%. В обоих случаях доля равна росту CE захвата, делённому на рост суммы CE всех\nвосьми токенов между первой и третьей эпохами. Последний токен обозначает конец ответа и почти не влияет на loss.',10.4)
    txt(.055,.231,'Что происходит при самостоятельном предсказании',13,blue,True)
    txt(.055,.155,'На записи 153656 модель второй эпохи выдаёт нижний уровень захвата (−429) во всех 254 кадрах. Датчик показывает\nот 51 310 до 51 660. На этой же записи ошибка суставов достигает 35,89 мрад. По всем кадрам теста MAE равна 28,59 мрад\nпротив 19,04 у медианы обучения. При равном весе эпизодов значения меняются до 16,38 и 17,77 мрад.',10.3,sub)
    pdf.savefig(fig)

def conclusions():
    page(6,'Какие веса выбрать для следующей проверки','Для прогноза движения суставов рекомендую две камеры и checkpoint-526. Критерий выбора — MAE по эпизодам валидации.')
    contrasts=csv_rows('contrasts.csv')
    rows=[]
    for ref,lab in [('wrist','Одна камера'),('train_median','Медиана train'),('epoch1','Первая эпоха'),('lr5e5','LR 0,00005')]:
        r=next(r for r in contrasts if r['split']=='test' and r['reference']==ref and r['metric']=='joint_mrad' and r['epoch']=='2')
        rows.append([lab,num(r['reference_mean']),num(r['both_mean']),num(r['reduction']),
                     f"[{num(r['ci95_low'])} … {num(r['ci95_high'])}]",r['wins']+' / 10'])
    table(.744,[.066,.379,.524,.644,.829,.932],['Сравнение на тесте','База, мрад','Шаг 526','Выигрыш','95% интервал','Победы'],rows,.042,10.3)
    txt(.055,.508,'Из MAE базового варианта вычтена MAE двухкамерной модели на шаге 526. Парный бутстрэп по 10 эпизодам,\n30 000 выборок, без поправки на множественные сравнения. Интервалы исследовательские. Выигрыш относительно\nмедианы обучения остаётся неопределённым. Разброс между запусками с разными seed не измерен.',10,sub)
    txt(.055,.435,'Что даёт вторая камера',13,blue,True)
    txt(.055,.363,'На объединённых 20 эпизодах валидации и теста ошибка суставов снизилась на 12,5%, 22,2% и 17,9% по эпохам.\nПосле поправки Холма все три p < 0,05. Для захвата все три интервала включают ноль. Валидация уже использовалась\nпри выборе весов, поэтому это дополнительное сравнение. Успешность перекладывания на роботе не измерялась.',10.3)
    txt(.055,.280,'Приоритеты следующего эксперимента',13,blue,True)
    txt(.055,.185,'1. Сохранить LR 0,0002 и проверять MAE на валидации каждые 65 шагов. Для захвата отдельно сравнить шаг 789.\n2. Сравнить равные веса кадров и эпизодов при тех же 789 обновлениях, разбиении и нескольких одинаковых seed.\n3. Проверить синхронизацию D405, разметку и состояние захвата в записях 153735 и 153656. Сохранить исходный тест.\n4. Для итоговой оценки собрать новые эпизоды и отдельно измерить долю успешных переносов.',10.3,sub)
    pdf.savefig(fig)
if __name__=='__main__':
    tokens=csv_rows('tokens.csv')
    actions=csv_rows('actions.csv')
    with PdfPages('diagnostics.tmp.pdf',metadata={'Title':'OpenVLA. Диагностика переобучения'}) as pdf:
        evidence()
        interventions()
        decisions()
        coverage_page()
        grip_page()
        conclusions()
    Path('diagnostics.tmp.pdf').replace('diagnostics.pdf')
