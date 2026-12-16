"""Build the two-page report from analyzed study data using matplotlib."""
import csv
from pathlib import Path
import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
INK, BLUE, GREEN, RUST, SLATE, LIGHT = '#152d46','#166583','#007862','#ba4a22','#435b71','#edf4f7'
obj = ['fish','pig','corn']
names = ['Рыба','Свинка','Кукуруза']
models = ['holdout-'+o for o in obj]+['holdout-all']
labels = names+['Все эпизоды']


def read(path):
    with (ROOT / path).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def num(value,dec=2,signed=False):
    return format(float(value),('+' if signed else '')+f',.{dec}f').replace(',',' ').replace('.',',').replace('-','−')


def text(x,y,s,size=11,color=INK,bold=False,right=False):
    fig.text(x,y,s,ha='right' if right else 'left',va='center',color=color,
             weight='bold' if bold else 'normal',size=size,linespacing=1.5)


def page(index,title,sub):
    global fig
    fig=Figure(figsize=(12,8.5))
    text(.055,.949,'OPENVLA-7B     /     ПЕРЕНОС НА НОВЫЕ ОБЪЕКТЫ',10,BLUE,True)
    text(.945,.949,'Две камеры   /   LoRA   /   прогноз на 100 мс',10,SLATE,right=True)
    text(.055,.873,title,21,INK,True)
    text(.055,.815,sub,10.6,SLATE)
    text(.055,.04,'OpenVLA   /   MAE суставов в миллирадианах   /   захват в единицах датчика   /   равный вес эпизодов',9,SLATE)
    text(.945,.04,f'{index}   /   3',9,SLATE,True,True)


def table(y,xs,header,rows,h=.045):
    for i,rec in enumerate([header,*rows]):
        if i%2==0:
            fig.add_artist(Rectangle((.055,y-h*.5),.89,h,transform=fig.transFigure,
                                     color=INK if i==0 else LIGHT,zorder=-2))
        for j,(x,s) in enumerate(zip(xs,rec)):
            text(x,y,str(s),9.5 if not i else 10.1,'white' if not i else INK,i==0 or j==0,j!=0)
        y-=h


def select(model,axis='joint',contrast='wrong'):
    row, = [r for r in results if r['model']==model and r['axis']==axis and r['contrast']==contrast]
    return row


def original(pdf):
    page(1,'Обучение на двух объектах, тест на третьем',
         'Каждый из трёх адаптеров проверен на всех записях объекта, исключённого из его обучения и валидации.')
    data=read('../study/unseen_by_episode.csv')
    rows=[]
    for i,o in enumerate(obj):
        r, = [r for r in data if r['object']==o]
        rows.append([' + '.join(names[j].lower() for j in range(3) if j!=i).capitalize(),
                     names[i],r['sessions'],r['frames'],num(1000*float(r['joint_mae_rad'])),
                     num(1000*float(r['median_joint_mae_rad'])),num(r['grip_mae_raw'],0),num(r['median_grip_mae_raw'],0)])
    table(.746,[.067,.388,.471,.55,.644,.732,.826,.931],
          ['Обучение','Тест','Эпизоды','Кадры','Суставы','Медиана','Захват','Медиана'],rows)
    text(.055,.54,'Столбцы «Медиана» показывают ошибку постоянного прогноза по обучающей выборке каждого адаптера. Чем меньше\nMAE, тем точнее прогноз. Веса выбраны по минимуму кросс-энтропии на валидации после первой эпохи.',10.35,SLATE)
    text(.055,.456,'Насколько хорошо переносится движение',13,BLUE,True)
    text(.055,.382,'На рыбе и свинке ошибка суставов примерно равна ошибке медианы. На кукурузе она выше на 19,6%. Для захвата\nмодель снижает MAE на 41,6–48,4% и выигрывает у медианы в 78 из 89 эпизодов. Эти числа характеризуют точность\nимитации записей. Доля успешных переносов на реальном роботе не измерялась.',10.5)
    text(.055,.291,'Как проверяли влияние текста',13,BLUE,True)
    text(.055,.235,'pick up the  [ fish / pig / corn / object ]  from the table and place it on the plate marked with a cross',11,GREEN,True)
    n=select('holdout-all')['frames']
    text(.055,.143,f'В исходном тесте название всегда совпадало с предметом. В новой проверке на {n} кадрах из тех же 89 эпизодов\nпоочерёдно подставляли каждое из четырёх слов. Из каждой записи брали до восьми кадров, по одному из середины\nкаждой равной по числу кадров части. Камеры, веса и остальные слова оставались неизменными.',10.4,SLATE)
    pdf.savefig(fig)


def forest(x,axis,title,scale):
    ax=fig.add_axes([x,.495,.322,.205])
    for i,m in enumerate(models):
        r=select(m,axis)
        lo,d,hi=[float(r[k])/scale for k in ['ci_low','reduction','ci_high']]
        ax.errorbar(d,3-i,xerr=[[d-lo],[hi-d]],fmt='o',ms=6,capsize=3,
                    lw=1.8,color=GREEN if i==3 else BLUE)
    ax.set_yticks(range(4),labels=labels[::-1])
    ax.axvline(0,color=RUST,ls='--',linewidth=1.2)
    ax.set_title(title,size=11,loc='left',pad=10,weight='bold',color=INK)
    ax.set_ylim(-.5,3.5)
    ax.margins(x=.08)
    ax.tick_params(labelsize=9,colors=INK,length=0,pad=6)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.grid(axis='x',alpha=.2)


def prompt(pdf):
    page(2,'Меняет ли правильное название точность прогноза?',
         'Справа от нуля правильное слово снижает MAE относительно двух неверных названий. Отрезки показывают 95% интервалы.')
    forest(.156,'joint','Суставы, мрад',1)
    forest(.618,'grip','Захват, тыс. единиц датчика',1000)
    rows=[]
    for m in ['holdout-all','holdout-shared','all-objects']:
        c=select(m)
        label={'holdout-all':'Новый объект','holdout-shared':'Новый, общая часть','all-objects':'Знакомый, общая часть'}[m]
        row=[label,c['episodes']]
        for axis,dec in [('joint',2),('grip',0)]:
            r=select(m,axis)
            row.extend([num(r['correct_mae'],dec),num(r['alternative_mae'],dec),
                        num(select(m,axis,'generic')['alternative_mae'],dec)])
        rows.append(row)
    table(.4,[.064,.395,.493,.568,.645,.751,.843,.931],
          ['MAE по эпизодам','Эпизоды','Суставы¹','Замена','object','Захват¹','Замена','object'],rows,.039)
    text(.055,.217,'¹ Правильное название. В столбцах «Замена» усреднены ошибки двух неверных инструкций. Общая часть содержит\nодни и те же 9 тестовых эпизодов для моделей с исключением объекта и модели, обученной на всех трёх объектах.',10,SLATE)
    text(.055,.124,'Парный бутстрэп по эпизодам, 20 000 выборок с сохранением числа записей каждого предмета. Сравнения поисковые,\nбез поправки на множественные проверки. У нас есть демонстрация только для исходной команды. Изменение прогноза\nпри смене слова само по себе не доказывает умение выбирать нужный предмет среди нескольких.',10.15)
    pdf.savefig(fig)


def sensitivity(pdf):
    page(3,'Насколько меняется сама команда',
         'Сравниваем два прогноза для одного кадра. Заменяем правильное название другим и измеряем абсолютное изменение.')
    rows=[]
    for model,label in zip(models,labels):
        joint=select(model)
        grip=select(model,'grip')
        checks=[r for m in (models[:3] if model=='holdout-all' else [model]) for r in read(m+'-checks.csv')]
        ref=np.mean([float(r['original_joint_difference_mrad']) for r in checks])
        rows.append([label,joint['frames'],num(joint['changed_pct'],1)+'%',num(joint['shift']),
                     num(grip['shift'],0),num(ref)])
    table(.749,[.066,.324,.476,.631,.752,.93],
          ['Объект','Кадры','Изменения¹','Суставы, мрад','Захват','Контроль², мрад'],rows)
    text(.055,.485,'¹ Доля пар, в которых изменилась хотя бы одна из семи координат. Сначала усредняем по двум неверным словам\nи кадрам внутри каждой записи, затем по записям. Даже сдвиг на один дискретный уровень считается изменением.',10.4,SLATE)
    text(.055,.396,'² Пакетное и исходное одиночное декодирование в bf16 могут давать разные ответы. Контроль показывает среднюю\nразницу в суставах при верном слове между этими режимами. Все сравнения текста выполнены внутри пакетного\nрежима. Повтор одного и того же промпта в одном пакете дал одинаковые ответы.',10.4,SLATE)
    text(.055,.303,'Проверка с одинаковой длиной промпта',13,BLUE,True)
    a=select('holdout-equal-length','joint','same_length')
    text(.055,.234,f'Слова fish и corn дают по 32 токена вместе с шаблоном, pig — 33. При взаимной замене fish и corn на 60 эпизодах\nсредний сдвиг суставов равен {num(a["shift"])} мрад. Выигрыш правильного слова по MAE составляет {num(a["reduction"],2,True)} мрад,\n95% интервал от {num(a["ci_low"])} до {num(a["ci_high"])} мрад.',10.4)
    text(.055,.129,'Для проверки выбора цели нужны одинаковые исходные сцены с несколькими доступными предметами и разные\nкоманды для каждой сцены. Измерять следует долю правильных выборов и долю завершённых переносов.',10.5,BLUE,True)
    pdf.savefig(fig)


if __name__=='__main__':
    results=read('summary.csv')
    with PdfPages(ROOT/'prompt-study.pdf',metadata={'Title':'OpenVLA. Перенос и влияние промпта'}) as pdf:
        original(pdf)
        prompt(pdf)
        sensitivity(pdf)
