"""Create the diagnostic tables and figures from audited results."""
import argparse
import csv
from pathlib import Path

import numpy as np


VARIANTS=[
    ('../trials-ep1','Эпоха 1'),
    ('../trials-ep2','Эпоха 2'),
    ('../trials-ep3','Эпоха 3'),
    ('../trials','Выбор по валидации'),
    ('simple-selected','Исходная OpenVLA, упрощённые сцены'),
    ('simple-sim-lora','LoRA на синтетических кадрах, упрощённые сцены'),
    ('original-sim-lora','LoRA на синтетических кадрах, первоначальные сцены'),
    ('chunk-h1-r1-state0','1 действие'),
    ('chunk-h10-r10-state0','Блок из 10 действий'),
    ('chunk-h10-r1-state0','10 действий, исполняется первое'),
    ('chunk-h1-r1-state1','1 действие + телеметрия'),
    ('chunk-h10-r10-state1','Блок из 10 действий + телеметрия'),
    ('chunk-h10-r1-state1','10 действий + телеметрия, исполняется первое'),
    ('../adapted-base','Регрессия с базовой OpenVLA'),
    ('../adapted','Регрессия с нашей LoRA'),
    ('pixels','Регрессия по RGB и категории инструкции'),
    ('oracle','Обратная кинематика'),
    ('oracle-quantized','Обратная кинематика с дискретизацией'),
]
NAMES=dict(VARIANTS)
GROUPS=[
    ('01  /  ЭПОХА','Изменился ли результат между эпохами',('../trials-ep1','../trials-ep2','../trials-ep3')),
    ('02  /  СЦЕНЫ','Исходная политика и регрессия на одинаковых сценах',('simple-selected','../adapted')),
    ('03  /  ДООБУЧЕНИЕ','Дало ли дообучение в симуляции перенос',('simple-selected','simple-sim-lora','../trials','original-sim-lora')),
    ('04–05  /  ГОРИЗОНТ И ТЕЛЕМЕТРИЯ','Сколько действий прогнозировать за один раз',tuple(k for k in NAMES if k.startswith('chunk'))),
    ('06  /  ПРИЗНАКИ','Какие признаки помогают полной регрессии',('../adapted-base','../adapted','pixels')),
    ('КОНТРОЛЬ  /  УПРАВЛЕНИЕ','Может ли симулятор выполнить известную траекторию',('oracle','oracle-quantized')),
]
COLORS=['#377cba','#168b71','#d59154','#8a81bb','#248d9c','#ab566f']


def read(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def num(value):
    return f'{float(value):.1f}'.replace('.',',')


def index(folder):
    return {(r['condition'],int(r['dataset'])):r for r in read(folder/'summary.csv') if r['object']=='all'}


def markdown(folder,rows):
    count=len(rows)
    pending=any((key,ds) not in rows for _,_,keys in GROUPS for key in keys for ds in range(1,4))
    coverage=f'Проверено {count} серий по 50 попыток, всего {count*50} записей.'
    if pending:
        coverage+=' Ячейки с тире ожидают результатов.'
    doc=['# Диагностика OpenVLA для PiPER','',
         coverage,
         '',
         'Попадание требует устойчивого положения на тарелке после отпускания и конечного расстояния меньше 8,5 мм. '
         'Подъём оценивается по максимальной высоте относительно начального положения. '
         'В столбце каждого датасета указаны попадания, подъёмы выше 20 мм и среднее конечное расстояние.',
         '', '[Таблица по сериям](summary.csv) · [Записи попыток](episodes.csv) · [Парные сравнения](paired.csv)',
         '','[Обзор результатов](diagnosis.png)','']
    for label,title,keys in GROUPS:
        doc+=['## '+title,'','| Вариант | Набор 1 | Набор 2 | Набор 3 |',
              '|---|---:|---:|---:|']
        for key in keys:
            cells=[]
            for ds in range(1,4):
                r=rows.get((key,ds))
                cells.append(' · '.join([r['hits']+'/50',r['lift_over_20mm']+'/50',num(r['mean_distance_mm'])+' мм']) if r else '—')
            doc+=['| '+' | '.join([NAMES[key],*cells])+' |']
        doc.append('')
    (folder/'tables.md').write_text('\n'.join(doc),encoding='utf8')


def figure(folder,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(6,1,figsize=(11,15.2))
    fig.patch.set_facecolor('#f4f7f8')
    fig.subplots_adjust(left=.10,right=.965,top=.897,bottom=.075,hspace=1.13)
    fig.text(.10,.976,'Перенос на тарелку в LIBERO',fontsize=26,fontweight='bold',color='#142e40',va='top')
    fig.text(.10,.937,'PiPER   /   Среднее расстояние до центра тарелки, мм',fontsize=12,color='#436173')
    for ax,(label,title,keys) in zip(axes,GROUPS):
        ax.set_facecolor('#f4f7f8')
        ax.set_title(label+'    '+title,loc='left',fontsize=10,color='#142e40',fontweight='bold',pad=10)
        values=[float(rows[k,ds]['mean_distance_mm']) for k in keys for ds in range(1,4) if (k,ds) in rows]
        maximum=max(65,1.15*max(values,default=60))
        width=.72/len(keys)
        for i,k in enumerate(keys):
            xs=np.array([0,1,2],dtype=float)+(i-(len(keys)-1)/2)*width
            bars=[rows.get((k,ds)) for ds in range(1,4)]
            heights=[float(r['mean_distance_mm']) if r else np.nan for r in bars]
            ax.bar(xs,heights,width=width*.90,label=NAMES[k],color=COLORS[i],zorder=3)
            for x,r in zip(xs,bars):
                if r:
                    y=float(r['mean_distance_mm'])
                    ax.text(x,y+maximum*.018,num(y),ha='center',va='bottom',fontsize=7.6,color='#243f51',rotation=0 if len(keys)<4 else 55)
                else:
                    ax.text(x,maximum*.024,'—',fontsize=8,ha='center',color='#8798a3')
        ax.axhline(8.5,lw=.8,ls='--',color='#94725b',zorder=2)
        ax.set_ylim(0,maximum*1.12)
        ax.set_xlim(-.48,2.48)
        ax.set_xticks([0,1,2],['Набор 1','Набор 2','Набор 3'])
        ax.yaxis.set_major_locator(MultipleLocator(100 if maximum>230 else 25))
        ax.grid(axis='y',color='#d9e3ea',lw=.8,zorder=1)
        ax.tick_params(length=0,pad=6,colors='#436173')
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.16),borderaxespad=0,frameon=False,
                  ncols=1 if len(keys)==2 else 2,fontsize=7.6,columnspacing=1.15,handlelength=1.15)
    footer='Пунктир — порог 8,5 мм. Для каждой полосы использованы 50 сцен.'
    if any((key,ds) not in rows for _,_,keys in GROUPS for key in keys for ds in range(1,4)):
        footer+=' Тире означает, что серия ещё не выгружена.'
    fig.text(.10,.018,footer,
             fontsize=9,color='#436173')
    fig.savefig(folder/'diagnosis.png',dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)


def inactivity_plot(folder):
    rows=read(folder/'inaction_by_step.csv')
    if not rows:
        return
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(10.9,3.8),sharey=True)
    fig.patch.set_facecolor('#f4f7f8')
    fig.subplots_adjust(left=.085,right=.97,bottom=.24,top=.75,wspace=.18)
    fig.text(.085,.927,'Когда OpenVLA перестаёт двигать суставы',fontsize=20.5,weight='bold',color='#142e40')
    fig.text(.085,.843,'Доля попыток с приращением меньше 0,001 рад по каждому суставу',fontsize=10,color='#436173')
    for dataset,ax in enumerate(axes,1):
        ax.set_facecolor('#f4f7f8')
        ax.set_title(f'Набор {dataset}',fontsize=10.5,weight='bold',loc='left',color='#142e40')
        for layout,title,color in [('original','Первоначальные сцены','#377cba'),
                                   ('simplified','Упрощённые сцены','#168b71')]:
            series=[r for r in rows if r['layout']==layout and int(r['dataset'])==dataset]
            ax.step([float(r['time_s']) for r in series],
                    [float(r['near_zero'])/int(r['n'])*100 for r in series],
                    where='post',label=title,color=color,lw=1.3,alpha=.94)
        ax.set_ylim(-3,105)
        ax.set_xlim(0,8.8)
        ax.set_xticks([0,2,4,6,8])
        ax.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
        ax.set_xlabel('Время, с',color='#436173')
        ax.tick_params(length=0,pad=5,colors='#436173')
        ax.grid(axis='y',color='#d9e3ea',lw=.8,zorder=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower left',bbox_to_anchor=(.075,.045),frameon=False,ncols=2,fontsize=9.4)
    fig.savefig(folder/'inaction.png',dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)


def contact_plot(folder):
    rows={r['condition']:r for r in read(folder/'contact-summary-1-2-3.csv')
          if r['dataset']=='2'}
    keys=['simple-sim-lora','oracle-quantized','chunk-h1-r1-state1','chunk-h10-r10-state1']
    if not all(key in rows for key in keys):
        return
    import matplotlib.pyplot as plt
    labels=['OpenVLA после дообучения','Эталон с дискретными командами',
            'Одно действие + состояние','Десять действий + состояние']
    y=np.arange(len(keys))[::-1]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.35))
    fig.patch.set_facecolor('#f4f7f8')
    fig.subplots_adjust(left=.31,right=.955,bottom=.20,top=.72,wspace=.25)
    fig.text(.07,.92,'После контакта с рыбой',fontsize=23,weight='bold',color='#142e40')
    fig.text(.07,.824,'Набор 2 · одни и те же 50 расстановок',fontsize=11,color='#436173')
    styles=[
        ('Подъём предмета выше 20 мм',
         'Попыток с контактом обоих пальцев, из 50','lifted_with_both',57),
        ('Подъём захвата за первую секунду',
         'Медиана максимального подъёма, мм','median_tip_rise_1s_mm',93),
    ]
    for i,(ax,(title,xlabel,metric,limit)) in enumerate(zip(axes,styles)):
        values=[float(rows[key][metric]) for key in keys]
        ax.set_facecolor('#f4f7f8')
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#d9e3ea',lw=.8)
        ax.barh(y,values,color=[COLORS[c] for c in (0,1,2,4)],height=.52)
        for ypos,value in zip(y,values):
            ax.text(value+limit*.022,ypos,num(value) if i else str(int(value)),
                    va='center',color='#243f51',fontsize=10)
        ax.set_title(title,loc='left',fontsize=10,weight='bold',color='#142e40',pad=10)
        ax.set_yticks(y,labels if i==0 else ['']*len(y))
        ax.set_xlim(0,limit)
        ax.set_xlabel(xlabel,color='#436173',fontsize=9)
        ax.tick_params(length=0,pad=6,colors='#436173',labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.07,.055,'Справа учтены попытки, где после первого контакта оставалась полная секунда управления.',
             fontsize=9,color='#436173')
    fig.savefig(folder/'contact-d2.png',dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=index(folder)
    assert rows,'Run the trajectory audit first.'
    markdown(folder,rows)
    figure(folder,rows)
    inactivity_plot(folder)
    contact_plot(folder)
