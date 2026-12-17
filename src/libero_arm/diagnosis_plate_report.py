"""Summarize the new plate metric and the native OpenVLA telemetry comparison."""
import argparse
from pathlib import Path

import numpy as np

from diagnosis_plate import read


def lookup(path):
    if not path.is_file():
        return {}
    return {(r['condition'],r['dataset']):r for r in read(path) if r['object']=='all'}


def f(value):
    return f'{float(value):,.1f}'.replace(',', '\u202f').replace('.',',')


def cells(row):
    return [f"{row['hits']}/{row['n']}",f"{row['settled_hits']}/{row['n']}",
            f(row['mse_xy_mm2']),f(row['rmse_radial_mm'])]


def table(doc,variants,rows,dataset):
    doc.extend(['| Вариант | Центр внутри тарелки | Устойчиво на тарелке | MSE XY, мм² | RMSE до центра, мм |',
                '|---|---:|---:|---:|---:|'])
    for key,label in variants:
        if (key,dataset) in rows:
            doc.append('| '+' | '.join([label,*cells(rows[key,dataset])])+' |')
    doc.append('')


def ready(rows,layout,dataset):
    n=150 if dataset=='all' else 50
    pair=[rows.get((f'token-{layout}-{mode}',dataset)) for mode in ('measured','masked')]
    return all(r is not None and int(r['n'])==n for r in pair)


def chart(folder,native):
    if not all(ready(native,layout,str(ds)) for layout in ('simple','original') for ds in (1,2,3)):
        return False
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10.7,6.4))
    fig.patch.set_facecolor('#f4f7f8')
    fig.subplots_adjust(left=.085,right=.963,top=.75,bottom=.17,wspace=.31,hspace=.57)
    fig.text(.085,.945,'OpenVLA с телеметрией',fontsize=24,weight='bold',color='#142e40',va='top')
    fig.text(.085,.857,'Семь дискретных токенов действий  /  Те же 50 сцен для каждого сравнения',
             fontsize=10.4,color='#436173')
    x=np.arange(3)
    for i,(layout,title) in enumerate((('original','Первоначальные сцены'),('simple','Упрощённые сцены'))):
        for column,(metric,label) in enumerate((('hits','Центр внутри тарелки, из 50'),('mse_xy_mm2','MSE XY, тыс. мм²'))):
            ax=axes[i,column]
            ax.set_facecolor('#f4f7f8')
            ax.set_title(title+' · '+label,loc='left',fontsize=9.4,color='#142e40',weight='bold',pad=8)
            maximum=0.
            for mode,offset,color,caption in [('masked',-.18,'#7b8ba3','Вход телеметрии отключён'),
                                              ('measured',.18,'#168b71','Измеренная телеметрия')]:
                values=[float(native[f'token-{layout}-{mode}',str(ds)][metric]) for ds in (1,2,3)]
                if column:
                    values=[y/1000 for y in values]
                maximum=max(maximum,*values)
                ax.bar(x+offset,values,width=.31,color=color,label=caption,zorder=3)
                for xpos,y in zip(x+offset,values):
                    ax.text(xpos,y,f(y) if column else str(int(y)),
                            ha='center',va='bottom',fontsize=8,color='#243f51')
            ax.set_xlim(-.48,2.48)
            ax.set_ylim(0,1.22*max(5.,maximum))
            ax.set_xticks(x,['Набор 1','Набор 2','Набор 3'])
            ax.grid(axis='y',color='#d9e3ea',lw=.8,zorder=1)
            ax.tick_params(length=0,pad=5,labelsize=9,colors='#436173')
            for spine in ax.spines.values():
                spine.set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncols=2,loc='lower left',bbox_to_anchor=(.075,.045),
               frameon=False,fontsize=9.8)
    fig.savefig(folder/'token-telemetry.png',dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def build(folder):
    old=lookup(folder/'plate-summary.csv')
    native=lookup(folder/'token-telemetry'/'plate-summary.csv')
    combined=[('chunk-h10-r10-state0','Блок из 10 непрерывных действий без телеметрии'),
              ('chunk-h10-r10-state1','Блок из 10 непрерывных действий с телеметрией'),
              ('chunk-h1-r1-state0','Одно непрерывное действие без телеметрии'),
              ('chunk-h1-r1-state1','Одно непрерывное действие с телеметрией')]
    doc=['# OpenVLA с телеметрией и попадание в тарелку','',
         'Попадание по геометрическому критерию засчитывается, если в конце попытки центр предмета в плоскости XY '
         'находится внутри круга радиусом 85 мм. Для устойчивого размещения дополнительно проверяются контакт '
         'предмета с тарелкой, отпускание и устойчивость. Это помогает отличить положение над тарелкой от '
         'завершённого переноса.','',
         'MSE XY — среднее квадратов ошибок по двум координатам от центра тарелки, '
         'сначала по X и Y, затем по всем попыткам. RMSE до центра — квадратный корень из среднего значения dx² + dy², '
         'в миллиметрах. В CSV также есть MSE отдельно по X, Y и радиальная MSE.','',
         '## Пересчёт предыдущих симуляций','',
         'Серия с телеметрией ниже использовала отдельный непрерывный модуль действий на признаках OpenVLA.',
         '']
    table(doc,[('../trials','Исходная OpenVLA с нашей LoRA'),
               ('simple-sim-lora','Исходный дискретный выход после синтетического дообучения, упрощённые сцены'),
               *combined,('../adapted','Регрессия полной траектории с нашей LoRA')],old,'all')
    doc.extend(['[Все серии и разбивка по предметам](plate-summary.csv) · [Попытки и координаты](plate-episodes.csv)','',
                '## OpenVLA с исходными семью токенами действий','',
                'Для каждого набора взят его адаптер, обученный на реальных демонстрациях. '
                'На дополнительных синтетических кадрах дообучен вход текущего состояния руки. '
                'Состояние включает 14 измерений. Это углы и скорости шести суставов, раскрытие и скорость захвата. '
                'Его проекция добавляется к последней позиции инструкции. '
                'Декодирование семи токенов действий, нормализация и управление остались прежними. '
                'В 10% обучающих кадров вход состояния отключён. В тесте один checkpoint запускается '
                'с измеренным состоянием и с отключённым входом. В качестве дополнительного контроля '
                'приведены результаты синтетического дообучения без входа состояния.',''])
    if native:
        for layout,title,initial,control in [
            ('original','Первоначальные сцены','../trials','original-sim-lora'),
            ('simple','Упрощённые сцены','simple-selected','simple-sim-lora')]:
            variants=[(initial,'Исходный адаптер'),(control,'Синтетическое дообучение без входа состояния'),
                      (f'token-{layout}-masked','Новый адаптер, вход отключён'),
                      (f'token-{layout}-measured','Новый адаптер, измеренное состояние')]
            for ds in ('all','1','2','3'):
                if not ready(native,layout,ds):
                    continue
                tag='все наборы' if ds=='all' else 'набор '+ds
                doc.extend([f'### {title} · {tag}',''])
                table(doc,variants,native,ds)
        doc.extend(['[Результаты дискретной политики](token-telemetry/plate-summary.csv) · '
                    '[Парные различия по сценам](token-telemetry/paired.csv) · '
                    '[Все попытки](token-telemetry/plate-episodes.csv)',''])
        counted=sum(int(r['n']) for (name,ds),r in native.items() if name.startswith('token-') and ds!='all')
        doc.append(f'Аудит повторно воспроизвёл {counted} новых попыток из 600 запланированных.')
        if chart(folder,native):
            doc.extend(['','[График попаданий и MSE](token-telemetry.png)'])
    else:
        doc.append('Тесты дискретной политики с добавленным входом телеметрии в процессе.')
    (folder/'plate-report.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
