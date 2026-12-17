"""Compare model variants on identical scenes: paired differences, bootstrap intervals and a report."""
from metrics import *
import csv,re
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

FAMILIES=['trials','adapted']
FONTS=[Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
       Path('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf')]
def numeric(rows):
    for r in rows:
        for k,v in list(r.items()):
            try:r[k]=float(v) if any(c in v for c in '.eE') else int(v)
            except (TypeError,ValueError):pass
    return rows

def load(folder):
    path=Path(folder)/'episodes.csv'
    assert path.is_file(),path
    return numeric(list(csv.DictReader(path.open(encoding='utf-8-sig'))))

def folders(family):
    found=[family] if (Path(family)/'episodes.csv').is_file() else []
    return found+sorted(p.name for p in Path('.').iterdir()
                        if p.is_dir() and p.name.startswith(family+'-') and (p/'episodes.csv').is_file())

def tag(folder,family):
    return 'selected' if folder==family else folder[len(family)+1:]

def human(value):
    if value=='base':return 'Без обучения'
    if value=='selected':return 'LoRA · лучшая валидация'
    experiment,_,epoch=value.rpartition('ep')
    if epoch.isdigit():
        base='дообучение' if experiment.startswith('overfit') else (experiment.rstrip('-') or 'LoRA')
        return f'{base} · эпоха {int(epoch)}'
    return value

def shared(rows):
    """Keep only the scenes every condition has in common so every comparison is paired."""
    keys=[set(r['trial'] for r in row) for row in rows]
    common=set.intersection(*keys)
    assert common,'no shared scenes'
    result=[]
    for row in rows:
        index={r['trial']:r for r in row if r['trial'] in common}
        result.append([index[key] for key in sorted(common)])
    return result

def boot(deltas,success,B=5000):
    rng=np.random.default_rng(42)
    n=len(deltas)
    distance=[float(np.mean(deltas[rng.integers(0,n,n)])) for _ in range(B)]
    hits=[100*float(np.mean(success[rng.integers(0,n,n)])) for _ in range(B)]
    low=lambda v:float(np.percentile(v,2.5))
    high=lambda v:float(np.percentile(v,97.5))
    return dict(mean_delta_mm=float(np.mean(deltas)),delta_ci_low_mm=low(distance),delta_ci_high_mm=high(distance),
        success_delta_pp=100*float(np.mean(success)),hits_ci_low_pp=low(hits),hits_ci_high_pp=high(hits))

def collect():
    """Summaries, per-scene differences and bootstrap intervals. Alignment happens inside each dataset."""
    summaries,paired_rows,boot_rows=[],[],[]
    for family in FAMILIES:
        names=folders(family)
        loaded={name:load(name) for name in names}
        if 'base' not in [tag(name,family) for name in names]:
            print('SKIP',family,'needs the base condition');continue
        reference=[name for name in names if tag(name,family)=='base']
        for ds in (1,2,3):
            columns=[{r['trial']:r for r in loaded[name] if r['dataset']==ds} for name in names]
            use=[(name,column) for name,column in zip(names,columns) if column]
            if not use[0][1] or not reference[0] in [name for name,_ in use]:continue
            scenes=set.intersection(*[set(column) for _,column in use])
            aligned={name:[column[key] for key in sorted(scenes)] for name,column in use}
            base=aligned[reference[0]]
            for name,rows in aligned.items():
                summaries.append(dict(family=family,experiment=name,condition=tag(name,family),dataset=ds,
                    object='all',**summary(rows)))
                if ds==3:
                    for obj in ITEMS:
                        selected=[r for r in rows if r['object']==obj]
                        if not selected:continue
                        summaries.append(dict(family=family,experiment=name,condition=tag(name,family),dataset=ds,
                            object=obj,**summary(selected)))
                if name==reference[0]:continue
                deltas=np.array([row['distance_mm']-reference_row['distance_mm'] for row,reference_row in zip(rows,base)])
                gain=np.array([int(row['success'])-int(reference_row['success']) for row,reference_row in zip(rows,base)])
                boot_rows.append(dict(family=family,experiment=name,condition=tag(name,family),dataset=ds,
                    n=len(rows),**boot(deltas,gain)))
                for row,reference_row in zip(rows,base):
                    paired_rows.append(dict(family=family,experiment=name,condition=tag(name,family),dataset=ds,
                        scene=row['trial'],object=row['object'],reference_distance_mm=reference_row['distance_mm'],
                        distance_mm=row['distance_mm'],delta_mm=row['distance_mm']-reference_row['distance_mm'],
                        reference_success=reference_row['success'],success=row['success']))
    return summaries,paired_rows,boot_rows

def rank(value):
    if value=='base':return(0,0)
    if value=='selected':return(1,3.001)
    experiment,_,epoch=value.rpartition('ep')
    if not epoch.isdigit():return(9,0)
    return((2,int(epoch)) if experiment.startswith('overfit') else (1,int(epoch)))

def plot(summaries,path='conditions.png'):
    from matplotlib import font_manager
    labels={1:'Опыт 1 · объект 1',2:'Опыт 2 · объект 2',3:'Опыт 3 · пять объектов'}
    families={'trials':'Закрытый цикл','adapted':'Адаптация по галерее'}
    colors={'trials':'#204E8C','adapted':'#4B8F8A'}
    conditions=sorted({r['condition'] for r in summaries},key=rank)
    for style,font in zip(['normal','bold'],FONTS):
        if not font.is_file():continue
        font_manager.fontManager.addfont(str(font))
        fm=font_manager.FontProperties(fname=str(font))
        fig=Figure(figsize=(13.5,5.6),dpi=150);canvas=FigureCanvasAgg(fig)
        fig.patch.set_facecolor('white')
        for column,ds in enumerate((1,2,3)):
            ax=fig.add_subplot(1,3,column+1);ax.set_facecolor('white')
            for offset,(family,name) in enumerate(sorted(families.items())):
                x=np.arange(len(conditions))+offset*0.38
                value=[next((r['accuracy_pct'] for r in summaries if r['condition']==condition and
                             r['family']==family and r['dataset']==ds),np.nan) for condition in conditions]
                ax.bar(x,value,0.36,color=colors[family],hatch='' if family=='trials' else '//',
                       edgecolor=colors[family],linewidth=0,label=name)
                for xi,v in zip(x,value):
                    if not np.isnan(v):ax.text(xi,v+1,f'{v:.0f}',ha='center',fontsize=7.5,color='#1A1A1A')
            ax.set_xticks(np.arange(len(conditions))+0.19)
            ax.set_xticklabels([human(condition) for condition in conditions],fontproperties=fm,
                               rotation=32,ha='right',fontsize=8,fontweight=style)
            ax.set_ylim(0,100);ax.set_ylabel('Успешные попытки, %',fontproperties=fm,fontweight=style)
            ax.set_title(labels[ds],fontproperties=fm,fontweight=style,fontsize=11)
            ax.grid(axis='y',color='#CCCCCC',lw=0.7);ax.set_axisbelow(True)
            for spine in ('top','right'):ax.spines[spine].set_visible(False)
            ax.tick_params(colors='#1A1A1A')
        handles=[plt.Rectangle((0,0),1,1,color=colors[family],hatch='' if family=='trials' else '//',
                 edgecolor=colors[family],label=name) for family,name in sorted(families.items())]
        legend=fig.legend(handles=handles,prop=fm,ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(0.5,-0.02))
        fig.suptitle('Доля успешных попыток по условиям модели на одних и тех же сценах',
                     fontproperties=fm,fontweight=style,fontsize=13)
        fig.tight_layout(rect=(0,0.06,1,0.94));canvas.print_png(path)
        if style=='bold':return

def markdown(summaries,boot_rows,offline,path='REPORT-conditions.md'):
    def row(match):
        return [r for r in summaries if all(r[key]==value for key,value in match.items())]
    def paired(condition,dataset):
        return next((b for b in boot_rows if b['condition']==condition and b['dataset']==dataset),None)
    lines=['# Сравнение условий модели в MuJoCo','',
        'Каждое условие (без обучения, по числу эпох, выбранное по валидации, более долгое дообучение) прогоняется',
        'на одних и тех же сценах, поэтому различия считаются попарно по сценам, а интервалы получаются',
        'бутстрэпом по сценам (5000 пересэмплеров, 2,5-97,5 процентиля). Условие «Без обучения» — та же OpenVLA-7B,',
        'с теми же квантилями действий, но без LoRA. Дальность считается в плоскости стола между конечной',
        'позицией схвата и целью; «успех» — объект дольше 20 шагов лежит в зоне на высоте более 2 см.','','']
    for family,family_name in (('trials','Закрытый цикл'),('adapted','Адаптация по галерее')):
        lines+= [f'## {family_name}','']
        for ds in (1,2,3):
            lines+=[f'### Опыт {ds}','','| Условие | Сцен | Успех, % | Дальность, мм | Медиана, мм | Без контакта с тарелкой, % | Δ дальности против базы, мм | Δ успеха, п.п. |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
            for condition in sorted({r['condition'] for r in summaries},key=rank):
                r=row({'family':family,'dataset':ds,'condition':condition,'object':'all'})
                if not r:continue
                r=r[0]
                p=paired(condition,ds) if r['condition']!='base' else None
                delta='—' if p is None else f"{p['mean_delta_mm']:+.0f} [{p['delta_ci_low_mm']:+.0f}; {p['delta_ci_high_mm']:+.0f}]"
                gain='—' if p is None else f"{p['success_delta_pp']:+.0f} [{p['hits_ci_low_pp']:+.0f}; {p['hits_ci_high_pp']:+.0f}]"
                lines.append(f"| {human(condition)} | {r['n']} | {r['accuracy_pct']:.1f} | {r['mean_distance_mm']:.1f} | "
                             f"{r['median_distance_mm']:.1f} | {r['no_plate_pct']:.1f} | {delta} | {gain} |")
            lines.append('')
    if offline:
        lines+=['## Офлайн: одна и та же проверка действий на размеченных кадрах',
                'Оценка действия строится из 256 текстовых токенов координат и нормализуется статистикой данных; MAE —',
                'средняя ошибка в сантиметрах на одном и том же наборе контрольных кадров.','',
                '| Эксперимент | Условие | Кадров | MAE модели, см | Медиана, см | Ошибка медианы данных, см | Разброс целей, см |',
                '|---|---|---:|---:|---:|---:|---:|']+offline+['']
    return Path(path).write_text('\n'.join(lines))

STUDY=PROJECT/'results'
TITLES={'old-wrist':'Старые записи · камера на руке','paired-both':'Новые записи · обе камеры',
        'all-objects':'Все игрушки · отложенные эпизоды'}

def offline_rows():
    """Held-out frame accuracy of every evaluated weight, including the unmodified base model."""
    from conditions import run_directory,epoch_steps
    rows=[]
    for experiment in TITLES:
        steps=[]
        try:steps=epoch_steps(run_directory(experiment))
        except Exception:pass
        for path in sorted((STUDY/f'study-{experiment}').glob('eval_test_all*.json')):
            data=json.loads(path.read_text())
            weights=data.get('weights','adapter')
            condition='selected' if weights=='adapter' else ('base' if weights=='base'
                else ('ep%d'%(steps.index(int(weights.split('-')[1]))+1) if int(weights.split('-')[1]) in steps else weights))
            mae,baseline=data['model_mae'],data['train_median_mae']
            rows.append(dict(experiment=experiment,condition=condition,frames=data['frames'],
                joint_mae_deg=float(np.mean(mae[:6]))*180/np.pi,
                baseline_joint_mae_deg=float(np.mean(baseline[:6]))*180/np.pi,
                grip_mae_raw=float(mae[6]),baseline_grip_mae_raw=float(baseline[6])))
    rows.sort(key=lambda r:(r['experiment'],rank(r['condition'])))
    return rows

if __name__=='__main__':
    summaries,paired_rows,boot_rows=collect()
    if not summaries:
        print('CONDITIONS_DEFERRED: measure the base condition first')
        raise SystemExit
    write('conditions.csv',summaries)
    write('conditions_paired.csv',paired_rows)
    write('conditions_bootstrap.csv',boot_rows)
    plot(summaries)
    offline=[f"| {TITLES[r['experiment']]} | {human(r['condition'])} | {r['frames']} | {r['joint_mae_deg']:.2f} | "
             f"{r['baseline_joint_mae_deg']:.2f} | {r['grip_mae_raw']:.0f} | {r['baseline_grip_mae_raw']:.0f} |"
             for r in offline_rows()]
    markdown(summaries,boot_rows,offline)
    print('CONDITIONS_WRITTEN',len(boot_rows),len(offline))
