"""Vector figures. Run from any directory after experiment.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
BLUE, RED, INK, RULE = '#174d78', '#a43e1d', '#26353e', '#d2dbe1'
font = next(f for f in ('Times New Roman','Liberation Serif','DejaVu Serif')
            if f in font_manager.get_font_names())
plt.rcParams.update({
    'font.family':font, 'font.size':9, 'text.color':INK, 'axes.labelcolor':INK,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
    'axes.linewidth':.6, 'xtick.major.size':2.5, 'ytick.major.size':0,
    'xtick.color':INK, 'ytick.color':INK, 'pdf.fonttype':42, 'axes.labelpad':3,
    'axes.axisbelow':True, 'lines.linewidth':1.5, 'xtick.major.pad':2,
    'ytick.major.pad':4, 'axes.edgecolor':INK
})

def decimal(value, digits):
    return f'{value:.{digits}f}'.replace('.', ',').replace('-', '−')

def save(fig, name):
    fig.savefig(OUT / (name+'.pdf'), metadata={'CreationDate':None})
    plt.close(fig)

def risk():
    # Conditional probabilities for a monthly plan at z = 0.
    fig,ax=plt.subplots(figsize=(3.38,2.25))
    fig.subplots_adjust(left=.116,bottom=.19,right=.963,top=.881)
    x=np.arange(32)
    base=.016*np.exp(.35)
    early=2*np.minimum(x,14)+3/17*np.maximum(x-14,0)
    ax.grid(axis='y',color=RULE,lw=.46)
    ax.axvline(14,color='#828e97',lw=.72,ls=(0,(2,2.5)))
    for exposure,color,style,marker,label in [
        (x,BLUE,'-','o','А. Постоянная интенсивность'),
        (early,RED,(0,(3,1.8)),'s','Б. Ранние отключения')]:
        y=-100*np.expm1(-base*exposure)
        ax.plot(x,y,ls=style,color=color,label=label,marker=marker,
                markersize=4,markevery=[14],markeredgewidth=.4,markeredgecolor='white')
        ax.annotate(decimal(y[14],1)+' %',(14,y[14]),xytext=(5,-2),
                    va='top',color=color,textcoords='offset points',weight='bold',
                    bbox=dict(fc='white',ec='none',pad=.13))
    ax.scatter(31,y[-1],s=15,color=INK,zorder=4)
    ax.annotate(decimal(y[-1],1)+' %',(31,y[-1]),xytext=(-1,3),
                ha='right',va='bottom',color=INK,weight='bold',textcoords='offset points')
    ax.set_xticks([0,7,14,21,28,31])
    ax.set_yticks(np.arange(0,61,10))
    ax.set(xlim=(0,31.6),ylim=(0,61),xlabel='Дни после даты прогноза')
    ax.text(0,1.055,'Вероятность отключения, %',transform=ax.transAxes,ha='left')
    ax.legend(loc='lower right',frameon=True,framealpha=1,facecolor='white',
              edgecolor='none',fontsize=8.35,handlelength=2,borderpad=.22,
              labelspacing=.24,handletextpad=.45)
    save(fig,'risk')

def differences():
    with (ROOT/'experiment'/'paired.csv').open(encoding='utf-8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if
              (r['method_A'],r['method_B'],r['metric'])==('Logit','Cox','brier')]
    fig,ax=plt.subplots(figsize=(3.38,2.33))
    fig.subplots_adjust(left=.153,bottom=.20,right=.975,top=.836)
    ax.axvline(0,color='#687987',lw=.78)
    for y in (.5,1.5,2.5):
        ax.axhline(y,lw=.5,c=RULE)
    for scenario,c,m,label,shift in [
        ('constant',BLUE,'o','Сценарий А',.145),('early',RED,'s','Сценарий Б',-.145)]:
        sub=[r for r in rows if r['scenario']==scenario]
        assert [int(r['horizon']) for r in sub]==[7,14,30,31]
        dif=[1000*float(r['mean_A_minus_B']) for r in sub]
        err=[1960*float(r['mcse']) for r in sub]
        ys=np.arange(3,-1,-1)+shift
        ax.errorbar(dif,ys,xerr=err,fmt=m,ms=4,color=c,ecolor=c,lw=.92,capsize=2,
                    markeredgewidth=.8,label=label)
        for val,half,y in zip(dif,err,ys):
            # Keep the labels away from the zero line and the error bars.
            left=val>=0
            x=-.16 if left else val+half+.16
            ax.text(x,y,('+' if left else '')+decimal(val,3),ha='right' if left else 'left',
                    va='center',color=c,fontsize=8.1)
    ax.set_yticks(np.arange(4),['31','30','14','7'])
    ax.set_ylim(-.476,3.52)
    ax.set_xlim(-5,1.14)
    ax.set_xticks([-5,-4,-3,-2,-1,0,1])
    ax.set_ylabel('Горизонт, дни',labelpad=1.2)
    ax.set_xlabel('Разность мер Брайера (ЛР − МК) × 1 000')
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.47,1.26),frameon=False,
              fontsize=9,handlelength=1.4,columnspacing=1.3,handletextpad=.3)
    save(fig,'differences')

if __name__=='__main__':
    risk()
    differences()
