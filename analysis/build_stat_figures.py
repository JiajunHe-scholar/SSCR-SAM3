#!/usr/bin/env python3
"""Reproduce manuscript Figures 3, 4, 6 and 7 from the recorded evaluation data.

Run with Python plus numpy, pandas, matplotlib, lxml. No model runs, interpolation
of observations, or inferred component splits are used. SVG labels remain text.
All timings are the archived inference-component timings, not end-to-end times.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from lxml import etree

SCRIPT_DIR=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root',type=Path,help='Directory containing original fig3_4 and fig6_7 CSV folders.')
parser.add_argument('--data-dir',type=Path,default=SCRIPT_DIR/'data',help='Flat CSV folder, used when --source-root is omitted.')
parser.add_argument('--output-dir',type=Path,default=SCRIPT_DIR/'results'/'figures')
args=parser.parse_args()
OUT=args.output_dir.resolve();OUT.mkdir(parents=True,exist_ok=True)
DATA_DIRS=[args.source_root/'fig3_4',args.source_root/'fig6_7'] if args.source_root else [args.data_dir]
CM=1/2.54
BLUE='#2F6BBD'; ORANGE='#E58B2A'; GRAY='#989EA8'; DARK='#26384D'
INK='#20252B'; GRID='#E7EAEE'
DEFAULT='Meta_water_c050_default'; FULL='Full_c030_empty_water_c010'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
    'axes.labelsize':9,'axes.titlesize':9.5,'xtick.labelsize':8.5,
    'ytick.labelsize':8.5,'legend.fontsize':8.5,'text.color':INK,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
    'axes.edgecolor':'#606975','axes.linewidth':.6,'xtick.major.width':.6,
    'ytick.major.width':.6,'xtick.major.size':2.6,'ytick.major.size':2.6,
    'svg.fonttype':'none','svg.hashsalt':'SSCR-SAM3-refined-20261127',
    'pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white',
    'savefig.facecolor':'white'})

QC={'source_files':{},'data_checks':{},'figures':{}}
for p in sorted(p for d in DATA_DIRS for p in d.glob('*.csv')):
    QC['source_files'][p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                               'size_bytes':p.stat().st_size}
def read(name):
    found=[d/name for d in DATA_DIRS if (d/name).is_file()]
    assert len(found)==1,(name,found)
    return pd.read_csv(found[0])

paired=read('Fig3_Paired_Per_Image.csv')
ci=read('Fig3_Event_Cluster_CI.csv')
counts=read('source_test_94_counts.csv')
partition=read('Fig4_Pixel_Partition_By_Image.csv')
comp=read('Fig4_Pixel_Composition.csv')
curves=read('Fig4_Exceedance_Curves.csv')
p6=read('Fig6_source_paired.csv')
g6=read('Fig6_source_groups.csv')
p7=read('Fig7_source_points.csv')
d7=read('Fig7_source_per_image.csv')

def validate():
    assert len(paired)==paired.sample_id.nunique()==94
    assert counts.event_key.nunique()==68
    assert np.allclose(counts.iou,counts.tp/(counts.tp+counts.fp+counts.fn),atol=1e-15)
    cats=paired.category.value_counts().to_dict()
    assert cats=={'Other gain':58,'Zero-IoU to positive':32,'Unchanged':2,'Decrease':2}
    assert np.allclose(paired.gain_pp,100*(paired.full_iou-paired.default_iou),atol=1e-12)
    views={m:a.set_index('sample_id').sort_index() for m,a in counts.groupby('method')}
    rerun=[]
    for r in ci.itertuples():
        v=views[FULL]; delta=v.iou-views[r.baseline_id].iou
        tmp=pd.DataFrame({'delta':delta,'event':v.event_key})
        clusters={k:a.delta.to_numpy() for k,a in tmp.groupby('event',sort=True)}
        keys=np.array(sorted(clusters)); rng=np.random.default_rng(int(r.seed))
        boot=np.array([np.concatenate([clusters[k] for k in rng.choice(keys,len(keys),replace=True)]).mean()*100
                       for _ in range(int(r.bootstrap_replicates))])
        low,high=np.quantile(boot,[.025,.975]); mean=delta.mean()*100
        assert np.allclose([mean,low,high],[r.mean_gain_pp,r.ci95_lower_pp,r.ci95_upper_pp],atol=1e-10,rtol=0)
        rerun.append({'baseline':r.baseline,'mean_gain_pp':mean,'ci95':[low,high]})
    pw=views['water_T_c030']; pf=views['flood_water_T_c030']; pu=views['Text_OR_c030']
    q=partition.set_index('sample_id').sort_index()
    for k in ['tp','fp']:
        s=k.upper()
        assert np.array_equal(q['shared_'+s],pw[k]+pf[k]-pu[k])
        assert np.array_equal(q['water_only_'+s],pu[k]-pf[k])
        assert np.array_equal(q['flood_only_'+s],pu[k]-pw[k])
    for r in comp.itertuples():
        assert int(q[r.category.replace('flood_water','flood')+'_'+r.outcome].sum())==r.pixels
        assert np.isclose(100*r.pixels/r.outcome_total_pixels,r.percentage_within_outcome)
    coverage={}
    for method,col in [('water','water_only_TP_pct_GT'),('flood water','flood_only_TP_pct_GT')]:
        vv=q[col].to_numpy()
        rr=curves[curves.prompt_exclusive_contribution.eq(method)]
        assert np.array_equal([np.sum(vv>=x) for x in rr.threshold_pct_GT],rr.images_at_or_above_threshold)
        coverage[method]=int(np.sum(vv>=1))
    assert coverage=={'water':29,'flood water':56}
    assert len(p6)==p6.sample_id.nunique()==94
    expected=np.where(p6.gt_fraction<.25,'<25%',np.where(p6.gt_fraction<.5,'25–<50%','≥50%'))
    assert np.array_equal(expected,p6.gt_fraction_group)
    assert p6.gt_fraction_group.value_counts().to_dict()=={'25–<50%':61,'≥50%':21,'<25%':12}
    scene=[]
    for r in g6.itertuples():
        ids=p6[p6[r.group_field].eq(r.group)].sample_id
        sub=d7[d7.method.eq(r.method)&d7.sample_id.isin(ids)]
        ss=sub[['tp','fp','fn']].sum()
        assert len(sub)==r.n
        assert np.isclose(100*ss.tp/(ss.tp+ss.fp+ss.fn),r.pooled_iou_pct,atol=1e-10)
        assert np.isclose(sub.iou.mean()*100,r.mean_iou_pct,atol=1e-10)
        scene.append({'field':r.group_field,'group':r.group,'method':r.method,'n':int(r.n)})
    method_summary=[]
    for r in p7.itertuples():
        sub=d7[d7.method.eq(r.method)]
        assert len(sub)==sub.sample_id.nunique()==r.n==94
        assert np.allclose(sub.iou,sub.tp/(sub.tp+sub.fp+sub.fn),atol=1e-15)
        ss=sub[['tp','fp','fn']].sum(); pooled=100*ss.tp/ss.sum()
        assert np.isclose(pooled,r.pooled_iou_pct,atol=1e-10)
        assert np.isclose(sub.pipeline_ms.mean(),r.mean_component_time_ms,atol=1e-10)
        assert int(sub.predicted_pixels.eq(0).sum())==r.empty_count
        method_summary.append({'method':r.method,'n':94,'pooled_iou_pct':pooled,
          'mean_component_time_ms':float(sub.pipeline_ms.mean()),
          'per_image_iou_min_q1_median_q3_max':np.percentile(sub.iou*100,[0,25,50,75,100]).tolist(),
          'component_time_min_q1_median_q3_max_ms':np.percentile(sub.pipeline_ms,[0,25,50,75,100]).tolist()})
    QC['data_checks']={'passed':True,'n_images':94,'n_event_clusters':68,'gain_categories':cats,
        'cluster_bootstrap_rerun':rerun,'one_percent_exclusive_coverage':coverage,
        'fig6_group_recalculations':scene,'fig7_method_recalculations':method_summary,
        'boxplot_whiskers':'minimum and maximum','boxplot_quartiles':'NumPy linear percentile',
        'jitter':'deterministic vertical/horizontal displacement only; measured values unchanged'}

def quiet(ax,axis='y'):
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True); ax.grid(axis=axis,color=GRID,lw=.5)
def heading(fig,x,y,letter,text):
    fig.text(x,y,f'({letter})',weight='bold',fontsize=9.5,ha='left',va='top')
    fig.text(x+.048,y,text,fontsize=9.5,ha='left',va='top')
def jitter(s):
    return (int(hashlib.sha256(s.encode()).hexdigest()[:12],16)/(16**12-1)-.5)*.30
def save(fig,name,description):
    fig.canvas.draw(); renderer=fig.canvas.get_renderer(); fw,fh=fig.canvas.get_width_height()
    outside=[]
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            bb=t.get_window_extent(renderer)
            if bb.x0<-1 or bb.y0<-1 or bb.x1>fw+1 or bb.y1>fh+1:
                outside.append(t.get_text())
    if outside: raise AssertionError((name,outside))
    fig.savefig(OUT/(name+'.svg'),metadata={'Date':None,'Creator':'SSCR-SAM3 statistical figures'})
    fig.savefig(OUT/(name+'.png'),dpi=600)
    fig.savefig(OUT/(name+'_preview.png'),dpi=180)
    tree=etree.parse(str(OUT/(name+'.svg')))
    tt=tree.xpath('//*[local-name()="text"]'); ii=tree.xpath('//*[local-name()="image"]')
    assert len(tt)>10 and len(ii)==0
    QC['figures'][name]={'description':description,'width_cm':fig.get_figwidth()*2.54,
      'height_cm':fig.get_figheight()*2.54,'svg_text_elements':len(tt),'raster_elements':len(ii),
      'out_of_canvas_text':outside,'png_dpi':600}
    plt.close(fig)

CLASSES=['Zero-IoU to positive','Other gain','Unchanged','Decrease']
COLORS=[BLUE,ORANGE,GRAY,'#4D555F']
def fig3a(ax):
    cmap=dict(zip(CLASSES,COLORS))
    ax.bar(paired['rank'],paired.gain_pp,color=paired.category.map(cmap),width=.83,lw=0,zorder=3)
    ties=paired[paired.category.eq('Unchanged')]
    ax.scatter(ties['rank'],ties.gain_pp,marker='_',s=22,color=GRAY,zorder=5,lw=1.2)
    ax.axhline(0,color='#606975',lw=.6)
    ax.set(xlim=(.3,94.7),ylim=(-10,100),xticks=[1,20,40,60,80,94],yticks=[-10,0,20,40,60,80,100])
    ax.set_xlabel('Image rank (descending paired gain)',labelpad=4)
    ax.set_ylabel('Paired IoU gain (pp)',labelpad=4); quiet(ax)
def fig3b(ax):
    for i,r in ci.iterrows():
        y=2-i
        ax.errorbar(r.mean_gain_pp,y,xerr=[[r.mean_gain_pp-r.ci95_lower_pp],[r.ci95_upper_pp-r.mean_gain_pp]],
          fmt='o',color=ORANGE,ms=4.5,capsize=3,elinewidth=1.15,capthick=.9,zorder=3)
        ax.text(r.mean_gain_pp,y+.23,f'{r.mean_gain_pp:.2f} [{r.ci95_lower_pp:.2f}, {r.ci95_upper_pp:.2f}]',
          fontsize=8.5,ha='center',va='bottom')
    ax.set(xlim=(0,42),ylim=(-.45,2.65),xticks=[0,10,20,30,40],yticks=[2,1,0],
      yticklabels=['SAM3 default\n(water 0.5)','water 0.3','flood water 0.3'])
    ax.tick_params(axis='y',length=0,pad=6)
    ax.set_xlabel('Mean paired IoU gain (percentage points)',labelpad=5)
    quiet(ax,'x');ax.spines['left'].set_visible(False)
def gain_legend(fig,y):
    labels=['Zero-IoU → positive (32)','Other gains (58)','Unchanged (2)','Decreased (2)']
    fig.legend(handles=[Patch(fc=c,label=l) for c,l in zip(COLORS,labels)],loc='upper center',
      bbox_to_anchor=(.54,y),ncol=4,frameon=False,handlelength=.9,handletextpad=.4,columnspacing=1.0,fontsize=8.2)
def make3():
    fig=plt.figure(figsize=(17*CM,11.3*CM),dpi=160)
    heading(fig,.055,.978,'a','Per-image IoU gains (n = 94)');gain_legend(fig,.935)
    fig3a(fig.add_axes([.10,.575,.865,.295]))
    heading(fig,.055,.442,'b','Mean paired gains and 95% CIs')
    fig.text(.10,.384,'SSCR-SAM3 versus',fontsize=8.5,va='center')
    fig3b(fig.add_axes([.30,.102,.665,.270]))
    save(fig,'Fig3_Paired_IoU_Gains','Two stacked panels with independent panel files also supplied.')
    fig=plt.figure(figsize=(17*CM,6.0*CM),dpi=160)
    heading(fig,.055,.966,'a','Per-image IoU gains (n = 94)');gain_legend(fig,.89)
    fig3a(fig.add_axes([.10,.22,.865,.54]));save(fig,'Fig3a_Per_Image_Gains','Independent wide panel.')
    fig=plt.figure(figsize=(17*CM,5.7*CM),dpi=160)
    heading(fig,.055,.966,'b','Mean paired gains and 95% CIs')
    fig.text(.10,.825,'SSCR-SAM3 versus',fontsize=8.5)
    fig3b(fig.add_axes([.30,.22,.665,.56]));save(fig,'Fig3b_Event_Cluster_CI','Independent wide confidence-interval panel.')

def fig4a(ax):
    ax.set(xlim=(0,100),ylim=(-.48,2.02),xticks=[0,25,50,75,100],yticks=[1.24,.15],yticklabels=['TP','FP'])
    ax.tick_params(axis='y',length=0,pad=6)
    for y,outcome in [(1.24,'TP'),(.15,'FP')]:
        sub=comp[comp.outcome.eq(outcome)];left=0
        for (_,r),color in zip(sub.iterrows(),[GRAY,BLUE,ORANGE]):
            w=r.percentage_within_outcome
            ax.barh(y,w,left=left,height=.35,color=color,ec='white',lw=.6,zorder=3)
            if w>=18:
                ax.text(left+w/2,y,f'{w:.1f}%',ha='center',va='center',fontsize=8.5,color=INK if color==GRAY else 'white')
            elif outcome=='TP':
                xtext=80 if color==BLUE else 100
                ax.annotate(f'{w:.1f}%',(left+w/2,y+.175),xytext=(xtext,y+.46),textcoords='data',
                  color=color,fontsize=8.3,ha='center' if color==BLUE else 'right',va='center',
                  arrowprops={'arrowstyle':'-','lw':.65,'color':color,'shrinkA':2,'shrinkB':1})
            else:
                ax.annotate(f'{w:.1f}%',(left+w/2,y-.175),xytext=(left+w/2,y-.39),textcoords='data',
                  color=color,fontsize=8.3,ha='center',va='center',
                  arrowprops={'arrowstyle':'-','lw':.65,'color':color,'shrinkA':2,'shrinkB':1})
            left+=w
        ax.text(0,y+.69,f'n = {int(sub.iloc[0].outcome_total_pixels):,} pixels',fontsize=8.3,ha='left',va='center')
    quiet(ax,'x');ax.spines['left'].set_visible(False)
    ax.set_xlabel('Share of TP or FP (%)',labelpad=5)
def fig4b(ax):
    for method,color in [('water',BLUE),('flood water',ORANGE)]:
        r=curves[curves.prompt_exclusive_contribution.eq(method)]
        ax.step(r.threshold_pct_GT,r.fraction_of_images_pct,where='pre',lw=1.2,color=color)
    ax.set(xlim=(0,100),ylim=(0,100),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
    ax.set_xlabel('Exclusive TP / GT water area (%)',labelpad=5,fontsize=8.5)
    ax.set_ylabel('Images meeting threshold (%)',labelpad=5,fontsize=8.5);quiet(ax,'both')
    ins=ax.inset_axes([.43,.47,.55,.47]);ins.set_facecolor('white')
    for method,color in [('water',BLUE),('flood water',ORANGE)]:
        r=curves[curves.prompt_exclusive_contribution.eq(method)]
        ins.step(r.threshold_pct_GT,r.fraction_of_images_pct,where='pre',lw=1.1,color=color)
        n=29 if method=='water' else 56; val=n*100/94
        ins.scatter([1],[val],s=11,color=color,zorder=4)
        ins.annotate(f'{n}/94',(1,val),xytext=(2.25,val+10) if n==56 else (2.4,12),textcoords='data',
          ha='left',va='center',color=color,fontsize=8,
          arrowprops={'arrowstyle':'-','color':color,'lw':.6,'shrinkB':3})
    ins.axvline(1,color=GRAY,ls='--',lw=.65)
    ins.set(xlim=(0,5),ylim=(0,100),xticks=[0,1,3,5],yticks=[0,50,100])
    ins.tick_params(labelsize=7.8,pad=1.5,length=2)
    ins.set_title('0–5% detail',fontsize=8.5,pad=3)
    ins.grid(color=GRID,lw=.4);ins.set_axisbelow(True)
    for s in ins.spines.values():s.set_color('#A8AFB8');s.set_linewidth(.6)
def comp_legend(fig,y=.032,loc='lower center',ncol=3):
    fig.legend(handles=[Patch(fc=c,label=l) for c,l in [(GRAY,'Shared'),(BLUE,'water only'),(ORANGE,'flood water only')]],
      loc=loc,bbox_to_anchor=(.5,y),frameon=False,ncol=ncol,handlelength=1.15,handletextpad=.4,columnspacing=1.4)
def make4():
    fig=plt.figure(figsize=(17*CM,8.9*CM),dpi=160)
    heading(fig,.025,.97,'a','TP / FP composition');heading(fig,.523,.97,'b','Exclusive water coverage')
    fig4a(fig.add_axes([.065,.24,.365,.60]));fig4b(fig.add_axes([.59,.24,.388,.60]));comp_legend(fig,.02)
    save(fig,'Fig4_Semantic_Complementarity','Aligned composition and coverage panels, with low-threshold inset.')
    fig=plt.figure(figsize=(8.2*CM,8.9*CM),dpi=160)
    fig.text(.055,.97,'(a) TP / FP composition',fontsize=9.5,va='top')
    fig4a(fig.add_axes([.11,.24,.84,.60]));comp_legend(fig,.005,ncol=2)
    save(fig,'Fig4a_TP_FP_Composition','Independent 8.2 cm panel; legend included.')
    fig=plt.figure(figsize=(8.8*CM,8.9*CM),dpi=160)
    fig.text(.055,.97,'(b) Exclusive water coverage',fontsize=9.5,va='top')
    fig4b(fig.add_axes([.19,.24,.77,.60]))
    fig.legend(handles=[Line2D([],[],c=BLUE,lw=1.4,label='water only'),Line2D([],[],c=ORANGE,lw=1.4,label='flood water only')],
      loc='lower center',bbox_to_anchor=(.5,0),frameon=False,ncol=1,handlelength=1.5)
    save(fig,'Fig4b_Exclusive_Water_Coverage','Independent 8.8 cm panel; legend included.')

SCENES=[('environment','Urban/Peri-urban','Urban / peri-urban\n(n = 62)',3.25),
        ('environment','Rural','Rural\n(n = 32)',2.25),
        ('sky','No Sky','No visible sky\n(n = 53)',.75),
        ('sky','With Sky','Visible sky\n(n = 41)',-.25)]
def fig6a(ax):
    for field,group,label,y in SCENES:
        r=g6[g6.group_field.eq(field)&g6.group.eq(group)]
        x0=float(r[r.method.eq(DEFAULT)].iloc[0].pooled_iou_pct);x1=float(r[r.method.eq(FULL)].iloc[0].pooled_iou_pct)
        ax.plot([x0,x1],[y,y],c=GRAY,lw=1.1,zorder=2)
        ax.scatter([x0,x1],[y,y],c=[BLUE,ORANGE],s=24,lw=0,zorder=3)
        for x,c in [(x0,BLUE),(x1,ORANGE)]:
            ax.annotate(f'{x:.2f}',(x,y),xytext=(0,7),textcoords='offset points',ha='center',color=c,fontsize=8.5)
    ax.axhline(1.48,c='#CBD0D7',lw=.6,ls=(0,(2,3)))
    ax.set(xlim=(35,88),ylim=(-.9,4.05),xticks=[40,50,60,70,80],yticks=[s[3] for s in SCENES],yticklabels=[s[2] for s in SCENES])
    ax.tick_params(axis='y',length=0,pad=6)
    ax.set_xlabel('Pooled water IoU (%)',labelpad=7)
    quiet(ax,'x');ax.spines['left'].set_visible(False)
def fig6b(ax):
    for i,(group,n) in enumerate([('<25%',12),('25–<50%',61),('≥50%',21)]):
        d=p6[p6.gt_fraction_group.eq(group)].sort_values('sample_id')
        jj=np.array([jitter(x)*.62 for x in d.sample_id])
        for col,off,c in [('default_iou',-.19,BLUE),('full_iou',.19,ORANGE)]:
            vals=d[col].to_numpy()*100;x=i+off
            ax.scatter(x+jj,vals,s=8.5,c=c,alpha=.55,lw=0,zorder=3)
            ax.boxplot([vals],positions=[x],widths=.265,whis=(0,100),manage_ticks=False,
              patch_artist=True,showfliers=False,boxprops={'facecolor':matplotlib.colors.to_rgba(c,.07),'edgecolor':c,'linewidth':.8},
              medianprops={'color':INK,'linewidth':.9},whiskerprops={'color':c,'linewidth':.65},
              capprops={'color':c,'linewidth':.65},zorder=4)
            ax.scatter([x],[vals.mean()],marker='D',s=16,fc='white',ec=INK,lw=.65,zorder=5)
    ax.set(xlim=(-.55,2.55),ylim=(-4,104),yticks=[0,20,40,60,80,100],xticks=[0,1,2],
      xticklabels=['<25%\n(n = 12)','25–<50%\n(n = 61)','≥50%\n(n = 21)'])
    ax.set_xlabel('GT water-area fraction',labelpad=7)
    ax.set_ylabel('Per-image water IoU (%)',labelpad=6)
    quiet(ax)
def fig6_legend(fig,y=1,mean=True,ncol=3):
    hh=[Line2D([],[],marker='o',ls='none',c=BLUE,ms=4.8,label='SAM3 default (water 0.5)'),
        Line2D([],[],marker='o',ls='none',c=ORANGE,ms=4.8,label='SSCR-SAM3')]
    if mean:hh.append(Line2D([],[],marker='D',ls='none',c=INK,mfc='white',mew=.65,ms=4.2,label='Per-image mean'))
    fig.legend(handles=hh,loc='upper center',bbox_to_anchor=(.5,y),frameon=False,ncol=ncol,
      handlelength=.7,handletextpad=.4,columnspacing=1.1,fontsize=8.2)
def make6():
    fig=plt.figure(figsize=(17*CM,9.8*CM),dpi=160)
    fig6_legend(fig,1)
    heading(fig,.025,.887,'a','Scene groups');heading(fig,.535,.887,'b','Water-area fraction')
    fig6a(fig.add_axes([.208,.18,.275,.625]));fig6b(fig.add_axes([.610,.18,.365,.625]))
    save(fig,'Fig6_Scene_Groups_and_Water_Fraction','Scene dimensions separated; distinct pooled and per-image axes retained.')
    fig=plt.figure(figsize=(8.4*CM,10.0*CM),dpi=160)
    fig.text(.035,.978,'(a) Scene groups',fontsize=9.5,va='top')
    fig6_legend(fig,.923,mean=False,ncol=1)
    fig6a(fig.add_axes([.42,.16,.54,.61]))
    save(fig,'Fig6a_Scene_Groups','Independent scene panel, with method legend.')
    fig=plt.figure(figsize=(8.6*CM,10.0*CM),dpi=160)
    fig.text(.035,.978,'(b) Water-area fraction',fontsize=9.5,va='top')
    fig6_legend(fig,.923,mean=True,ncol=1)
    fig6b(fig.add_axes([.18,.16,.79,.58]))
    save(fig,'Fig6b_Water_Area_Fraction','Independent water-area panel; all 188 observations shown.')

METHOD_LABELS=['SAM3 default\n(water 0.5)','water 0.3','flood water 0.3','Text OR 0.3','Two-stage Union 0.3','SSCR-SAM3']
METHOD_COLORS=[BLUE,BLUE,BLUE,ORANGE,ORANGE,DARK]
def fig7panel(ax,kind,show_names):
    summaries=[]
    for i,r in enumerate(p7.itertuples()):
        y=5-i;c=METHOD_COLORS[i]
        d=d7[d7.method.eq(r.method)].sort_values('sample_id')
        vals=d.iou.to_numpy()*100 if kind=='accuracy' else d.pipeline_ms.to_numpy()
        jj=np.array([jitter(x) for x in d.sample_id])
        ax.scatter(vals,y+jj,s=7,c=c,alpha=.33,lw=0,zorder=3)
        ax.boxplot([vals],positions=[y],vert=False,widths=.40,whis=(0,100),manage_ticks=False,
          patch_artist=True,showfliers=False,boxprops={'facecolor':matplotlib.colors.to_rgba(c,.08),'edgecolor':c,'linewidth':.8},
          medianprops={'color':INK,'linewidth':1},whiskerprops={'color':c,'linewidth':.7},
          capprops={'color':c,'linewidth':.7},zorder=4)
        metric=r.pooled_iou_pct if kind=='accuracy' else r.mean_component_time_ms
        marker='D' if kind=='accuracy' else 'o'
        ax.scatter([metric],[y],s=26 if kind=='accuracy' else 20,marker=marker,
          fc=DARK if kind=='accuracy' else 'white',ec='white' if kind=='accuracy' else INK,lw=.8,zorder=6)
        ax.text(1.012,y,f'{metric:.2f}' if kind=='accuracy' else f'{metric:.1f}',transform=ax.get_yaxis_transform(),
          ha='left',va='center',fontsize=8.5,color=INK,weight='bold' if i==5 else 'normal')
        summaries.append(metric)
    ax.set_ylim(-.6,5.65);ax.set_yticks(range(5,-1,-1),METHOD_LABELS if show_names else ['']*6)
    ax.tick_params(axis='y',length=0,pad=7)
    for y in [.5,2.5]:ax.axhline(y,color='#D3D8DF',ls=(0,(2,3)),lw=.55,zorder=1)
    if kind=='accuracy':
        ax.set_xlim(-2,101);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Water IoU (%)',labelpad=6)
    else:
        ax.set_xlim(145,730);ax.set_xticks([200,400,600]);ax.set_xlabel('Component time (ms/image)',labelpad=6)
    quiet(ax,'x');ax.spines['left'].set_visible(False)
    return summaries
def make7():
    fig=plt.figure(figsize=(17*CM,10.0*CM),dpi=160)
    fig.text(.975,.975,'n = 94   ·   RTX 3090   ·   BF16',ha='right',va='top',fontsize=8.3,color='#606975')
    heading(fig,.225,.905,'a','Segmentation accuracy')
    heading(fig,.655,.905,'b','Inference-component time')
    a=fig.add_axes([.225,.22,.325,.58]); b=fig.add_axes([.655,.22,.270,.58])
    fig7panel(a,'accuracy',True);fig7panel(b,'time',False)
    a.text(1.012,5.63,'Pooled',transform=a.get_yaxis_transform(),ha='left',va='bottom',fontsize=8,color='#606975')
    b.text(1.012,5.63,'Mean',transform=b.get_yaxis_transform(),ha='left',va='bottom',fontsize=8,color='#606975')
    fig.legend(handles=[Line2D([],[],ls='none',marker='o',c=GRAY,alpha=.6,ms=3,label='Per-image observation'),
      Line2D([],[],ls='none',marker='D',mfc=DARK,mec='white',mew=.8,c=DARK,ms=4.5,label='Pooled IoU'),
      Line2D([],[],ls='none',marker='o',mfc='white',mec=INK,c=INK,ms=4.2,label='Mean time')],
      loc='lower center',bbox_to_anchor=(.58,.015),ncol=3,frameon=False,handlelength=.8,columnspacing=1.4,fontsize=8.3)
    save(fig,'Fig7_Accuracy_and_Component_Time','Shared configuration rows; measured per-image IoU and time distributions, pooled IoU diamonds and mean-time circles.')
    for kind,letter,title,name in [('accuracy','a','Segmentation accuracy','Fig7a_Accuracy_Distribution'),
                                  ('time','b','Inference-component time','Fig7b_Component_Time_Distribution')]:
        fig=plt.figure(figsize=(17*CM,7.6*CM),dpi=160)
        heading(fig,.025,.975,letter,title)
        fig.text(.975,.975,'n = 94   ·   RTX 3090   ·   BF16',ha='right',va='top',fontsize=8.3,color='#606975')
        ax=fig.add_axes([.225,.26,.675,.59]);fig7panel(ax,kind,True)
        ax.text(1.012,5.63,'Pooled IoU' if kind=='accuracy' else 'Mean time',transform=ax.get_yaxis_transform(),
          ha='left',va='bottom',fontsize=8,color='#606975')
        fig.legend(handles=[Line2D([],[],ls='none',marker='o',c=GRAY,alpha=.6,ms=3,label='Per-image observation'),
          Line2D([],[],ls='none',marker='D' if kind=='accuracy' else 'o',
                     mfc=DARK if kind=='accuracy' else 'white',mec='white' if kind=='accuracy' else INK,
                     mew=.8,c=INK,ms=4.5 if kind=='accuracy' else 4.2,
                     label='Pooled IoU' if kind=='accuracy' else 'Mean component time')],
          loc='lower center',bbox_to_anchor=(.59,.005),ncol=2,frameon=False,handlelength=.8,columnspacing=1.5,fontsize=8.5)
        save(fig,name,'Independent full-width panel with configuration labels and recorded distributions.')

if __name__=='__main__':
    validate();make3();make4();make6();make7()
    (OUT/'stat_figures_QC.json').write_text(json.dumps(QC,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':QC['data_checks']['passed'],'figures':list(QC['figures'])},ensure_ascii=False))
