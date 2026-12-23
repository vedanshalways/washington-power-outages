# Run from the project folder: python src/make_raw_graphs.py
# Uses the Inter font if installed. Tree, weather and snow values are typed in from CONTEXT.md.
import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.dates as md
plt.rcParams.update({'font.family':'Inter','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bbb','text.color':'#191919','axes.labelcolor':'#555','xtick.color':'#555','ytick.color':'#555','ytick.major.size':0,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#ebebeb','grid.linewidth':.8})
C={'Issaquah':'#257de0','Sammamish':'#f47230','Bellevue':'#00b894'};O=list(C)
def done(f,name,title,sub,src,top=.84,bot=.15,left=.1):
    f.suptitle(title,x=.05,y=.97,ha='left',fontsize=17,fontweight='semibold');f.text(.05,.895,sub,ha='left',va='top',fontsize=12,color='#555')
    f.text(.05,.02,'Source: '+src,ha='left',fontsize=9,color='#777');f.subplots_adjust(top=top,bottom=bot,left=left,right=.95);f.savefig(f'graphs/raw/{name}.png',dpi=200);plt.close(f)
d=pd.read_csv('data/raw/eastside_outages_dec23_0043.csv',parse_dates=['started']);M='MyGridCheck (PSE feed, marked delayed), saved Dec 23, 12:43 AM'
# 1 raw dots
f,ax=plt.subplots(3,1,figsize=(10,7.5),sharex=True,sharey=True)
for a,c in zip(ax,O):
    q=d[d.city==c];a.scatter(q.started,q.customers_out,s=38,color=C[c],alpha=.75,edgecolor='white',lw=.8);a.set_yscale('log');a.set_ylim(.7,1500);a.set_yticks([1,10,100,1000],['1','10','100','1,000']);a.minorticks_off();a.set_title(f'{c}, {len(q)} outages',loc='left',fontsize=12,fontweight='medium')
ax[1].set_ylabel('Customers still out (each step is 10x)');ax[2].xaxis.set_major_locator(md.HourLocator([0,12]));ax[2].xaxis.set_major_formatter(md.DateFormatter('%b %-d\n%-I %p'))
f.subplots_adjust(hspace=.35);done(f,'1_every_outage','The biggest outages mostly began on the night of the storm','Each dot is one outage that was still active on Dec 23, placed at the time it started',M,top=.81,bot=.13)
# 2 size
b=[0,1,10,100,1e6];lab=['1','2 to 10','11 to 100','Over 100'];d['z']=pd.cut(d.customers_out,b,labels=lab)
f,ax=plt.subplots(1,3,figsize=(10,5),sharey=True)
for a,c in zip(ax,O):
    v=d[d.city==c].z.value_counts().reindex(lab);r=a.bar(lab,v,color=C[c],width=.62);a.bar_label(r,padding=3);a.set_title(c,loc='left',fontsize=12,fontweight='medium');a.tick_params(axis='x',labelsize=10);a.grid(axis='x',visible=False)
ax[0].set_ylim(0,70);ax[0].set_ylabel('Number of outages');ax[1].set_xlabel('Customers in the outage')
done(f,'2_outage_sizes','Over half of Bellevue\'s remaining outages hit just one customer','Active outages by number of customers affected',M,top=.73,bot=.2)
# 3 cause
cs=['Under investigation','Trees/vegetation','Equipment failure'];cc=['#c9c9c9','#008a17','#6a4ce2'];p=d.pivot_table(index='city',columns='cause',values='customers_out',aggfunc='sum').reindex(O)[cs].fillna(0)
f,a=plt.subplots(figsize=(10,4.8));l=np.zeros(3)
for k,col in zip(cs,cc):
    a.barh(O,p[k],left=l,color=col,height=.5,label=k,edgecolor='white',lw=2)
    for i,v in enumerate(p[k]):
        if v>200:a.text(l[i]+v/2,i,f'{int(v):,}',ha='center',va='center',color='white' if col=='#008a17' else '#191919')
    l+=p[k].values
a.invert_yaxis();a.grid(axis='y',visible=False);a.set_xlabel('Customers still out');a.xaxis.set_major_formatter('{x:,.0f}');a.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.02,1.0))
done(f,'3_outage_causes','Trees are the main known cause, but many are still being checked','Customers still out, by the cause PSE listed',M,top=.74,bot=.2,left=.15)
# 4 heights
T={'Issaquah':(352032,255462,121358,10503),'Sammamish':(582322,418404,149846,9370),'Bellevue':(808390,509014,163784,9859)};hl=['10 to 50 ft','50 to 100 ft','100 to 150 ft','150 ft or more'];ks='King County tree points, 2021 (laser scan, not checked on the ground)'
f,ax=plt.subplots(1,3,figsize=(10,5),sharey=True)
for a,c in zip(ax,O):
    t=T[c];v=np.array([t[0]-t[1],t[1]-t[2],t[2]-t[3],t[3]])/1000;r=a.bar(['10–50','50–100','100–150','150+'],v,color=C[c],width=.62);a.bar_label(r,fmt='%.0fk',padding=3);a.set_title(f'{c}, {t[0]:,} trees',loc='left',fontsize=12,fontweight='medium');a.grid(axis='x',visible=False);a.tick_params(axis='x',labelsize=10)
ax[0].set_ylim(0,390);ax[0].set_ylabel('Trees (thousands)');ax[1].set_xlabel('Tree height in feet')
done(f,'4_tree_heights','Bellevue has the most trees, Issaquah the biggest share of tall ones','Trees in each city by height',ks,top=.75,bot=.2)
# 5 type
E={'Issaquah':(216247,132752),'Sammamish':(222990,353128),'Bellevue':(321447,468008)}
f,a=plt.subplots(figsize=(10,4.8));x=np.arange(3)
for j,(n,col) in enumerate([('Likely evergreen','#008a17'),('Likely loses its leaves','#f2a600')]):
    r=a.bar(x+(j-.5)*.36,[E[c][j]/1000 for c in O],width=.34,color=col,label=n);a.bar_label(r,fmt='%.0fk',padding=3)
a.set_xticks(x,O);a.grid(axis='x',visible=False);a.set_ylabel('Trees (thousands)');a.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(-.02,1.0))
done(f,'5_tree_types','Issaquah is the only one of the three with mostly evergreens','Tree type estimated from laser scans. A few trees that fit neither type are left out',ks,top=.74,bot=.13)
# 6 weather, every 2nd hour
W={'Bellevue':([37.5,36.5,33.1,32.8,32.4,32.3,33.3,34.7,33.4,31.8],[0,.496,.882,.689,.22,.524,.303,.028,0,0],[8.5,21.7,26.2,21,19.7,33.6,34,27.7,20.1,17]),
'Issaquah':([38.1,36.7,33.6,33.2,32.5,32.3,33,34.8,34.9,33.5],[0,.469,.689,1.02,.799,.992,.441,.055,0,0],[4.9,15,13.2,12.3,7.6,20.1,30.9,33.1,20.4,22.1]),
'Sammamish':([36.9,36.3,33.3,32.9,32.3,32.3,32.9,33.3,33.8,31.5],[0,.413,.799,.882,.386,.689,.606,.744,0,0],[5.6,19.9,20.1,17.2,14.8,28.4,31.5,24.2,14.5,17.4])}
tm=pd.date_range('2026-12-20 10:00',periods=10,freq='2h')
f,ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
for i,(a,n) in enumerate(zip(ax,['Snow in that hour (inches)','Temperature (°F)','Wind gust (mph)'])):
    o=[1,0,2][i]
    for c in O:a.plot(tm,W[c][o],color=C[c],lw=2,marker='o',ms=5,label=c)
    a.set_title(n,loc='left',fontsize=12,fontweight='medium')
ax[1].axhline(32,color='#888',lw=1,ls='--');ax[1].text(tm[0],32.15,'Freezing',fontsize=10,color='#666')
ax[2].set_ylim(0);ax[0].set_ylim(0);ax[2].xaxis.set_major_formatter(md.DateFormatter('%-I %p'));ax[2].xaxis.set_major_locator(md.HourLocator(range(0,24,4)))
f.legend(*ax[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(.09,.875));f.subplots_adjust(hspace=.35)
done(f,'6_storm_weather','Temperatures sat just above freezing while the snow fell','Dec 20, 10 AM to Dec 21, 4 AM, one reading every two hours','Open-Meteo weather model at one point per city, not instruments',top=.79,bot=.09)
# 7 snow
f,a=plt.subplots(figsize=(10,4.8));pl=['Somerset (Bellevue)','Issaquah','Northeast Bellevue*','Pine Lake (Sammamish)'];r=a.barh(pl,[12,11,6,5],color=[C['Bellevue'],C['Issaquah'],C['Bellevue'],C['Sammamish']],height=.55);a.bar_label(r,fmt='%g in',padding=5);a.invert_yaxis();a.grid(axis='y',visible=False);a.set_xlabel('Snow (inches)')
done(f,'7_measured_snow','Somerset got more than twice as much snow as Pine Lake','Snow people reported from the Dec 20 storm. Color shows the city','KOMO, except *Emerald City Weather (unofficial). Reports were taken at different times',top=.8,bot=.2,left=.25)
f=None
# 8 elevation
L=[('Squak Mountain',1316,'Issaquah'),('Issaquah Highlands',817,'Issaquah'),('Somerset',663,'Bellevue'),('Sammamish City Hall',518,'Sammamish'),('Klahanie',440,'Sammamish'),('Crossroads',387,'Bellevue'),('Pine Lake',374,'Sammamish'),('Downtown Bellevue',171,'Bellevue'),('Downtown Issaquah',102,'Issaquah')]
f,a=plt.subplots(figsize=(10,6));r=a.barh([x[0] for x in L],[x[1] for x in L],color=[C[x[2]] for x in L],height=.6);a.bar_label(r,fmt='{:,.0f} ft',padding=5);a.invert_yaxis();a.grid(axis='y',visible=False);a.set_xlabel('Feet above sea level');a.legend([plt.Rectangle((0,0),1,1,color=C[c]) for c in O],O,frameon=False,loc='lower right')
done(f,'8_elevation','Issaquah has both the lowest and highest of these nine spots','Approximate height at one point in each neighborhood','Open-Meteo elevation data (about 300 ft squares)',top=.82,bot=.16,left=.22)
