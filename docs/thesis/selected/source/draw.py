from pathlib import Path
from html import escape
import math
S=['''<svg xmlns="http://www.w3.org/2000/svg" width="1680" height="1160" viewBox="0 0 1680 1160">
<defs><linearGradient id="node" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#dbbdec"/><stop offset="1" stop-color="#e0efcd"/></linearGradient></defs>
<rect width="1680" height="1160" fill="white"/>''']
put=S.append
lav='#cfc6db';green='#c4d59f';yellow='#fff2cc';blue='#dae2f3';border='#4387ba';ink='#454545'
def box(x,y,w,h,c,r=14,stroke='none',d=False):
 put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}" stroke="{stroke}" stroke-width="2.6" stroke-dasharray="{"11 8" if d else "none"}"/>')
def t(x,y,label,size=33,b=True,italic=False):
 put(f'<text x="{x}" y="{y+size*.33}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-weight="{700 if b else 400}" font-size="{size}" font-style="{"italic" if italic else "normal"}" fill="#080808">{escape(label)}</text>')
def wire(*ps,arrow=True,d=False,color=ink,sw=2.7):
 pts=list(zip(ps[::2],ps[1::2]))
 def line(points):
  put('<polyline points="'+' '.join('%g,%g'%p for p in points)+f'" stroke="{color}" stroke-width="{sw}" fill="none" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{"9 7" if d else "none"}"/>')
 line(pts)
 if arrow:
  (x,y),(a,b)=pts[-1],pts[-2];angle=math.atan2(y-b,x-a);u,v=math.cos(angle),math.sin(angle);d=False
  line([(x-14*u-7*v,y-14*v+7*u),(x,y),(x-14*u+7*v,y-14*v-7*u)])
def dot(x,y,r=5,c=ink):
 put(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def net(x,y,w,h,ns,dims,bars=True):
 put('<g>');box(x,y,w,h,blue,29)
 cx=[x+30+(w-60)*i/(len(ns)-1) for i in range(len(ns))]
 layers=[[(a,y+h/2+(j-(n-1)/2)*(h-48)/(max(ns)-1)) for j in range(n)] for a,n in zip(cx,ns)]
 for A,B in zip(layers,layers[1:]):
  for a in A:
   for b in B:wire(*a,*b,arrow=False,color='#20232a',sw=1.65)
 for layer,k,width in zip(layers,cx,dims):
  for a,b in layer:put(f'<circle cx="{a}" cy="{b}" r="15.5" stroke="#59565c" stroke-width="2.1" fill="url(#node)"/>')
  t(k,y+h+24,str(width),26,False)
 if bars:
  for j,col in enumerate(['#e7e6e6','#d0cece','#afabab']):box(x+w,y+39+49*j,49+19*j,27,col,0)
 put('</g>')
def panel(x,y,w,h,a,c,size=34):
 box(x,y,w,h,c);t(x+w/2,y+h/2,a,size)
box(490,132,1100,861,'none',78,border,True)
panel(490,15,1100,85,'SA-DW-DQN Meta-Controller',lav,50)
box(56,116,395,397,'none',27,border,True)
panel(71,129,365,57,'Scene Encoder',lav,36)
t(253,219,'Window lengths: 3, 6, 12',27,False)
net(102,251,302,139,[3,4,3],[15,32,16],False)
panel(73,441,361,57,'Fusion: 16 + 40 = 56',green,30)
wire(327,391,327,439)
wire(253,116,253,58,488,58)
t(369,34,'Load trend',26,False)
wire(435,469,467,469,467,201,1095,201,arrow=False)
wire(1095,201,1095,314,1159,314)
wire(569,201,569,365,604,365);dot(569,201)
t(929,167,'Scene features (16) + Performance estimates (40)',27,False,True)
t(738,252,'Online Network',36);t(1293,252,'Target Network',36)
net(605,290,266,180,[3,4,4,3],[56,64,64,20])
net(1161,290,266,180,[3,4,4,3],[56,64,64,20])
wire(942,366,1159,366,d=True)
t(1042,338,'Sync',28,False,True)
wire(958,441,998,441,998,561);wire(1514,441,1541,441,1541,597,1287,597)
t(1058,497,'Q(s, ·)',29,False,True);t(1406,561,'4-step target',28,False,True)
panel(841,562,444,76,'Compute Loss',green,40)
wire(1063,639,1063,673,552,673,552,830,603,830)
t(787,646,'Backpropagation',25,False)
net(605,745,266,180,[3,4,4,3],[56,64,64,20])
t(737,712,'Updated Network',34)
wire(958,896,1093,896)
t(1023,861,'α C(R)',29,False,True)
panel(1044,710,364,69,'Planning Prior',yellow,34)
wire(1126,780,1126,862)
t(1156,818,'P',29,False,True)
dot(1126,896,32,ink);dot(1126,896,29,'white');t(1126,894,'+',47,False)
wire(1160,896,1340,896)
t(1251,861,'Q values',26,False,True)
panel(1342,854,213,83,'Action',green,43)
t(1447,819,'Adjacent levels',26,False)
wire(1566,101,1566,744,1410,744)
wire(1448,938,1448,1094,1250,1094)
panel(826,1053,421,85,'Environment','#9bbb59',44)
wire(1591,57,1644,57,1644,1119,1250,1119)
put('<g transform="translate(1613,576) rotate(-90)">');t(0,0,'Dynamic reward weights',28,False,True);put('</g>')
box(56,643,395,312,'none',8,'#2175ad',True)
panel(71,661,365,78,'Replay Buffer',yellow,39)
box(71,758,365,179,'none',0,'#849fba',True)
for i,(a,c) in enumerate([('State','#b474ae'),('Reward',lav),('Prior',green),('Horizon','#b68eb2')]):
 panel(80+i%2*176,768+i//2*83,170,75,a,c,31)
wire(253,642,253,515)
box(172,561,163,46,'white',0);t(253,585,'Mini-batch',29,False,True)
wire(825,1094,253,1094,253,957)
t(504,1064,'Training trajectories',30,False,True)
wire(253,1094,19,1094,19,212,55,212);dot(253,1094)
put('</svg>')
Path('图4-2_SA-DW-DQN.svg').write_text('\n'.join(S))
