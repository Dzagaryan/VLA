"""Report video from recorded physics states. No keyframe interpolation, no resetting the object."""
from env import *
import subprocess,math,time
from PIL import ImageDraw, ImageFont
from functools import lru_cache

W,H=1600,900
bg='#0e1e2b';ink='#f2f6f7';dim='#a1b5c3';mint='#5ee2c0';amber='#ffb268';blue='#7cb5fa'
names={'fish':'Рыба','pig':'Свинка','corn':'Кукуруза'}
modes={'trials':'OpenVLA  ·  LoRA','near':'OpenVLA  ·  близкий старт','guided':'OpenVLA  +  планировщик','adapted':'OpenVLA  +  регрессия в симуляции'}
@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-'+('Heavy' if bold else 'Regular')+'.ttf',size)
def num(x):return ('%.1f'%x).replace('.',',')
def loadclip(f):
    with np.load(f) as a:
        return json.loads(str(a['spec'])),json.loads(str(a['score'])),a['qpos']
def setup(ds):
    m=build(ds,True)
    m.stat.extent=1.28
    m.stat.center[:]=[.28,0,1.08]
    m.vis.map.znear=.005
    m.vis.map.zfar=12
    m.vis.map.shadowscale=1.4
    m.vis.map.shadowclip=1.4
    m.vis.headlight.ambient[:]=[.44,.45,.48]
    m.vis.headlight.diffuse[:]=[.31,.30,.29]
    m.geom_rgba[m.geom('table_visual').id]=[.52,.62,.65,1]
    m.geom_rgba[m.geom('goal').id]=[.90,.89,.83,1]
    return m

modes['gallery']=modes['adapted']
class Video:
    def __init__(self,m,r,file):
        self.mode=file.parent.name
        self.s,self.score,self.q=loadclip(file)
        self.e=PiperTabletop(m,self.s)
        self.m=m;self.r=r
        self.seconds=(len(self.q)-1)/50
        self.obj=self.s['object']
        self.goal=np.array(self.s['goal'])
        self.guided=self.mode in ('adapted','guided','gallery')
        self.objpos=[];self.tips=[]
        for pose in self.q:
            self.e.d.qpos[:]=pose
            mj.mj_forward(m,self.e.d)
            self.objpos.append(self.e.d.body(self.obj).xpos.copy())
            self.tips.append(self.e.d.site('tips').xpos.copy())
        self.objpos=np.stack(self.objpos)
        self.tips=np.stack(self.tips)
        np.testing.assert_allclose(self.objpos[-1,:2]*1000,[self.score['x_mm'],self.score['y_mm']],atol=1.e-6)
        self.start=self.objpos[0,:2]
    def camera(self,t):
        cam=mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.type=mj.mjtCamera.mjCAMERA_FREE
        blend=lambda a,b:.5-.5*np.cos(np.clip((t-a)/(b-a),0,1)*np.pi)
        u=blend(0,.27)-blend(.77,1)
        if not self.guided:u*=.45
        cam.lookat[:]=[.23+.125*u,0,1.105-.120*u]
        cam.azimuth=153+44*t
        cam.elevation=-27-11*u
        cam.distance=1.26-.415*u
        return cam
    def frame(self,j):
        i=min(j*2,len(self.q)-1)
        t=i/(len(self.q)-1)
        pose=self.q[i]
        self.e.d.qpos[:]=pose
        mj.mj_forward(self.m,self.e.d)
        self.r.update_scene(self.e.d,camera=self.camera(t))
        frame=Image.new('RGB',(W,H),bg)
        frame.paste(Image.fromarray(self.r.render()),(0,98))
        draw=ImageDraw.Draw(frame)
        def txt(x,y,s,size=22,c=ink,b=False,align='lt'):draw.text((x,y),s,font=font(size,b),fill=c,anchor=align)
        def line(a,b,color='#2b4151',width=2):draw.line([a,b],fill=color,width=width)
        def dot(p,r,c,fill=True):
            x,y=p
            draw.ellipse([x-r,y-r,x+r,y+r],fill=c if fill else None,outline=c,width=2)
        def xy(p):return (int(1440+340*p[1]),int(212+340*p[0]))
        def trace(v,color,width):
            if i>=1:draw.line([xy(p) for p in v[:i+1:2]]+[xy(v[i])],fill=color,width=width,joint='curve')
        key=self.s['id']
        status=self.score['success']
        ac=mint if status else amber
        txt(38,23,'LIBERO    /    PiPER',22,mint,True)
        txt(38,57,'НАБОР  0'+str(self.s['dataset']+1)+'    ·    '+('D405' if self.s['dataset']==0 else 'D405 + D435'),17,dim,True)
        txt(394,33,'Перенос на тарелку   /   '+names[self.obj],31,ink,True)
        txt(1560,26,modes[self.mode],24,blue,True,'rt')
        txt(1560,61,'ПОПЫТКА   '+key.upper(),16,dim,True,'rt')
        txt(1306,133,'ВИД СВЕРХУ',17,dim,True)
        draw.rounded_rectangle((1306,173,1574,453),radius=15,fill='#172e3c')
        for k in range(-3,4):
            line((1440+k*34,190),(1440+k*34,435),'#223c4c',1)
        for k in range(7):
            line((1320,212+k*34),(1560,212+k*34),'#223c4c',1)
        dot(xy(self.goal),29,mint,False)
        dot(xy(self.goal),3,mint)
        dot(xy(self.start),8,dim,False)
        trace(self.tips,blue,3)
        trace(self.objpos,amber,4)
        dot(xy(self.tips[i]),5,blue)
        dot(xy(self.objpos[i]),7,amber)
        for n,(label,c) in enumerate([('Захват',blue),('Предмет',amber),('Тарелка',mint)]):
            dot((1315,480+28*n),5,c);txt(1333,471+28*n,label,18,ink)
        line((1306,570),(1574,570))
        txt(1306,597,'ДО ЦЕНТРА ТАРЕЛКИ',16,dim,True)
        dist=np.linalg.norm(self.objpos[i,:2]-self.goal)*1000
        txt(1305,630,num(dist)+' мм',42,ink,True)
        txt(1306,694,'Порог  <  8,5 мм',21,dim)
        if t>=.985:
            draw.rounded_rectangle([1306,742,1574,793],radius=10,fill=ac)
            txt(1440,766,'ПОПАДАНИЕ' if status else 'ПРОМАХ',20,bg,True,'mm')
        else:
            txt(1306,756,'Высота подъёма  '+num(max(0,(self.objpos[i,2]-self.objpos[0,2])*1000))+' мм',18,ink)
        line((36,854),(1202,854),'#354958',5)
        line((36,854),(36+int(1166*t),854),mint,5)
        dot((36+int(1166*t),854),6,mint)
        txt(1562,853,num(i/50)+'   /   '+num(self.seconds)+' с',22,ink,True,'rm')
        return frame

def encode(video,dest):
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r','25','-i','-',
        '-an','-vcodec','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for j in range(len(video.q)//2+1):
        rgb=video.frame(j).tobytes()
        proc.stdin.write(rgb)
    for _ in range(35):proc.stdin.write(rgb)
    proc.stdin.close()
    assert proc.wait()==0

if __name__=='__main__':
    dest=Path('movies');dest.mkdir(exist_ok=True)
    by_ds={}
    for arg in sys.argv[2:]:
        p=Path(arg)
        s,_,_=loadclip(p)
        by_ds.setdefault(s['dataset'],[]).append(p)
    for ds,paths in by_ds.items():
        m=setup(ds)
        with render_context(m,720,1280) as renderer:
            for path in paths:
                clip=Video(m,renderer,path)
                if sys.argv[1]=='preview':
                    for j in [0,110,155,300]:
                        clip.frame(j).resize((960,540),Image.Resampling.LANCZOS).save(dest/(path.stem+f'_{j}.jpg'),quality=92)
                else:
                    f=dest/(path.stem+'.mp4')
                    if f.exists():continue
                    start=time.time()
                    clip.frame(121).resize((800,450),Image.Resampling.LANCZOS).save(f.with_suffix('.jpg'),quality=91)
                    encode(clip,f.with_suffix('.part.mp4'))
                    f.with_suffix('.part.mp4').replace(f)
                    print('VIDEO',f,round(time.time()-start,1),flush=True)
