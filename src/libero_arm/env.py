"""Custom LIBERO tabletop task. PiPER position servos accept six joint increments and an opening."""
import os,sys,json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image,ImageOps
os.environ.setdefault('MUJOCO_GL','egl')
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
LIB=Path(os.environ.get('LIBERO_REPO',Path.home()/'vla/LIBERO'))
sys.path.extend([str(LIB),str(Path(os.environ.get('LIBERO_SITE',Path.home()/'miniconda3/envs/turbovla/lib/python3.10/site-packages')))])
import mujoco as mj
from contextlib import contextmanager
@contextmanager
def render_context(m,h,w):
    renderer=mj.Renderer(m,h,w)
    try:yield renderer
    finally:
        renderer._mjr_context.free()
        renderer._gl_context.free()
from libero.libero.envs.bddl_base_domain import TASK_MAPPING
from libero.libero.envs.arenas import TableArena
from libero.libero.envs.object_states.base_object_states import ObjectState
from libero.libero.envs.bddl_utils import robosuite_parse_problem

PIPER=ROOT/'piper_ros/src/piper_description'
NAMES=['old-wrist','paired-both','all-objects']
ITEMS=['fish','pig','corn']
DESK=.90
R=.085
def vec(a):
    if isinstance(a,str):return a
    return ' '.join(map(str,np.atleast_1d(a)))
def node(parent,tag,**attrs):
    return ET.SubElement(parent,tag,{k:vec(v) for k,v in attrs.items()})
def art(body,kind,pos,size,color,**kw):
    return node(body,'geom',type=kind,pos=pos,size=size,rgba=color+' 1',contype=0,conaffinity=0,mass=0,group=1,**kw)
def camera(world,name,where,target,fov):
    z=np.subtract(where,target);z=z/np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    node(world,'camera',name=name,pos=where,xyaxes=np.r_[x,np.cross(z,x)],fovy=fov)
def add_arm(root,world,assets,high):
    urdf=ET.parse(PIPER/'urdf/piper_description.urdf')
    actuators=node(root,'actuator')
    bodies={}
    for link in urdf.findall('link'):
        name=link.get('name')
        if name=='dummy_link':continue
        mesh=PIPER/'meshes'/(name+'.STL')
        node(assets,'mesh',name=name,file=str(mesh))
        if name=='base_link':
            b=node(world,'body',name=name,pos=[0,0,DESK+.014])
        else:
            joint=next(j for j in urdf.findall('joint') if j.find('child').get('link')==name)
            org=joint.find('origin')
            b=node(bodies[joint.find('parent').get('link')],'body',name=name,pos=org.get('xyz'),euler=org.get('rpy'),gravcomp=1)
            if joint.get('type')!='fixed':
                lim=joint.find('limit')
                i=int(name[-1])
                finger=i>=7
                kp=[1500,1650,1200,350,330,180,2000,2000][i-1]
                kv=[35,38,25,5,5,3,11,11][i-1]
                force=10 if finger else 90
                node(b,'joint',name=name,type='slide' if finger else 'hinge',axis=joint.find('axis').get('xyz'),
                    range=[lim.get('lower'),lim.get('upper')],limited='true',damping=kv,armature=.004 if finger else .012)
                node(actuators,'position',name=name,joint=name,kp=kp,forcelimited='true',forcerange=[-force,force])
        bodies[name]=b
        color='.095 .12 .16' if name in ['base_link','link1','link4','link6','link7','link8','gripper_base'] else '.28 .35 .40'
        node(b,'geom',name=name,type='mesh',mesh=name,rgba=color+' 1',contype=2,conaffinity=1,
            mass=.7 if name=='base_link' else link.find('inertial/mass').get('value'),friction='1.8 .006 .001',condim=4,group=1)
    flange=bodies['gripper_base']
    node(flange,'camera',name='wrist',pos='.085 0 -.004',xyaxes='0 1 0 1 0 .09',fovy=64)
    node(flange,'site',name='tips',pos=[0,0,.123],rgba='0 0 0 0',size=.001)
    art(flange,'box',[.085,0,-.017],[.012,.042,.012],'.10 .15 .19')
    for s in (-1,1):
        art(flange,'cylinder',[.085,s*.023,-.004],[.007,.002],'.025 .05 .07')
    art(bodies['base_link'],'cylinder',[0,0,.004],[.065,.005],'.06 .14 .20')
    art(bodies['base_link'],'cylinder',[0,0,.010],[.062,.001],'.08 .65 .67')

def plate(world,name,pos):
    body=node(world,'body',name=name,pos=[*pos,DESK])
    node(body,'geom',name=name,type='cylinder',size=[R,.004],pos=[0,0,.004],rgba='.97 .96 .905 1',friction='1.1 .006 .001')
    for j in range(40):
        a=j*np.pi/20
        art(body,'capsule',[.082*np.cos(a),.082*np.sin(a),.008],[.0024,.0066],'.8 .85 .86',euler=[np.pi/2,0,a])
    if name=='goal':
        for a in [.76,-.81]:art(body,'box',[0,0,.00815],[.066,.006,.00014],'.025 .04 .07',euler=[0,0,a])
    return body

def build(dataset,high=False):
    arena=TableArena(table_full_size=(1.03,1.30,.045),table_offset=(0.,0.,DESK),
        xml=str(LIB/'libero/libero/assets/scenes/libero_tabletop_base_style.xml'),floor_style='dark',wall_style='dark-gray-plaster')
    root=ET.fromstring(arena.get_xml())
    for tag in ('compiler','visual','option'):
        if root.find(tag) is None:node(root,tag)
    root.find('compiler').attrib.update(angle='radian',eulerseq='XYZ')
    world=root.find('worldbody')
    assets=root.find('asset')
    root.find('option').attrib.update(timestep='.002',integrator='implicitfast',cone='elliptic',iterations='30')
    visual=root.find('visual')
    node(visual,'global',offwidth=1280 if high else 256,offheight=720 if high else 144)
    node(visual,'quality',offsamples=4 if high else 0,shadowsize=2048 if high else 512)
    node(visual,'headlight',ambient='.35 .35 .35',diffuse='.42 .42 .42',specular='.10 .10 .10')
    node(visual,'map',znear=.001)
    for light in world.findall('light'):world.remove(light)
    node(world,'light',pos='.65 -.6 2.15',dir='-.25 .46 -1',diffuse='.52 .50 .45',specular='.2 .2 .2',directional='true',castshadow='true' if high else 'false')
    node(world,'light',pos='-.4 .36 1.65',dir='.6 -.2 -1',diffuse='.26 .30 .36',castshadow='false')
    table=world.find("body[@name='table']")
    table.set('pos','.26 0 .8775')
    table.find("geom[@name='table_collision']").set('rgba','0 0 0 0')
    surface=table.find("geom[@name='table_visual']")
    surface.attrib.pop('material',None)
    surface.set('rgba','.76 .805 .79 1')
    art(world,'box',[0,0,DESK+.007],[.078,.637,.007],'.55 .37 .20')
    art(world,'box',[.26,0,DESK-.023],[.517,.652,.012],'.10 .18 .23')
    for s in (-1,1):
        art(world,'box',[.414,s*.585,DESK+.0002],[.343,.004,.0002],'.12 .21 .25')
    camera(world,'side',[1.04,-.015,1.495],[.32,0,1.065],41)
    camera(world,'report',[1.08,-.61,1.65],[.23,0,1.087],39)
    camera(world,'overhead',[.30,-.001,2.1],[.30,0,.90],41)
    add_arm(root,world,assets,high)
    plate(world,'goal',[.35,.2])
    if dataset<2:plate(world,'source',[.35,-.2])
    for k in (ITEMS if dataset==2 else ['fish']):toy(world,k,high)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

class PiperTabletop(TASK_MAPPING['libero_tabletop_manipulation']):
    """Specialize LIBERO's arena, initial states and actuation. Retain its BDDL goal evaluator."""
    def __init__(self,m,spec):
        self.m=m
        self.d=d=mj.MjData(m)
        self.spec=spec
        self.target=k=spec['object']
        self.parsed_problem=robosuite_parse_problem(str(ROOT/('task_'+k+'.bddl')))
        self.obj_body_id={n:m.body(n).id for n in (k,'goal')}
        self.sim=SimpleNamespace(data=SimpleNamespace(body_xpos=d.xpos,body_xquat=d.xquat))
        self.objects_dict={k:k}
        self.fixtures_dict={'goal':'goal'}
        self.object_states_dict={n:ObjectState(self,n,n=='goal') for n in (k,'goal')}
        self.place()
        d.qpos[:8]=spec['start']
        d.ctrl[:]=d.qpos[:8]
        for n,(x,y,a) in spec['items'].items():
            z=DESK+dict(fish=.024,pig=.03,corn=.019)[n]+(.008 if spec['dataset']<2 else 0)+.001
            d.joint(n).qpos[:]=[x,y,z,np.cos(a/2),0,0,np.sin(a/2)]
        mj.mj_forward(m,d)
        mj.mj_step(m,d,nstep=125)
        mj.mj_forward(m,d)
        self.initial=d.body(k).xpos.copy()
        self.startgap=self.distance()
        assert self.startgap>.16 and abs(self.initial[2]-DESK)<.05
        self.maxlift=0.
        self.grasped=False
        self.trace=[d.qpos.copy()]
    def get_object(self,name):return name
    def place(self):
        for name in ['goal','source']:
            if name in self.spec:self.m.body(name).pos[:2]=self.spec[name]
    def check_contact(self,a,b):
        ga,gb=self.m.geom(a).id,self.m.geom(b).id
        return any({c.geom1,c.geom2}=={ga,gb} for c in self.d.contact)
    def distance(self):
        return float(np.linalg.norm(self.d.body(self.target).xpos[:2]-self.spec['goal']))
    def step(self,action):
        self.place()
        m,d=self.m,self.d
        grip=action[6]*.0000005
        end=np.r_[d.qpos[:6]+action[:6],grip,-grip]
        start=d.ctrl.copy()
        end=np.clip(end,*m.jnt_range[:8].T)
        for t in range(1,6):
            d.ctrl[:]=start+(end-start)*t/5
            mj.mj_step(m,d,nstep=10)
            mj.mj_forward(m,d)
            self.trace.append(d.qpos.copy())
            self.maxlift=max(self.maxlift,d.body(self.target).xpos[2]-self.initial[2])
            if self.check_contact(self.target,'link7') and self.check_contact(self.target,'link8'):self.grasped=True
        assert np.isfinite(d.qpos).all() and abs(d.time-.25-(len(self.trace)-1)*.02)<1e-5
    def finish(self):
        self.place()
        for _ in range(35):
            mj.mj_step(self.m,self.d,nstep=10)
            self.trace.append(self.d.qpos.copy())
        mj.mj_forward(self.m,self.d)
        pos=self.d.body(self.target).xpos.copy()
        err=self.distance()
        on=bool(self._check_success())
        touching=self.check_contact(self.target,'goal')
        released=not any(self.check_contact(self.target,n) for n in ('link7','link8'))
        stable=np.linalg.norm(self.d.joint(self.target).qvel[:3])<.02
        return dict(x_mm=pos[0]*1000,y_mm=pos[1]*1000,z_mm=(pos[2]-DESK)*1000,
            distance_mm=err*1000,error_pct=100*err/(2*R),initial_mm=self.startgap*1000,
            travel_pct=100*err/self.startgap,radius_pct=100*err/R,grasped=self.grasped,lift_mm=self.maxlift*1000,
            plate_contact=touching,released=released,stable=bool(stable),libero_on=on,
            success=bool(on and released and stable and err<.05*2*R))
    def observe(self,renderer):
        self.place()
        mj.mj_forward(self.m,self.d)
        def snap(cam):
            renderer.update_scene(self.d,camera=cam)
            return Image.fromarray(renderer.render())
        wrist=snap('wrist')
        if self.spec['dataset']==0:return wrist
        im=Image.new('RGB',(224,224))
        for i,v in enumerate([wrist,snap('side')]):
            im.paste(ImageOps.pad(v,(224,112),method=Image.Resampling.LANCZOS),(0,i*112))
        return im

def toy(world,k,high):
    body=node(world,'body',name=k,pos=[.3,0,1])
    node(body,'freejoint',name=k)
    def ellipse(x,y,z,a,b,c,color,**kw):
        art(body,'ellipsoid',[x,y,z],[a,b,c],color,**kw)
    size=dict(fish=[.068,.021,.024],pig=[.049,.024,.030],corn=[.052,.019,.019])[k]
    node(body,'geom',type='box',name=k,size=size,rgba='0 0 0 0',mass=.058,friction='1.6 .005 .001',condim=4,solref='.006 1',group=3)
    if k=='fish':
        ellipse(0,0,0,.094,.024,.027,'.58 .70 .70')
        ellipse(-.005,0,.009,.087,.021,.020,'.22 .39 .43')
        ellipse(.062,0,0,.034,.023,.024,'.38 .54 .55')
        for s in (-1,1):
            ellipse(-.095,s*.011,0,.03,.013,.007,'.13 .29 .33',euler=[0,0,-s*.52])
            ellipse(.022,s*.025,-.003,.028,.011,.005,'.19 .32 .34',euler=[0,0,-s*.65])
            ellipse(.071,s*.018,.011,.006,.005,.006,'.94 .82 .45')
            ellipse(.072,s*.021,.013,.0038,.0038,.0038,'.025 .04 .05')
            if high:
                for x in np.linspace(-.055,.046,14):
                    ellipse(x,s*.013,.023-.008*(x/.06)**2,.0014,.002,.0016,'.70 .83 .82')
    elif k=='pig':
        pink='.92 .43 .34'
        ellipse(-.008,0,.004,.056,.029,.031,pink)
        ellipse(.039,0,.011,.03,.028,.029,'.97 .51 .41')
        ellipse(.067,0,.006,.012,.018,.012,'.82 .29 .29')
        for s in (-1,1):
            ellipse(.077,s*.007,.008,.002,.003,.003,'.23 .09 .09')
            ellipse(.052,s*.021,.023,.004,.004,.004,'.11 .06 .05')
            ellipse(.027,s*.022,.035,.01,.009,.017,pink,euler=[-s*.6,0,0])
            for x in (-.033,.027):ellipse(x,s*.014,-.02,.011,.009,.011,pink)
        ellipse(-.063,0,.015,.013,.005,.005,'.82 .29 .28')
    else:
        ellipse(0,0,0,.071,.021,.021,'.97 .61 .045')
        if high:
            for x in np.linspace(-.044,.056,14):
                r=.018*np.sqrt(1-(x/.069)**2)
                for a in np.arange(14)*np.pi/7:
                    ellipse(x,r*np.cos(a),r*np.sin(a),.004,.004,.004,'1 .76 .12')
        for s in (-1,1):
            ellipse(-.045,s*.009,0,.038,.015,.019,'.22 .53 .12',euler=[0,0,s*.27])
        ellipse(-.071,0,0,.016,.009,.01,'.37 .59 .17')
    return body
