import gpu_guard
from pipeline import *
import tkinter as tk
from PIL import ImageTk
import sys,time,traceback

BG='#0c1015'
PANEL='#151c23'
FG='#eff4f7'
DIM='#9aaeba'
MINT='#74ebc4'
FONT='Microsoft YaHei UI'
MODES={'neural':'神经重建','raw':'原始采样','bilateral':'双边滤波','spatial':'单帧网络',
       'reference':'参考累积','error':'误差热图','direct':'直接光','indirect':'间接光',
       'normal':'法线','depth':'深度','albedo':'反照率','history':'历史权重',
       'motion':'运动向量','svgf':'SVGF'}
MODELS={'TensorRT':'TensorRT · FP16','Torch':'PyTorch · FP16','CNN':'基础 CNN','UNet':'U-Net','F':'轻量 U-Net','G':'分离光照 U-Net'}
HOME=[0,2.36,5.74,0,-.14,-1,0,0]

class Viewer:
    def __init__(self,root):
        self.root=root
        root.title('NeuralGI   /   光照重建实验室')
        root.configure(bg=BG)
        root.geometry(f'{min(1296,root.winfo_screenwidth()-48)}x{min(830,root.winfo_screenheight()-90)}')
        root.minsize(940,610)
        self.pipe=Pipeline()
        self.pipe.optimized=True
        try:self.pipe.select('TensorRT')
        except (OSError,RuntimeError) as e:
            print(e)
            MODELS.pop('TensorRT',None)
        self.tour=False
        self.pose=HOME.copy()
        self.rect=(0,0,1,1)
        self.width=640
        self.mode='neural'
        self.split=.36
        self.compare=True
        self.temporal=True
        self.animate=False
        self.zoom=False
        self.spp=1
        self.left='raw'
        self.keys=set()
        self.mouse=(.6,.5)
        self.controls=[]
        self.drag=None
        self.clock=time.perf_counter()
        self.fps=0
        self.times=np.zeros(5)
        self.screen=tk.Canvas(root,bg=BG,highlightthickness=0)
        self.screen.pack(fill='both',expand=True)
        root.bind('<KeyPress>',self.key)
        root.bind('<KeyRelease>',lambda e:self.keys.discard(e.keysym.lower()))
        root.bind('<FocusOut>',lambda e:self.keys.clear())
        self.screen.bind('<ButtonPress-1>',self.click)
        self.screen.bind('<B1-Motion>',self.move)
        self.screen.bind('<Motion>',self.cursor)
        self.screen.bind('<MouseWheel>',lambda e:self.walk(.22*np.sign(e.delta),0))
        self.screen.bind('<ButtonRelease-1>',lambda e:setattr(self,'drag',None))
        self.tick_id=0

    def cycle(self):
        names=list(MODELS)
        self.pipe.select(names[(names.index(self.pipe.backend)+1)%len(names)])

    def toggle_gru(self):
        if self.pipe.use_fast:
            self.pipe.optimized=False
        elif self.pipe.recurrent and self.pipe.backend=='TensorRT':
            self.pipe.recurrent=False
            self.pipe.optimized=True
        else:
            self.pipe.recurrent=not self.pipe.recurrent
        self.pipe.reset()
        self.temporal=True

    def key(self,e):
        k=e.keysym.lower()
        if k in self.keys:return
        self.keys.add(k)
        if k=='escape':self.root.destroy()
        elif k=='r':self.reset()
        elif k=='space':self.animate=not self.animate
        elif k=='tab':self.compare=not self.compare
        elif k=='t':self.temporal=not self.temporal
        elif k=='z':self.zoom=not self.zoom
        elif k=='m':self.cycle()
        elif k=='g':self.toggle_gru()
        elif k=='p':self.tour=not self.tour
        elif k in ('1','2','3','4'):self.mode=list(MODES)[int(k)-1]

    def reset(self):
        self.tour=False
        self.pose=HOME.copy()
        self.animate=False
        self.pipe.reset()

    def walk(self,f,r):
        p=self.pose
        s,c=math.sin(p[3]),math.cos(p[3])
        p[0]=max(-3.35,min(3.35,p[0]+s*f+c*r))
        p[2]=max(2.15,min(5.92,p[2]-c*f+s*r))

    def cursor(self,e):
        x,y,w,h=self.rect
        self.mouse=((e.x-x)/w,(e.y-y)/h)

    def click(self,e):
        for x,y,w,h,fn in self.controls:
            if x<=e.x<=x+w and y<=e.y<=y+h:
                fn()
                return
        self.cursor(e)
        u,v=self.mouse
        if 0<=u<=1 and 0<=v<=1:
            self.drag=('split' if self.compare and abs(u-self.split)<.04 else 'camera',e.x,e.y)

    def move(self,e):
        self.cursor(e)
        if not self.drag:return
        kind,x,y=self.drag
        if kind=='split':self.split=max(.05,min(.95,self.mouse[0]))
        else:
            self.pose[3]-=(e.x-x)*.003
            self.pose[4]=max(-1.2,min(1.2,self.pose[4]+(e.y-y)*.003))
        self.drag=(kind,e.x,e.y)

    def update(self,dt):
        p=self.pose
        speed=dt*1.7
        axis=lambda a,b:int(a in self.keys)-int(b in self.keys)
        self.walk(speed*axis('w','s'),speed*axis('d','a'))
        p[1]=min(4,max(.48,p[1]+speed*axis('e','q')))
        p[5]=min(2.55,max(-2.55,p[5]+speed*axis('right','left')))
        if self.animate:p[6]=.35+.65*math.sin(time.perf_counter()*1.6)
        if self.tour:
            t=time.perf_counter()*.62
            p[0]=1.4*math.sin(t)
            p[3]=-.18*p[0]
            p[5]=1.65*math.cos(t*.7)
            p[6]=.35+.65*math.sin(t*2)

    def text(self,x,y,s,size=10,color=FG,bold=False,anchor='w'):
        self.screen.create_text(x,y,text=s,fill=color,anchor=anchor,
            font=(FONT,-size,'bold' if bold else 'normal'))

    def box(self,x,y,w,h,color):
        self.screen.create_rectangle(x,y,x+w,y+h,fill=color,outline='')

    def button(self,x,y,w,h,title,on,fn):
        self.box(x,y,w,h,'#22443f' if on else '#202932')
        if on:self.box(x,y,3,h,MINT)
        self.text(x+w/2,y+h/2,title,13,MINT if on else FG,on,'center')
        self.controls.append((x,y,w,h,fn))

    def draw(self,views):
        c=self.screen
        c.delete('all')
        self.controls=[]
        W,H=c.winfo_width(),c.winfo_height()
        side=W-267
        self.box(20,20,6,27,MINT)
        self.text(37,32,'NeuralGI',24,FG,True)
        self.text(167,34,'光照重建实验室',14,DIM)
        self.button(310,17,181,32,MODELS[self.pipe.backend]+'   ›',True,self.cycle)
        self.button(501,17,143,32,'轻量时域融合' if self.pipe.use_fast else 'ConvGRU' if self.pipe.recurrent else '显式重投影',self.temporal,self.toggle_gru)
        self.button(654,17,108,32,'停止巡游' if self.tour else '自动巡游',self.tour,lambda:setattr(self,'tour',not self.tour))
        self.text(W-22,34,f'{self.fps:.1f}  FPS',15,MINT,True,'e')
        self.box(side,67,247,H-88,PANEL)
        x=side+14
        row=min(39,(H-306)//10)
        self.text(x,88,'01    输出视图',14,FG,True)
        def setval(k,v):return lambda:setattr(self,k,v)
        for i,(key,label) in enumerate(MODES.items()):
            if self.pipe.backend in ('CNN','UNet','F') and key in ('direct','indirect'):label='原始'+label
            self.button(x+i%2*112,109+i//2*row,107,row-4,label,self.mode==key,setval('mode',key))
        y=109+7*row
        self.text(x,y+18,'02    对比与运动',14,FG,True)
        for i,(key,label) in enumerate([('compare','分屏对比'),('temporal','时域复用'),('animate','物体运动'),('zoom','局部放大')]):
            val=getattr(self,key)
            self.button(x+i%2*112,y+38+i//2*row,107,row-4,label,val,setval(key,not val))
        y+=38+2*row
        options=['raw','bilateral','svgf','spatial','reference']
        self.button(x,y,219,row-4,'左侧  ·  '+MODES[self.left]+'     ›',False,setval('left',options[(options.index(self.left)+1)%len(options)]))
        y+=row
        self.text(x,y+19,'03    渲染设置',14,FG,True)
        for i,w in enumerate([640,960,1280,1920]):
            self.button(x+i*56,y+37,51,28,str(w*9//16)+'p',self.width==w,setval('width',w))
        self.button(x,y+71,107,28,f'{self.spp} SPP    ›',False,setval('spp',1 if self.spp==8 else self.spp*2))
        self.button(x+112,y+71,107,28,'双箱' if self.pose[7]==4 else f'展厅 {self.pose[7]+1}   ›',False,lambda:self.pose.__setitem__(7,(self.pose[7]+1)%5))
        self.button(x,y+105,219,30,'复位相机与光源    R',False,self.reset)
        area=side-40
        w=min(area,(H-218)*16//9)
        h=w*9//16
        x=20+(area-w)//2
        y=67+(H-218-h)//2
        self.rect=x,y,w,h
        self.box(20,67,area,H-218,'#10151a')
        rgb=mapped(views,self.mode)
        if self.compare:
            rgb=rgb.clone()
            cut=int(self.width*self.split)
            rgb[:,:cut]=mapped(views,self.left)[:,:cut]
        pic=image(rgb).resize((w,h),Image.Resampling.BILINEAR)
        u,v=self.mouse
        if self.zoom and 0<u<1 and 0<v<1:
            a,b=int(w*u),int(h*v)
            pic.paste(pic.crop((a-32,b-32,a+32,b+32)).resize((192,192),Image.Resampling.NEAREST),(a-96,b-96))
        self.photo=ImageTk.PhotoImage(pic)
        c.create_image(x,y,image=self.photo,anchor='nw')
        if self.compare:
            cut=x+int(w*self.split)
            self.box(cut-1,y,2,h,MINT)
            self.box(cut-15,y+h//2-14,30,28,MINT)
            self.text(cut,y+h//2,'↔',19,BG,True,'center')
            self.box(x+10,y+10,102,29,BG)
            self.text(x+61,y+24,MODES[self.left],13,FG,True,'center')
        self.box(x+w-112,y+10,102,29,BG)
        self.text(x+w-61,y+24,MODES[self.mode],13,MINT,True,'center')
        if 'reference' in views:
            self.box(x+10,y+h-39,205,29,BG)
            self.text(x+20,y+h-25,f'参考累积   {self.pipe.count} / 512 SPP',13,MINT)
        y=H-137
        self.box(20,y,area,75,PANEL)
        for i,(label,t) in enumerate(zip(['光线采样','特征提取','网络推理','时域合成','辅助视图'],self.times)):
            a=34+i*area//5
            self.text(a,y+17,label,12,DIM)
            self.text(a,y+42,f'{t:.2f} ms',17,FG,True)
            self.box(a,y+61,area//5-28,3,'#303843')
            self.box(a,y+61,(area//5-28)*t/max(.01,max(self.times)),3,MINT)
        self.text(20,H-34,'WASD 移动    Q/E 升降    拖动画面转向    拖动竖线对比    ← → 移灯    空格 动画    Z 放大',13,DIM)

    def tick(self):
        now=time.perf_counter()
        dt=max(.001,now-self.clock)
        self.clock=now
        self.update(min(.08,dt))
        ref=self.mode in ('reference','error') or self.compare and self.left=='reference'
        aux=self.mode in ('motion','svgf') or self.compare and self.left=='svgf'
        v=self.pipe.frame(self.width,self.pose,self.temporal,ref,self.spp,aux)
        t=np.array(self.pipe.timing())
        self.times=self.times*.85+t*.15 if self.tick_id else t
        if self.tick_id>1:self.fps=self.fps*.9+.1/dt
        self.draw(v)
        self.tick_id+=1
        self.root.after(max(1,int(16-(time.perf_counter()-now)*1000)),self.tick)

def main():
    C.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    def fail(*args):
        traceback.print_exception(*args)
        root.destroy()
        raise SystemExit(1)
    root.report_callback_exception=fail
    ui=Viewer(root)
    if '--test' in sys.argv:
        root.geometry('1130x720')
        root.update()
        for k in MODES:
            ui.mode=k
            views=ui.pipe.frame(640,ui.pose,True,True,aux=True)
            ui.draw(views)
            root.update()
        for name in MODELS:
            ui.pipe.select(name)
            for _ in range(2):
                ui.update(.01)
                views=ui.pipe.frame(640,ui.pose,reference=True,aux=True)
                assert views['neural'].isfinite().all()
        for index,attr,expected in [(-8,'left',['bilateral','svgf','spatial','reference','raw']),
                                    (-3,'spp',[2,4,8,1])]:
            for value in expected:
                ui.draw(views)
                ui.controls[index][-1]()
                assert getattr(ui,attr)==value,(attr,value,getattr(ui,attr))
        ui.left='raw'
        ui.pose[7]=4
        ui.mode='reference'
        ui.draw(ui.pipe.frame(640,ui.pose,True,True,8))
        ui.reset()
        ui.pipe.select(next(iter(MODELS)))
        assert ui.pipe.use_fast
        for mode in ('explicit','gru','fast'):
            ui.toggle_gru()
            assert ('fast' if ui.pipe.use_fast else 'gru' if ui.pipe.recurrent else 'explicit')==mode
            for _ in range(2):
                assert ui.pipe.frame(640,ui.pose)['neural'].isfinite().all()
        for width in (960,1280,1920,640):
            for spp in (1,2,4,8) if width==640 else (1,):
                v=ui.pipe.frame(width,ui.pose,spp=spp)
                assert torch.equal(v['spatial'],v['neural'])
                v=ui.pipe.frame(width,ui.pose,spp=spp)
                assert v['history'].max()>0 and v['neural'].isfinite().all()
        gpu_guard.verify()
        ui.tour=True
        ui.mode='neural'
        ui.tick()
        def check_ui():
            x,y,w,h=ui.rect
            c=ui.screen
            c.event_generate('<ButtonPress-1>',x=int(x+w*.36),y=y+55)
            c.event_generate('<B1-Motion>',x=x+w//2,y=y+55)
            c.event_generate('<ButtonRelease-1>')
            assert abs(ui.split-.5)<.01
            bx,by,bw,bh,_=ui.controls[4]
            c.event_generate('<ButtonPress-1>',x=bx+bw//2,y=by+bh//2)
            assert ui.mode=='raw'
            ui.reset()
            ui.keys.update(["w","right"])
            ui.update(.05)
            assert ui.pose[2]<HOME[2] and ui.pose[5]>HOME[5]
            ui.reset()
            assert ui.pipe.old is None and ui.pose==HOME
            print(len(MODES),'views',list(MODELS),'split drag, mode switch, Fusion / explicit / ConvGRU tour OK',ui.fps,flush=True)
            root.destroy()
        root.after(2300,check_ui)
    else:
        root.after(80,ui.tick)
    try:root.mainloop()
    finally:ui.pipe.close()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
