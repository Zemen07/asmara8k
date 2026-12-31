import numpy as np,bpy,json,math
def quat(q): x,y,z,w=np.array(q).T; return np.stack([np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],1),np.stack([2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],1),np.stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1)],1)
def blend(P,W,J):
    """per-vertex 3x4 matrices for a pose"""
    M=quat(P['q']); t=np.array(P['p'])-np.einsum('bij,bj->bi',M,J); return np.einsum('vb,bij->vij',W,M),W@t
def skin(v,W,J,P): A,t=blend(P,W,J); return np.einsum('vij,vj->vi',A,v)+t
def unskin(x,W,J,P): A,t=blend(P,W,J); return np.linalg.solve(A,(x-t)[...,None])[...,0]
def mesh(name,v,f,uv=None,smooth=True):
    m=bpy.data.meshes.new(name); m.from_pydata([(a,-c,b) for a,b,c in np.asarray(v).tolist()],[],[tuple(int(i) for i in q) for q in f]); 
    if uv is not None: l=m.uv_layers.new(name='uv'); l.data.foreach_set('uv',np.asarray(uv,'f4').ravel())
    if smooth: m.polygons.foreach_set('use_smooth',[True]*len(m.polygons))
    o=bpy.data.objects.new(name,m); bpy.context.scene.collection.objects.link(o); return o
def co(o): a=np.empty(len(o.data.vertices)*3,'f4'); o.data.vertices.foreach_get('co',a); a=a.reshape(-1,3); return np.stack([a[:,0],a[:,2],-a[:,1]],1).astype(float)
def mat(name,col,rough=.5,metal=0,sss=0):
    m=bpy.data.materials.new(name); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(*col,1); b.inputs['Roughness'].default_value=rough; b.inputs['Metallic'].default_value=metal; return m
def studio(res=(900,900),samples=24):
    sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=samples; sc.cycles.use_denoising=True; sc.render.resolution_x,sc.render.resolution_y=res; w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.55,.65,.8,1); w.node_tree.nodes['Background'].inputs[1].default_value=.6; l=bpy.data.lights.new('s','SUN'); l.energy=3; l.angle=.02; o=bpy.data.objects.new('s',l); o.rotation_euler=(.9,.15,.7); sc.collection.objects.link(o); c=bpy.data.cameras.new('c'); co_=bpy.data.objects.new('c',c); sc.collection.objects.link(co_); sc.camera=co_; sc.view_settings.view_transform='AgX'
def shot(path,eye,at,lens=60):
    from mathutils import Vector
    c=bpy.context.scene.camera; T=lambda p:Vector((p[0],-p[2],p[1])); c.location=T(eye); c.rotation_euler=(T(at)-T(eye)).to_track_quat('-Z','Y').to_euler(); c.data.lens=lens; bpy.context.scene.render.filepath=path; bpy.ops.render.render(write_still=True)
