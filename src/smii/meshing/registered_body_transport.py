"""Native ROM transport to an independently authorized body.

JMD/DASHI integration of existing P1 common-chart and moving-anchor owners.
The supplied common chart is a registration input, not a nearest-neighbour
anatomical inference. Single globally covered chart, numerical bounds only.
"""
from dataclasses import dataclass
import numpy as np
from shapely.geometry import Point,Polygon
from shapely.strtree import STRtree
from .body_cloth_map import BodyClothMap
from .common_refinement import build_common_refinement,_bary
from .material_geometry import triangles,frame,deformation_stretches


@dataclass(frozen=True)
class RegisteredBodyTransport:
    native_vertices: np.ndarray
    native_faces: np.ndarray
    target_vertices: np.ndarray
    target_faces: np.ndarray
    anchors: BodyClothMap
    overlay: object
    provenance: str
    max_offset_m: float
    max_pose_offset_m: float
    min_stretch: float
    max_stretch: float

    @classmethod
    def bind(cls,native_vertices,native_faces,target_vertices,target_faces,
             native_uv,target_uv,*,chart_id,provenance,max_offset_m,
             min_stretch,max_stretch,max_pose_offset_m=None,max_nodes=100000,max_pairs=1000000):
        max_pose_offset_m=max_offset_m if max_pose_offset_m is None else max_pose_offset_m
        if (not isinstance(provenance,str) or not provenance.strip()
                or not np.isfinite([max_offset_m,max_pose_offset_m,min_stretch,max_stretch]).all()
                or min(max_offset_m,max_pose_offset_m)<0 or not 0<min_stretch<=1<=max_stretch):
            raise ValueError("explicit registered body bounds and provenance required")
        v=np.array(native_vertices,dtype=float,copy=True)
        f=np.array(native_faces,copy=True)
        x=np.array(target_vertices,dtype=float,copy=True)
        g=np.array(target_faces,copy=True)
        a=triangles(v,f)
        if not frame(a)[-1].all() or not frame(triangles(x,g))[-1].all():
            raise ValueError("singular registered body reference")
        overlay=build_common_refinement(native_uv,f,target_uv,g,chart_id=chart_id,
            max_nodes=max_nodes,max_pairs=max_pairs,backend="sparse")
        if len(v)!=len(overlay.source_uv) or len(x)!=len(overlay.target_uv):
            raise ValueError("registration chart carrier mismatch")
        from ..garment.cut_domain import materialize_cut_domain
        from ..garment.joint_metric import planar_embedding
        for geom,faces,coords in ((v,f,overlay.source_uv),(x,g,overlay.target_uv)):
            domain=materialize_cut_domain(geom,faces,[])
            if len(domain.charts)!=1 or not planar_embedding(domain.charts[0],coords[domain.charts[0].source_vertex_ids]):
                raise ValueError("registered chart is not a strict embedded disk")
        # Exact-in-model material addresses from the declared chart, never
        # closest points in 3D. Shared-edge ties use the lowest face ID.
        uv=overlay.source_uv[f]
        tree=STRtree([Polygon(t) for t in uv])
        ids=[]; weights=[]; residual=[]
        for p,y in zip(overlay.target_uv,x):
            possible=sorted(map(int,tree.query(Point(p))))
            found=None
            for i in possible:
                w=_bary(uv[i],p[None])[0]
                if np.min(w)>=-1e-12 and np.max(w)<=1+1e-12:
                    w=np.clip(w,0,1); w/=w.sum()
                    found=(i,w)
                    break
            if found is None:
                raise ValueError("target vertex lacks registered chart address")
            i,w=found
            e,h,n,area,_=frame(a[i:i+1])
            delta=y-w@a[i]
            if np.linalg.norm(delta)>max_offset_m:
                raise ValueError("registered reference offset exceeds bound")
            r=np.linalg.solve(np.column_stack((e[0],h[0],n[0]/area[0])),delta)
            ids.append(i); weights.append(w); residual.append(r)
        anchors=BodyClothMap.bind(v,f,x,np.array(ids),np.array(weights),
                                  np.array(residual),tolerance_m=1e-9)
        if not np.allclose(anchors.scalar(overlay.source_uv),overlay.target_uv,rtol=0,atol=1e-10):
            raise ValueError("registered material address readback refused")
        # Compare both physical P1 surfaces over each actual overlay cell.
        # Norm of their affine difference attains its maximum at a vertex.
        for i,j,bs,bt in overlay.cells:
            if np.max(np.linalg.norm(bs@v[f[i]]-bt@x[g[j]],axis=1))>max_offset_m:
                raise ValueError("registered whole-chart reference offset exceeds bound")
        for z in (v,f,x,g):
            z.setflags(write=False)
        return cls(v,f,x,g,anchors,overlay,provenance,float(max_offset_m),float(max_pose_offset_m),
                   float(min_stretch),float(max_stretch))

    def validate_native(self,vertices,faces):
        if not np.array_equal(vertices,self.native_vertices) or not np.array_equal(faces,self.native_faces):
            raise ValueError("registered transport source changed")

    def pose(self,posed):
        y=self.anchors.geometry(posed)
        self.verify_pose(posed,y)
        return y

    def verify_pose(self,posed,y):
        stretches=deformation_stretches(self.target_vertices,y,self.target_faces)
        if (np.min(stretches)<self.min_stretch or np.max(stretches)>self.max_stretch):
            raise ValueError("registered target pose outside declared stretch bounds")
        error=0.
        for i,j,bs,bt in self.overlay.cells:
            error=max(error,float(np.max(np.linalg.norm(
                bs@posed[self.native_faces[i]]-bt@y[self.target_faces[j]],axis=1))))
        if error>self.max_pose_offset_m:
            raise ValueError("registered whole-chart posed offset exceeds bound")
        return error

    def proxy(self,values):
        """Nodal kinematic sensitivity only, never an integrated physical load."""
        return self.anchors.scalar(values)

    def evidence(self):
        from ..garment.history_physics import carrier_digest
        return {"scope":"declared common-chart moving-anchor registration",
                "chart_id":self.overlay.chart_id,"provenance":self.provenance,
                "native_carrier_sha256":carrier_digest(self.native_vertices,self.native_faces),
                "target_carrier_sha256":carrier_digest(self.target_vertices,self.target_faces),
                "max_reference_offset_m":self.max_offset_m,
                "max_pose_offset_m":self.max_pose_offset_m,
                "target_stretch_bounds":[self.min_stretch,self.max_stretch],
                "promotion":0}


@dataclass(frozen=True)
class RegisteredBodyAtlas:
    """Glue independently registered charts by actual shared vertex IDs.

    All source and target faces must occur exactly once in the supplied
    patch roster. A shared vertex must have compatible reopened values;
    retain a canonical occurrence, never average away a disagreement.
    """
    native_vertices: np.ndarray
    native_faces: np.ndarray
    target_vertices: np.ndarray
    target_faces: np.ndarray
    patches: tuple
    geometry_tolerance_m: float
    proxy_tolerance: float
    min_stretch: float
    max_stretch: float

    @classmethod
    def bind(cls,native_vertices,native_faces,target_vertices,target_faces,patches,
             *,geometry_tolerance_m,proxy_tolerance,min_stretch,max_stretch):
        v=np.array(native_vertices,dtype=float,copy=True)
        f=np.array(native_faces,copy=True)
        x=np.array(target_vertices,dtype=float,copy=True)
        g=np.array(target_faces,copy=True)
        if (not frame(triangles(v,f))[-1].all() or not frame(triangles(x,g))[-1].all()
                or not np.isfinite([geometry_tolerance_m,proxy_tolerance,min_stretch,max_stretch]).all()
                or min(geometry_tolerance_m,proxy_tolerance)<0
                or not 0<min_stretch<=1<=max_stretch):
            raise ValueError("invalid registered atlas policy")
        seen_s=set(); seen_t=set(); names=set(); bound=[]
        addresses={}
        for source_ids,target_ids,patch in patches:
            if not isinstance(patch,RegisteredBodyTransport):
                raise ValueError("atlas requires actual registered chart objects")
            def reopen(ids,faces,vertices,local_faces,local_vertices,seen):
                ids=np.asarray(ids)
                if (ids.ndim!=1 or ids.dtype.kind not in "iu" or not len(ids)
                        or ids.min()<0 or ids.max()>=len(faces)
                        or len(set(ids))!=len(ids) or seen.intersection(ids)):
                    raise ValueError("atlas face ownership changed or duplicated")
                nodes=np.unique(faces[ids])
                if (not np.array_equal(vertices[nodes],local_vertices)
                        or not np.array_equal(np.searchsorted(nodes,faces[ids]),local_faces)):
                    raise ValueError("atlas ordered patch incidence mismatch")
                seen.update(map(int,ids))
                nodes.setflags(write=False)
                return nodes
            a=reopen(source_ids,f,v,patch.native_faces,patch.native_vertices,seen_s)
            b=reopen(target_ids,g,x,patch.target_faces,patch.target_vertices,seen_t)
            name=patch.overlay.chart_id
            if name in names:
                raise ValueError("duplicate registered chart identity")
            names.add(name)
            # Compare actual global source coefficient stencils, not just
            # equality for a convenient scalar observation. This pays
            # every P1 scalar at the shared target vertex independently
            # of which proxy field happens to be sampled later.
            for k,node in enumerate(b):
                ids=a[patch.native_faces[patch.anchors.face_ids[k]]]
                weights=patch.anchors.barycentric[k]
                stencil={int(i):float(w) for i,w in zip(ids,weights) if w!=0}
                old=addresses.setdefault(int(node),stencil)
                if any(abs(old.get(i,0.)-stencil.get(i,0.))>1e-12 for i in old.keys()|stencil.keys()):
                    raise ValueError("registered atlas shared material address disagreement")
            bound.append((a,b,patch))
        if (seen_s!=set(range(len(f))) or seen_t!=set(range(len(g)))
                or set(f.ravel())!=set(range(len(v))) or set(g.ravel())!=set(range(len(x)))):
            raise ValueError("registered atlas does not cover both carriers")
        for z in (v,f,x,g):
            z.setflags(write=False)
        result=cls(v,f,x,g,tuple(bound),float(geometry_tolerance_m),float(proxy_tolerance),
                   float(min_stretch),float(max_stretch))
        if not np.allclose(result.pose(v),x,rtol=0,atol=geometry_tolerance_m):
            raise ValueError("registered atlas reference readback refused")
        return result

    def validate_native(self,vertices,faces):
        if not np.array_equal(vertices,self.native_vertices) or not np.array_equal(faces,self.native_faces):
            raise ValueError("registered atlas source changed")

    def _glue(self,values,*,geometry):
        a=np.asarray(values,dtype=float)
        if len(a)!=len(self.native_vertices) or not np.isfinite(a).all():
            raise ValueError("registered atlas source field changed")
        out=np.empty((len(self.target_vertices),)+a.shape[1:],dtype=float)
        known=np.zeros(len(out),dtype=bool)
        tol=self.geometry_tolerance_m if geometry else self.proxy_tolerance
        for source,target,patch in self.patches:
            q=patch.pose(a[source]) if geometry else patch.proxy(a[source])
            old=known[target]
            if np.any(old):
                delta=q[old]-out[target[old]]
                error=np.linalg.norm(delta,axis=1) if geometry else np.abs(delta)
                if np.max(error)>tol:
                    raise ValueError("registered atlas shared vertex disagreement")
            out[target[~old]]=q[~old]
            known[target]=True
        if not known.all():
            raise ValueError("registered atlas lost target address")
        return out

    def pose(self,posed):
        y=self._glue(posed,geometry=True)
        for source,target,patch in self.patches:
            patch.verify_pose(posed[source],y[target])
        stretches=deformation_stretches(self.target_vertices,y,self.target_faces)
        if np.min(stretches)<self.min_stretch or np.max(stretches)>self.max_stretch:
            raise ValueError("registered atlas pose outside declared stretch bounds")
        return y

    def proxy(self,values):
        return self._glue(values,geometry=False)

    def evidence(self):
        from ..garment.history_physics import carrier_digest
        return {"scope":"declared multi-chart moving-anchor registration",
                "native_carrier_sha256":carrier_digest(self.native_vertices,self.native_faces),
                "target_carrier_sha256":carrier_digest(self.target_vertices,self.target_faces),
                "geometry_tolerance_m":self.geometry_tolerance_m,"proxy_tolerance":self.proxy_tolerance,
                "shared_address_weight_tolerance":1e-12,
                "target_stretch_bounds":[self.min_stretch,self.max_stretch],
                "patches":[p.evidence() for _,_,p in self.patches],"promotion":0}


@dataclass(frozen=True)
class OrderedBodyTransport:
    """Same actual ordered material incidence, different observed morphology.

    For each material vertex retain one deterministic native incident face
    and its local residual. This is the explicit same-topology case of the
    moving-anchor model, not a correspondence inferred from vertex counts.
    The two P1 surfaces share faces, so nodal distance bounds the whole face.
    """
    native_vertices: np.ndarray
    native_faces: np.ndarray
    target_vertices: np.ndarray
    target_faces: np.ndarray
    anchors: BodyClothMap
    provenance: str
    max_offset_m: float
    max_pose_offset_m: float
    min_stretch: float
    max_stretch: float

    @classmethod
    def bind(cls,native_vertices,faces,target_vertices,*,provenance,
             max_offset_m,max_pose_offset_m,min_stretch,max_stretch):
        v=np.array(native_vertices,dtype=float,copy=True)
        x=np.array(target_vertices,dtype=float,copy=True)
        f=np.array(faces,copy=True)
        t=triangles(v,f)
        if (x.shape!=v.shape or not np.isfinite(x).all() or not frame(t)[-1].all()
                or not isinstance(provenance,str) or not provenance.strip()
                or not np.isfinite([max_offset_m,max_pose_offset_m,min_stretch,max_stretch]).all()
                or min(max_offset_m,max_pose_offset_m)<0 or not 0<min_stretch<=1<=max_stretch
                or np.max(np.linalg.norm(x-v,axis=1))>max_offset_m):
            raise ValueError("invalid ordered body registration")
        stretch=deformation_stretches(v,x,f)
        if np.min(stretch)<min_stretch or np.max(stretch)>max_stretch:
            raise ValueError("ordered reference stretch outside bounds")
        ids=np.full(len(v),-1,dtype=int)
        corners=np.full(len(v),-1,dtype=int)
        for i,face in enumerate(f):
            for j,node in enumerate(face):
                if ids[node]<0:
                    ids[node]=i
                    corners[node]=j
        if np.any(ids<0):
            raise ValueError("ordered body has unaddressed vertex")
        w=np.eye(3)[corners]
        e,h,n,area,_=frame(t[ids])
        R=np.stack((e,h,n/area[:,None]),axis=2)
        r=np.linalg.solve(R,(x-v)[...,None])[...,0]
        anchors=BodyClothMap.bind(v,f,x,ids,w,r,tolerance_m=1e-9)
        for z in (v,x,f):
            z.setflags(write=False)
        result=cls(v,f,x,f,anchors,provenance,float(max_offset_m),
                   float(max_pose_offset_m),float(min_stretch),float(max_stretch))
        if not np.allclose(result.pose(v),x,rtol=0,atol=1e-9):
            raise ValueError("ordered body reference readback refused")
        return result

    def validate_native(self,vertices,faces):
        if not np.array_equal(vertices,self.native_vertices) or not np.array_equal(faces,self.native_faces):
            raise ValueError("ordered material source changed")

    def pose(self,posed):
        y=self.anchors.geometry(posed)
        stretch=deformation_stretches(self.target_vertices,y,self.target_faces)
        if (np.min(stretch)<self.min_stretch or np.max(stretch)>self.max_stretch
                or np.max(np.linalg.norm(y-posed,axis=1))>self.max_pose_offset_m):
            raise ValueError("ordered body pose outside declared envelope")
        return y

    def proxy(self,values):
        return self.anchors.scalar(values)

    def evidence(self):
        from ..garment.history_physics import carrier_digest
        return {"scope":"declared ordered material incidence and moving residual",
                "provenance":self.provenance,
                "native_carrier_sha256":carrier_digest(self.native_vertices,self.native_faces),
                "target_carrier_sha256":carrier_digest(self.target_vertices,self.target_faces),
                "max_reference_offset_m":self.max_offset_m,"max_pose_offset_m":self.max_pose_offset_m,
                "target_stretch_bounds":[self.min_stretch,self.max_stretch],"promotion":0}
