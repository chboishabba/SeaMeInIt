"""Resolve part UV addresses and reopen visibility before addressed scan fitting.

A supplied atlas must refer to the exact ordered carrier; no SMPL/SMPL-X
conversion is inferred. Visibility is numerical and at one reference pose.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


def _carrier(vertices, faces):
    v, f = np.asarray(vertices, dtype=float), np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu'
            or np.any(f < 0) or np.any(f >= len(v))
            or np.any(np.diff(np.sort(f, axis=1), axis=1) == 0)):
        raise ValueError('invalid ordered carrier')
    return v, f


def carrier_id(vertices, faces):
    """Same reference hash convention as material_charts_for_cut."""
    v, f = _carrier(vertices, faces)
    h = hashlib.sha256()
    for a, dtype in ((v, '<f8'), (f, '<i8')):
        a = np.ascontiguousarray(a, dtype=dtype)
        h.update(np.asarray(a.shape, dtype='<i8').tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def _stencil(corners, weights):
    return {int(i): float(w) for i, w in zip(corners, weights) if w != 0}


def _same(a, b, tol):
    return sum(abs(a.get(i, 0.)-b.get(i, 0.)) for i in a.keys() | b.keys()) <= tol


@dataclass(frozen=True)
class Address:
    face_id: int
    barycentric: np.ndarray


class PartUVAtlas:
    """Part-indexed UV triangles with explicit original corner identities."""
    def __init__(self, vertices, faces, charts, parts, *, expected_carrier_id):
        v, f = _carrier(vertices, faces)
        actual = carrier_id(v, f)
        if actual != expected_carrier_id:
            raise ValueError('atlas carrier mismatch')
        charts, parts = tuple(charts), np.asarray(parts)
        if (not charts or parts.shape != (len(charts),) or parts.dtype.kind not in 'iu'
                or np.any(parts <= 0)):
            raise ValueError('invalid part roster')
        self.faces = f.copy(); self.faces.setflags(write=False)
        self.carrier_id = actual
        self.vertex_count = len(v)
        self.groups = {}
        for part in np.unique(parts):
            ids, uv = [], []
            for i in np.flatnonzero(parts == part):
                c = charts[i]
                fid = c.source_face
                if (c.carrier_id != actual or not 0 <= fid < len(f)
                        or set(c.source_corners) != set(f[fid])):
                    raise ValueError('chart does not reopen original face')
                xy = np.asarray(c.xy)[[c.source_corners.index(j) for j in f[fid]]]
                ids.append(fid); uv.append(xy)
            u = np.asarray(uv, dtype=float)
            m = np.swapaxes(u[:, 1:]-u[:, :1], 1, 2)
            singular = np.linalg.svd(m, compute_uv=False)
            if not np.isfinite(u).all() or np.any(singular[:, -1] <= 1e-12*singular[:, 0]):
                raise ValueError('singular UV chart')
            self.groups[int(part)] = (np.asarray(ids), u, np.linalg.inv(m), u.min(1), u.max(1))

    def resolve(self, part, uv, *, tolerance=1e-9, max_checks=100000):
        """No nearest chart fallback. Glue only equal material stencils."""
        x = np.asarray(uv, dtype=float)
        if (type(part) not in (int, np.int64, np.int32) or part not in self.groups
                or x.shape != (2,) or not np.isfinite(x).all()
                or not np.isfinite(tolerance) or not 0 < tolerance <= 1e-6
                or type(max_checks) is not int or max_checks < 1):
            raise ValueError('invalid UV query')
        ids, u, inv, lo, hi = self.groups[part]
        if len(ids) > max_checks:
            raise ValueError('UV check budget exceeded')
        cand = np.flatnonzero(np.all((x >= lo-tolerance) & (x <= hi+tolerance), axis=1))
        matches = []
        for i in cand:
            z = inv[i] @ (x-u[i, 0]); w = np.r_[1-z.sum(), z]
            if np.any(w < -tolerance) or np.any(w > 1+tolerance):
                continue
            w = np.maximum(w, 0.); w /= w.sum()
            if np.linalg.norm(w@u[i]-x) > tolerance:
                continue
            fid = int(ids[i]); matches.append((fid, w, _stencil(self.faces[fid], w)))
        if not matches:
            raise ValueError('UV outside declared part charts')
        first = matches[0][2]
        if any(not _same(first, s, tolerance) for _, _, s in matches[1:]):
            raise ValueError('ambiguous material address')
        fid, w, _ = min(matches, key=lambda m: m[0])
        w.setflags(write=False)
        return Address(fid, w)


class PinholeVisibility:
    """Complete-mesh numerical visibility in a calibrated undistorted camera."""
    def __init__(self, vertices, faces, camera, *, near=1e-6):
        v, f = _carrier(vertices, faces)
        K, R, t, dist = (np.asarray(a, dtype=float) for a in (camera.K, camera.R, camera.t, camera.distortion))
        if (K.shape != (3,3) or R.shape != (3,3) or t.shape != (3,)
                or not all(np.isfinite(a).all() for a in (K,R,t,dist))
                or not np.allclose(R@R.T, np.eye(3), atol=1e-9, rtol=0)
                or not np.isclose(abs(np.linalg.det(R)), 1., atol=1e-9, rtol=0)
                or K[0,0] <= 0 or K[1,1] <= 0 or np.any(dist != 0)
                or not np.array_equal(K, [[K[0,0],0,K[0,2]],[0,K[1,1],K[1,2]],[0,0,1]])
                or not np.isfinite(near) or near <= 0
                or len(camera.image_size) != 2 or min(camera.image_size) <= 0):
            raise ValueError('invalid undistorted pinhole calibration')
        self.vertices, self.faces = v.copy(), f.copy()
        self.vertices.setflags(write=False); self.faces.setflags(write=False)
        self.R,self.t,self.K,self.size = R.copy(),t.copy(),K.copy(),tuple(camera.image_size)
        self.cam = v@R.T+t
        if np.any(self.cam[:,2] <= near):
            raise ValueError('carrier crosses near plane')
        xy = self.cam[:,:2]/self.cam[:,2,None]*np.diag(K)[:2]+K[:2,2]
        self.tri = xy[f]; self.z = self.cam[f,2]
        self.lo, self.hi = self.tri.min(1),self.tri.max(1)
        self.m = np.swapaxes(self.tri[:,1:]-self.tri[:,:1],1,2)
        self.det = np.linalg.det(self.m)
        self.area_scale = np.sum(self.m**2,axis=(1,2))

    def reopen(self, address, pixel, *, pixel_tolerance, depth_tolerance=1e-7,
               barycentric_tolerance=1e-9, max_checks=100000):
        """Refuse occlusion, ambiguous equal-depth hits and grazing faces.

        Project the material point, then reopen its ray against ALL faces.
        Projected barycentric coordinates are perspective-corrected by 1/z.
        Pixel discrepancy and reference visibility are distinct checks.
        """
        fid,w = address.face_id,np.asarray(address.barycentric,dtype=float)
        obs = np.asarray(pixel,dtype=float)
        if (not 0 <= fid < len(self.faces) or w.shape != (3,) or not np.isfinite(w).all()
                or np.any(w<0) or not np.isclose(w.sum(),1.,atol=1e-12,rtol=0)
                or obs.shape!=(2,) or not np.isfinite(obs).all()
                or not np.isfinite([pixel_tolerance,depth_tolerance,barycentric_tolerance]).all()
                or pixel_tolerance<0 or depth_tolerance<=0 or not 0<barycentric_tolerance<=1e-6
                or type(max_checks) is not int or max_checks<1):
            raise ValueError('invalid visibility query')
        if len(self.faces)>max_checks:
            raise ValueError('visibility check budget exceeded')
        point=w@self.cam[self.faces[fid]]; z=point[2]
        px=point[:2]/z*np.diag(self.K)[:2]+self.K[:2,2]
        if (np.any(px<0) or np.any(px>=self.size) or np.any(obs<0) or np.any(obs>=self.size)
                or np.linalg.norm(px-obs)>pixel_tolerance):
            raise ValueError('material reprojection mismatch or clipping')
        # Tiny relative padding includes floating point shared-edge cases.
        pad=1e-10*max(1.,float(np.max(np.abs(px))))
        ids=np.flatnonzero(np.all((px>=self.lo-pad)&(px<=self.hi+pad),axis=1))
        expected=_stencil(self.faces[fid],w); found=False
        for i in ids:
            if abs(self.det[i])<=1e-12*self.area_scale[i]:
                if np.min(self.z[i])<=z+depth_tolerance:
                    raise ValueError('ambiguous grazing projected face')
                continue
            q=np.linalg.solve(self.m[i],px-self.tri[i,0]); a=np.r_[1-q.sum(),q]
            if np.any(a < -barycentric_tolerance):
                continue
            a=np.maximum(a,0.); a/=a.sum()
            invz=a/self.z[i]; hit=1./invz.sum(); weights=invz*hit
            if hit<z-depth_tolerance:
                raise ValueError('material address occluded')
            if abs(hit-z)<=depth_tolerance:
                if not _same(expected,_stencil(self.faces[i],weights),10*barycentric_tolerance):
                    raise ValueError('ambiguous equal-depth material hit')
                found=True
        if not found:
            raise ValueError('material ray did not reopen')
        return px, float(z)

    def scan_points(self, pixels, depths):
        """Camera z depths (not Euclidean ray range), in metric frame."""
        p,z=np.asarray(pixels,dtype=float),np.asarray(depths,dtype=float)
        if (p.ndim!=2 or p.shape[1]!=2 or z.shape!=(len(p),) or not np.isfinite(p).all()
                or not np.isfinite(z).all() or np.any(z<=0) or np.any(p<0) or np.any(p>=self.size)):
            raise ValueError('invalid metric depth observations')
        cam=np.column_stack(((p-self.K[:2,2])/np.diag(self.K)[:2]*z[:,None],z))
        return (cam-self.t)@self.R


def bind_depth_capture(atlas, visibility, capture_id, parts, uv, pixels, depths, errors_m,
                       *, pixel_tolerance, max_checks=100000):
    """Return original ScanObservation inputs; depth and uncertainty are supplied.

    The posed carrier must retain the atlas's ordered incidence. This does
    not certify observed visibility, calibration error or anatomical identity.
    """
    if len(visibility.vertices) != atlas.vertex_count or not np.array_equal(atlas.faces, visibility.faces):
        raise ValueError('posed carrier incidence mismatch')
    p,u,x,z,e=map(np.asarray,(parts,uv,pixels,depths,errors_m))
    if (not isinstance(capture_id,str) or not capture_id.strip() or p.ndim!=1
            or p.dtype.kind not in 'iu' or not 0<len(p)<=4096 or u.shape!=(len(p),2)
            or x.shape!=u.shape or z.shape!=p.shape or e.shape!=p.shape
            or not np.isfinite(e).all() or np.any(e<=0)):
        raise ValueError('invalid addressed depth capture')
    if len(p)*(len(atlas.faces)+max(len(g[0]) for g in atlas.groups.values()))>max_checks:
        raise ValueError('capture check budget exceeded')
    addresses=[]
    for part,uv_i,px in zip(p,u,x):
        a=atlas.resolve(int(part),uv_i,max_checks=max_checks)
        visibility.reopen(a,px,pixel_tolerance=pixel_tolerance,max_checks=max_checks)
        addresses.append(a)
    return dict(capture_id=capture_id,face_ids=np.array([a.face_id for a in addresses]),
                barycentric=np.array([a.barycentric for a in addresses]),
                points_m=visibility.scan_points(x,z),error_m=e.astype(float))


def load_densepose_atlas(path, vertices, faces, *, expected_carrier_id, expected_atlas_sha256,
                         max_bytes=16*1024*1024):
    """Load the original DensePose SMPL UV_Processed.mat chart table.

    Guler, Neverova, Kokkinos, DensePose: Dense Human Pose Estimation in
    the Wild (CVPR 2018), DOI 10.1109/CVPR.2018.00762. Schema follows
    detectron/utils/densepose_methods.py; unlike its historical lookup,
    this adapter never snaps an out-of-chart UV to a nearby vertex.
    """
    import io
    from scipy.io import loadmat
    from ..meshing.material_atlas import MaterialChart
    v,f = _carrier(vertices, faces)
    if carrier_id(v,f) != expected_carrier_id:
        raise ValueError('atlas carrier mismatch')
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError('invalid atlas byte budget')
    with open(path,'rb') as stream:
        raw = stream.read(max_bytes+1)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw)>max_bytes or digest!=expected_atlas_sha256:
        raise ValueError('atlas byte budget or hash mismatch')
    keys = ('All_Faces','All_FaceIndices','All_vertices','All_U_norm','All_V_norm')
    mat = loadmat(io.BytesIO(raw),variable_names=keys)
    def ints(key):
        a=np.asarray(mat[key])
        if (a.dtype.kind not in 'iuf' or not np.isfinite(a).all()
                or np.any(a!=np.floor(a)) or np.any(a<1) or np.any(a>2**31-1)):
            raise ValueError('invalid one-based DensePose indices')
        return a.astype(np.int64)
    uf,parts,source=ints(keys[0])-1,ints(keys[1]).reshape(-1),ints(keys[2]).reshape(-1)-1
    uv=np.column_stack([np.asarray(mat[key],dtype=float).reshape(-1) for key in keys[3:]])
    if (uf.ndim!=2 or uf.shape[1]!=3 or not len(uf) or len(parts)!=len(uf)
            or np.any(parts>24) or len(source)!=len(uv) or np.any(source>=len(v))
            or np.any(uf>=len(uv)) or not np.isfinite(uv).all() or np.any(uv<0) or np.any(uv>1)):
        raise ValueError('invalid DensePose UV table')
    # A UV seam duplicates chart vertices, not material vertices. Match
    # every row by its material corner identities, not by face position.
    lookup={}
    for i,row in enumerate(f):
        key=tuple(sorted(map(int,row)))
        if key in lookup:
            raise ValueError('duplicate unordered source face')
        lookup[key]=i
    charts=[]; covered=set()
    for row in uf:
        corners=tuple(map(int,source[row])); fid=lookup.get(tuple(sorted(corners)))
        if fid is None:
            raise ValueError('DensePose face absent from declared source carrier')
        charts.append(MaterialChart(expected_carrier_id,fid,corners,uv[row]))
        covered.add(fid)
    atlas=PartUVAtlas(v,f,charts,parts,expected_carrier_id=expected_carrier_id)
    atlas.atlas_sha256=digest
    atlas.unmapped_face_ids=np.asarray(sorted(set(range(len(f)))-covered),dtype=int)
    atlas.unmapped_face_ids.setflags(write=False)
    return atlas
