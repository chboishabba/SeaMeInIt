"""Complete sampler-native kinematic history bundle; no physical load inference."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import numpy as np
from ..meshing.material_geometry import triangles, frame


def write_native_history(path, neutral_vertices, native_faces, rows, rejected,
                         *, total_samples, provenance):
    """Persist every native accepted pose, uncompressed proxy and ordinal.

    These are sampler-side legality admissions, not downstream PDA or
    human-fit admission. Rejected ordinals are explicit. No target remap.
    """
    v=np.asarray(neutral_vertices,dtype=float)
    faces=np.asarray(native_faces)
    if not frame(triangles(v,faces))[-1].all():
        raise ValueError("singular native reference")
    rows=tuple(rows)
    rejected=tuple(rejected)
    if not rows or not isinstance(provenance,dict) or not provenance:
        raise ValueError("nonempty native history and provenance required")
    ordinals=np.array([r["metadata"]["source_ordinal"] for r in rows])
    dropped=np.array([r["ordinal"] for r in rejected],dtype=np.int64)
    poses=np.stack([r["vertices"] for r in rows]).astype(float)
    fields=np.stack([r["field"] for r in rows]).astype(float)
    weights=np.array([r["weight"] for r in rows],dtype=float)
    if (type(total_samples) is not int or total_samples<1
            or ordinals.dtype.kind not in "iu" or ordinals.shape!=(len(rows),)
            or len(set(ordinals))!=len(rows) or len(set(dropped))!=len(rejected)
            or set(ordinals)&set(dropped)
            or set(ordinals)|set(dropped)!=set(range(total_samples))
            or poses.shape!=(len(rows),*v.shape) or fields.shape!=(len(rows),len(v))
            or not all(np.isfinite(a).all() for a in (poses,fields,weights))
            or np.any(weights<0)):
        raise ValueError("incomplete or invalid native roster")
    meta={"schema":"smii.native_rom_history.v1",
          "field_semantics":"kinematic seam_sensitivity proxy, not physical demand",
          "admission":"sampler legality only",
          "total_samples":total_samples,"provenance":provenance,
          "rejected":list(rejected),"promotion":0}
    target=Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(dir=target.parent,suffix=".npz",delete=False) as stream:
            tmp=stream.name
            np.savez_compressed(stream,neutral_vertices=v,native_faces=faces,
                ordinal=ordinals,pose_id=np.array([str(r["pose_id"]) for r in rows]),
                weight=weights,posed_vertices=poses,seam_sensitivity=fields,
                metadata_json=np.array(json.dumps(meta,allow_nan=False)))
        os.replace(tmp,target)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return target
