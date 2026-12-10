"""Bounded SE(2) pose-graph adjustment using observed pair hypotheses only."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from ceramic.geometry import apply, transform


def optimize(initial: dict[int,np.ndarray], edges: list[tuple[int,int,np.ndarray]],
             contours: list[np.ndarray], max_evaluations: int = 60) -> tuple[dict[int,np.ndarray],dict]:
    """Anchor the first pose; balance loop residuals without using simulator state."""
    ids=sorted(initial)
    if len(ids)<2 or not edges:
        return initial,dict(success=False,reason='insufficient edges',nfev=0)
    anchor=ids[0]
    if not np.allclose(initial[anchor],np.eye(3),atol=1e-8):
        frame=np.linalg.inv(initial[anchor])
        initial={i:frame@v for i,v in initial.items()}
    moving=ids[1:]
    centers={i:np.mean(contours[i],axis=0) for i in ids}
    params=[]
    for i in moving:
        p=initial[i]
        params += [np.arctan2(p[1,0],p[0,0]),*apply(p,centers[i])]
    start=np.asarray(params,dtype=float)
    def poses(x):
        result={anchor:np.eye(3)}
        for k,i in enumerate(moving):
            angle,cx,cy=x[3*k:3*k+3]
            r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            result[i]=transform(r,np.array([cx,cy])-r@centers[i])
        return result
    def residual(x):
        cur=poses(x)
        values=[]
        for a,b,relative in edges:
            if a not in cur or b not in cur:
                continue
            # T_a_from_b maps b's observation coordinates into a's.
            target=apply(cur[a],apply(relative,centers[b]))
            actual=apply(cur[b],centers[b])
            difference=cur[a][:2,:2]@relative[:2,:2]@cur[b][:2,:2].T
            angle=np.arctan2(difference[1,0],difference[0,0])
            values.extend((*(actual-target), .10*angle))
        # Penalize visible contour points penetrating other observed polygons.
        # Keep a fixed residual length for finite-difference Jacobians.
        for k,a in enumerate(ids):
            polygon_a=apply(cur[a],contours[a]).astype(np.float32)
            sample_a=polygon_a[np.linspace(0,len(polygon_a)-1,20,dtype=int)]
            for b in ids[k+1:]:
                polygon_b=apply(cur[b],contours[b]).astype(np.float32)
                sample_b=polygon_b[np.linspace(0,len(polygon_b)-1,20,dtype=int)]
                for point in sample_a:
                    depth=cv2.pointPolygonTest(polygon_b,tuple(map(float,point)),True)
                    values.append(2*max(0.,depth-.0005))
                for point in sample_b:
                    depth=cv2.pointPolygonTest(polygon_a,tuple(map(float,point)),True)
                    values.append(2*max(0.,depth-.0005))
        return np.asarray(values)
    lower=start.copy(); upper=start.copy()
    for k in range(len(moving)):
        lower[3*k:3*k+3]-=[np.deg2rad(8),.012,.012]
        upper[3*k:3*k+3]+=[np.deg2rad(8),.012,.012]
    result=least_squares(residual,start,bounds=(lower,upper),max_nfev=max_evaluations)
    return poses(result.x),dict(success=bool(result.success),nfev=int(result.nfev),
        residual_rms_m=float(np.sqrt(np.mean(residual(result.x)**2))),
        max_translation_adjustment_m=float(max(np.linalg.norm(result.x[3*k+1:3*k+3]-start[3*k+1:3*k+3]) for k in range(len(moving)))))
