"""Bounded joint registration of observed complementary fracture sides."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ceramic.geometry import apply, transform


def refine_observed(poses, edges, obs, rims, iterations=3):
    """Refine all poses against observed boundary samples. Edges carry side ownership."""
    ids = sorted(poses)
    centers = {i:obs.curves[i].mean(axis=0) for i in ids}
    anchor = ids[0]
    moving = ids[1:]
    index = {i:k for k,i in enumerate(moving)}
    initial = np.array([[np.arctan2(poses[i][1,0],poses[i][0,0]), *apply(poses[i],centers[i])]
                        for i in moving]).flatten()
    if not len(initial) or not edges:
        return poses,0
    limits = np.tile([np.deg2rad(8),.012,.012],len(moving))

    def unpack(x):
        result = {anchor:poses[anchor]}
        for i,k in index.items():
            angle,px,py = x[3*k:3*k+3]
            c,s = np.cos(angle),np.sin(angle)
            rotation = np.array([[c,-s],[s,c]])
            result[i] = transform(rotation,np.array([px,py])-rotation@centers[i])
        return result

    sides = {}
    for i,j,signs in edges:
        for k,sign in zip((i,j),signs):
            points = obs.curves[k]-rims[k].center
            radial = np.linalg.norm(points,axis=1)/rims[k].radius
            x,y = centers[k]-rims[k].center
            keep = (radial>.20)&(radial<.91)&((x*points[:,1]-y*points[:,0])*sign>0)
            sides[k,sign] = obs.curves[k][keep],obs.normals[k][keep]

    x = initial.copy()
    support = 0
    for _ in range(iterations):
        cur = unpack(x)
        matches = []
        for i,j,signs in edges:
            for a,b,sa,sb in ((i,j,*signs),(j,i,*signs[::-1])):
                pa,na = sides[a,sa]
                pb,nb = sides[b,sb]
                if not len(pa) or not len(pb):
                    continue
                distance,near = cKDTree(apply(cur[a],pa)).query(apply(cur[b],pb))
                facing = np.sum((na[near]@cur[a][:2,:2].T)*(nb@cur[b][:2,:2].T),axis=1)
                ok = (distance<.009)&(facing<-.2)
                if ok.sum()>=8:
                    matches.append((a,b,pa[near[ok]],pb[ok],na[near[ok]]))

        def residual(values):
            current = unpack(values)
            result = []
            for a,b,pa,pb,normal in matches:
                delta = apply(current[a],pa)-apply(current[b],pb)
                normal = normal@current[a][:2,:2].T
                result.extend(np.sum(delta*normal,axis=1))
                result.extend(.20*np.sum(delta*np.c_[-normal[:,1],normal[:,0]],axis=1))
            # Weak initialization prior leaves room to correct accumulated angular bias.
            result.extend(.30*((values-initial).reshape(-1,3)*[.10,1,1]).ravel())
            return np.asarray(result)

        support = sum(len(pa) for _,_,pa,_,_ in matches)
        if not support:
            break
        fit = least_squares(residual,x,bounds=(initial-limits,initial+limits),
                            loss='soft_l1',f_scale=.0015,max_nfev=12)
        x = fit.x
    return unpack(x),support
