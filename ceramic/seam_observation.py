"""Shared candidate-conditioned observation preprocessing and tiny CPU scorer."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from ceramic.matching import resample
from ceramic.perception import segment_ceramic, to_plane


class Observation:
    """Image, mask and contour evidence, independent of annotation and source assets."""

    def __init__(self, rgb, homography):
        pixels = segment_ceramic(rgb)
        self.contours = [to_plane(c,homography) for c in pixels]
        self.rgb = rgb
        self.inverse = np.linalg.inv(homography)
        self.curves = [resample(c) for c in self.contours]
        self.trees = [cKDTree(c) for c in self.curves]
        self.masks = []
        self.normals = []
        for p,c in zip(pixels,self.curves):
            mask = np.zeros(rgb.shape[:2],np.uint8)
            cv2.fillPoly(mask,[p.astype(np.int32)],1)
            self.masks.append(mask)
            tangent = np.roll(c,-2,axis=0)-np.roll(c,2,axis=0)
            normal = np.c_[-tangent[:,1],tangent[:,0]]
            area = np.sum(c[:,0]*np.roll(c[:,1],-1)-c[:,1]*np.roll(c[:,0],-1))
            self.normals.append(np.sign(area)*normal/np.maximum(1e-9,np.linalg.norm(normal,axis=1,keepdims=True)))

    def evidence(self, candidate):
        i,j = candidate.first,candidate.second
        a,b = self.curves[i],self.curves[j]
        moved = b@candidate.rotation.T+candidate.translation
        distance, nearest = self.trees[i].query(moved)
        facing = np.sum(self.normals[i][nearest]*(self.normals[j]@candidate.rotation.T),axis=1)
        support = np.flatnonzero((distance < .004)&(facing < -.2))
        patch = np.zeros((8,4,32),np.float32)
        if len(support):
            # Preserve contour adjacency across the closed-curve indexing cut.
            gaps = np.diff(np.r_[support,support[0]+len(b)])
            support = np.roll(support,-int(np.argmax(gaps))-1)
            indices = np.rint(np.linspace(0,len(support)-1,32)).astype(int)
            selected = support[indices]
            for channel, fragment, ids in ((0,i,nearest[selected]),(4,j,selected)):
                points = self.curves[fragment][ids][None,:,:]+np.arange(1,5)[:,None,None]*.0015*self.normals[fragment][ids][None,:,:]
                pix = cv2.perspectiveTransform(points.reshape(-1,1,2),self.inverse).reshape(4,32,2).astype(np.float32)
                mask = cv2.remap(self.masks[fragment],pix[:,:,0],pix[:,:,1],cv2.INTER_NEAREST)
                color = cv2.remap(self.rgb,pix[:,:,0],pix[:,:,1],cv2.INTER_LINEAR)
                patch[channel:channel+3] = (color.transpose(2,0,1)/255.)*mask
                patch[channel+3] = mask
        features = np.array([candidate.seam_support/50,candidate.overlap/.035,len(support)/50,
                             np.median(distance[support])/.004 if len(support) else 1.,
                             np.mean(facing[support]) if len(support) else 0.],np.float32)
        return patch,features, (a[nearest[support]],b[support])
