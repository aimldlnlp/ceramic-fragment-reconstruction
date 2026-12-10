"""Observation-only inference entry point."""
import numpy as np
from ceramic.global_assembly import solve_global
from ceramic.perception import segment_ceramic,to_plane


def infer(rgb: np.ndarray, image_to_plane: np.ndarray, beam_width: int = 16, *, seam_aware: bool = False,
          seam_model=None):
    """Infer assembly hypotheses using only caller-supplied RGB and calibration."""
    matrix=np.asarray(image_to_plane,dtype=float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:
        raise ValueError('Expected an invertible image-to-plane homography')
    ranker = None
    if seam_model is None:
        contours=[to_plane(c,matrix) for c in segment_ceramic(rgb)]
    else:
        from ceramic.seam_model import probabilities
        from ceramic.seam_observation import Observation
        observed = Observation(rgb,matrix)
        contours = observed.contours

        def ranker(candidates):
            evidence = [observed.evidence(candidate) for candidate in candidates]
            if not evidence:
                return []
            return probabilities(seam_model,np.stack([e[0] for e in evidence]),
                                 np.stack([e[1] for e in evidence]))

    states,info=solve_global(contours,beam_width=beam_width,seam_aware=seam_aware,ranker=ranker)
    return contours,states,info
