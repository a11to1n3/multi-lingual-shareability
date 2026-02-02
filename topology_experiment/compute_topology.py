"""
Step 2: Compute persistence diagrams and topological features from representations.
"""

import os
import pickle
import numpy as np
from sklearn.decomposition import PCA
from ripser import ripser
from persim import wasserstein, PersistenceImager

from config import (
    PCA_DIM, RIPSER_MAXDIM, PERSISTENCE_IMAGE_SIZE,
    PERSISTENCE_IMAGE_SPREAD, RESULTS_DIR,
)


def compute_persistence(X: np.ndarray, maxdim: int = 1):
    """Compute Vietoris-Rips persistence on point cloud."""
    result = ripser(X, maxdim=maxdim)
    return result["dgms"]


def persistence_to_image(dgm: np.ndarray, size: int, spread: float) -> np.ndarray:
    """Convert persistence diagram to persistence image."""
    # Normalize diagram
    if len(dgm) == 0:
        return np.zeros((size, size))
    dgm_finite = dgm[np.isfinite(dgm[:, 1])]
    if len(dgm_finite) == 0:
        return np.zeros((size, size))
    max_val = dgm_finite.max()
    if max_val > 0:
        dgm_norm = dgm_finite / max_val
    else:
        dgm_norm = dgm_finite
    
    # Use persim API (newer versions use pixel_size instead of pixels)
    try:
        pimgr = PersistenceImager(
            pixel_size=1.0 / size,
            birth_range=(0, 1),
            pers_range=(0, 1),
            kernel_params={'sigma': spread},
        )
        return pimgr.transform(dgm_norm)
    except Exception:
        # Fallback: simple histogram-based image
        img = np.zeros((size, size))
        for b, d in dgm_norm:
            bi = min(int(b * size), size - 1)
            di = min(int((d - b) * size), size - 1)
            if bi >= 0 and di >= 0:
                img[di, bi] += 1
        return img


def main():
    # Load representations
    repr_path = os.path.join(RESULTS_DIR, "representations.pkl")
    with open(repr_path, "rb") as f:
        representations = pickle.load(f)
    
    topology_results = {}
    
    for lang, phenomena in representations.items():
        print(f"\n=== Language: {lang} ===")
        topology_results[lang] = {}
        
        for phenomenon, conditions in phenomena.items():
            print(f"  Phenomenon: {phenomenon}")
            topology_results[lang][phenomenon] = {}
            
            for layer_idx in conditions["good"].keys():
                print(f"    Layer {layer_idx}...")
                X_good = conditions["good"][layer_idx]
                X_bad = conditions["bad"][layer_idx]
                
                # PCA reduction
                X_all = np.vstack([X_good, X_bad])
                n_components = min(PCA_DIM, X_all.shape[0] - 1, X_all.shape[1])
                pca = PCA(n_components=n_components)
                X_all_pca = pca.fit_transform(X_all)
                X_good_pca = X_all_pca[:len(X_good)]
                X_bad_pca = X_all_pca[len(X_good):]
                
                # Compute persistence
                dgms_good = compute_persistence(X_good_pca, maxdim=RIPSER_MAXDIM)
                dgms_bad = compute_persistence(X_bad_pca, maxdim=RIPSER_MAXDIM)
                
                # Persistence images
                pimg_good_h1 = persistence_to_image(
                    dgms_good[1] if len(dgms_good) > 1 else np.array([]),
                    PERSISTENCE_IMAGE_SIZE,
                    PERSISTENCE_IMAGE_SPREAD,
                )
                pimg_bad_h1 = persistence_to_image(
                    dgms_bad[1] if len(dgms_bad) > 1 else np.array([]),
                    PERSISTENCE_IMAGE_SIZE,
                    PERSISTENCE_IMAGE_SPREAD,
                )
                
                # Wasserstein distance (H1)
                dgm_good_h1 = dgms_good[1] if len(dgms_good) > 1 else np.array([]).reshape(0, 2)
                dgm_bad_h1 = dgms_bad[1] if len(dgms_bad) > 1 else np.array([]).reshape(0, 2)
                # Filter infinite values
                dgm_good_h1 = dgm_good_h1[np.isfinite(dgm_good_h1[:, 1])] if len(dgm_good_h1) > 0 else dgm_good_h1
                dgm_bad_h1 = dgm_bad_h1[np.isfinite(dgm_bad_h1[:, 1])] if len(dgm_bad_h1) > 0 else dgm_bad_h1
                
                try:
                    wass_dist = wasserstein(dgm_good_h1, dgm_bad_h1)
                except Exception:
                    wass_dist = np.nan
                
                # Persistence image L2 distance
                pimg_dist = np.linalg.norm(pimg_good_h1 - pimg_bad_h1)
                
                topology_results[lang][phenomenon][layer_idx] = {
                    "dgms_good": dgms_good,
                    "dgms_bad": dgms_bad,
                    "pimg_good_h1": pimg_good_h1,
                    "pimg_bad_h1": pimg_bad_h1,
                    "wasserstein_h1": wass_dist,
                    "pimg_l2_h1": pimg_dist,
                }
    
    # Save
    out_path = os.path.join(RESULTS_DIR, "topology.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(topology_results, f)
    print(f"\nSaved topology results to {out_path}")


if __name__ == "__main__":
    main()
