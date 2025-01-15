# process based on Satya Mallicks implementation of Feature based image alignment
# https://www.learnopencv.com/image-alignment-feature-based-using-opencv-c-python/

import cv2
import numpy as np
import torch
from pathlib import Path
import sys

# Import SuperGlue modules
try:
    from SuperGluePretrainedNetwork.models.matching import Matching
    from SuperGluePretrainedNetwork.models.utils import (AverageTimer, VideoStreamer,
                            make_matching_plot_fast, frame2tensor)
except:
    print("[ERROR] SuperGlue modules not found. Please ensure you have cloned the SuperGlue repository")
    print("Run: git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git")
    sys.exit(1)

class SuperGlueFeatureMatcher:
    def __init__(self, weights='outdoor', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # SuperGlue matching configuration
        config = {
            'superpoint': {
                'nms_radius': 4,          # Non-Maximum Suppression radius: Controls minimum distance between detected keypoints
                                         # Larger values = fewer, more spaced out keypoints
                
                'keypoint_threshold': 0.005,  # Confidence threshold for keypoint detection
                                             # Lower values = more keypoints but potentially less reliable
                
                'max_keypoints': 10000     # Maximum number of keypoints to detect
                                         # Higher values = more comprehensive matching but slower processing
            },
            'superglue': {
                'weights': weights,        # Model weights to use ('indoor' or 'outdoor')
                                         # 'outdoor' better for wide-baseline matching and outdoor scenes
                                         # 'indoor' better for indoor scenes with repetitive patterns
                
                'sinkhorn_iterations': 1000,  # Number of iterations for the Sinkhorn algorithm
                                          # Higher values = more accurate matching but slower processing
                                          # Typical range: 5-50
                
                'match_threshold': 0.1,    # Confidence threshold for accepting matches
                                         # Lower values = more matches but potentially more false positives
                                         # Range: 0-1
            }
        }
        
        self.matching = Matching(config).eval().to(self.device)

    def match_images(self, image1, image2, debug=False):
        # Convert images to grayscale
        if len(image1.shape) == 3:
            image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        if len(image2.shape) == 3:
            image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

        # Convert images to tensors
        tensor1 = frame2tensor(image1, self.device)
        tensor2 = frame2tensor(image2, self.device)

        # Perform matching
        with torch.no_grad():  # Disable gradient computation
            pred = self.matching({'image0': tensor1, 'image1': tensor2})
            pred = {k: v[0].detach().cpu().numpy() for k, v in pred.items()}  # Detach tensors before converting to numpy
        
        kpts0, kpts1 = pred['keypoints0'], pred['keypoints1']
        matches, conf = pred['matches0'], pred['matching_scores0']

        # Keep only the valid matches
        valid = matches > -1
        mkpts0 = kpts0[valid]
        mkpts1 = kpts1[matches[valid]]
        mconf = conf[valid]

        if debug:
            # Import matplotlib colormap here to avoid potential import issues
            from matplotlib import cm
            
            # Create match visualization
            color = cm.jet(mconf)
            text = [
                'SuperGlue',
                'Matches: {}'.format(len(mkpts0))
            ]
            
            # Make matching plot
            plot = make_matching_plot_fast(
                image1, image2, kpts0, kpts1, mkpts0, mkpts1, color, text)
            
            cv2.imwrite('debug_superglue_matches.jpg', plot)

        return mkpts0, mkpts1, mconf

def alignImages(im1, im2, debug=False, flip_target=False):
    """Align two images using SuperGlue feature matching."""
    # Initialize SuperGlue matcher
    matcher = SuperGlueFeatureMatcher(weights='outdoor')

    if flip_target:
        # rotate the target image 180 degrees because super glue struggles with "upside down" images
        im2 = cv2.rotate(im2, cv2.ROTATE_180)
    
    # Get matching points
    src_pts, dst_pts, conf = matcher.match_images(im1, im2, debug=debug)
    
    if len(src_pts) < 4:
        raise Exception("Not enough matches found")

    # Find homography
    h, mask = cv2.findHomography(
        src_pts, dst_pts, 
        cv2.RANSAC,
        ransacReprojThreshold=5.0,
        confidence=0.999,
        maxIters=2000
    )

    if h is None:
        raise Exception("Could not find valid homography")

    if flip_target:
        # Create rotation matrix for 180 degrees around the center
        height, width = im2.shape[:2]
        center = (width/2, height/2)
        rotation_matrix = cv2.getRotationMatrix2D(center, 180, 1.0)
        rotation_matrix = np.vstack([rotation_matrix, [0, 0, 1]])  # Convert to 3x3
        
        # Combine the homographies: first apply alignment, then rotate back
        h = np.dot(rotation_matrix, h)

    # Apply perspective transformation
    height, width = im2.shape[:2]
    im1Reg = cv2.warpPerspective(
        im1, h, (width, height),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    )

    return im1Reg, h

if __name__ == '__main__':
    # Read reference image
    refFilename = "top_down_view.PNG"
    print("[INFO] Reading reference image:", refFilename)
    imReference = cv2.imread(refFilename, cv2.IMREAD_COLOR)

    # Read image to be aligned
    imFilename = "angled_view.PNG"
    print("[INFO] Reading image to align:", imFilename)
    im = cv2.imread(imFilename, cv2.IMREAD_COLOR)

    if imReference is None or im is None:
        raise Exception("Error reading images")

    print("[INFO] Aligning images...")
    try:
        imReg, h = alignImages(im, imReference, debug=True)
        
        # Write aligned image to disk
        outFilename = "aligned.jpg"
        print("[INFO] Saving aligned image:", outFilename)
        cv2.imwrite(outFilename, imReg)
        
        print("[INFO] Estimated homography:\n", h)
    except Exception as e:
        print("[ERROR] Alignment failed:", str(e))
