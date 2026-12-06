# Shoreline tracker for sea video

A personal computer-vision project (April – June 2026). The program finds the line where sand meets water in each frame of a beach video, draws it, and prints the angle of the shoreline.

It is written in Python with OpenCV. There are four versions, kept in the order I wrote them, because each one fixes a problem I saw in the one before.

## The four versions

| File | Method | Problem it was meant to fix |
|---|---|---|
| `v1_canny_least_squares.py` | Grayscale, Gaussian blur, Canny edges inside a fixed region of interest, then a least-squares line (`x` as a function of `y`, since the shore is close to vertical in the video). | First attempt. Wave foam and sand texture also produce edges, so the line jumps. |
| `v2_hsv_ransac.py` | HSV colour mask for sand, then the first sand pixel in each row, then RANSAC (scikit-learn) to drop outlier points such as trees and shadows. Exponential smoothing over time. | Edges from foam and texture. |
| `v3_hsv_welsch_ema.py` | HSV masks for sand and for water; the boundary is where dilated sand meets water. Points from all long contours go into `cv2.fitLine` with the Welsch robust loss. Exponential smoothing over time. | Using sand alone picked up the tree line on the right of the frame. |
| `v4_stable_tracker.py` | Same sand–water boundary, plus a morphological opening. Fits a robust line, keeps only points within 25 px of it, and fits again. Averages the line over the last 15 frames, and if the angle changes by more than 15° from the last stable line it keeps the last stable line. | Short jumps when the camera moves or a wave breaks. |

Version 4 is the one I consider finished. On the first 300 frames of my test video it drew a line on every frame, and the angle never changed by more than about 4° from one frame to the next.

## Running it

```bash
pip install -r requirements.txt
python v4_stable_tracker.py path/to/beach_video.mp4
```

In version 4, space pauses the video and `q` quits. Versions 1 to 3 show the edge image or mask they work on, not the video with the line.

## Limits

- I checked the results by watching the output. There is no labelled ground truth, so there is no accuracy number yet. The next step would be to mark the shoreline by hand on a sample of frames and measure the angle error.
- The HSV ranges for sand and water were tuned by hand on the videos I used. Other light, weather or sand colour will probably need new values.
- The shoreline is modelled as one straight line, so curved coasts are only approximated.
- The test videos were downloaded from the internet and are not included in this repository.
