# Testing at a 1.3 m lens height

Run these commands from the CricDRS project root. The two PNGs in this directory are already saved. The first command is optional and regenerates only the mathematical reference and its truth file.

```powershell
python side-umpire-calibration/tests/render_reference.py
python side-umpire-calibration/calibrate.py side-umpire-calibration/samples/side-reference-1.3m.png
python side-umpire-calibration/calibrate.py side-umpire-calibration/samples/side-reference-1.3m.png --mode creases --out-dir side-umpire-calibration/output/reference-creases
python side-umpire-calibration/calibrate.py side-umpire-calibration/samples/side-reference-1.3m.png --intrinsics side-umpire-calibration/samples/side-reference-1.3m.truth.json --out-dir side-umpire-calibration/output/reference-lens
python side-umpire-calibration/calibrate.py side-umpire-calibration/samples/side-ai.png
```

## Reference results

The reference renderer projects a 20.1168 m pitch with a level camera 17 m from its centre and 1.3 m above the ground. It draws exaggerated paint thickness for visibility. The pinhole equations and rendering are independent of the calibrator. Only the PNG was supplied for automatic detection. The lens run also uses the known resolution, K and distortion coefficients from the truth file. The solver does not read the reference answers for position or landmarks.

| Run | Landmarks | RMS error in px | Status | Height in m | Lateral distance in m |
| --- | ---: | ---: | --- | ---: | ---: |
| Automatic reference | 12 | 3.02 | camera_3d | 1.269 | 16.596 |
| Creases alone | 8 | 3.24 | ground_only | — | — |
| Known reference lens | 12 | 3.42 | camera_3d | 1.296 | 17.006 |
| AI photo | 8 | 8.71 | unavailable | — | — |

The RMS is measured on fitted landmarks and refers to the ground fit for the crease-only run. The AI photo lacks measured geometry. Its last command returns exit code 2. The two 3D fits show why RMS alone cannot establish the accuracy of the recovered camera position. For a phone use the actual lens parameters for its recording mode. Never use the synthetic lens file on match footage.

## Photo generation

Built-in image_gen prompt for side-ai.png

> Generate one photorealistic 16:9 landscape test photo, as if captured with a fixed tripod camera from square leg looking exactly perpendicular to the center of a cricket pitch, the camera is 1.3 metres high and 17 m from the center of the strip, horizontal field of view about 72 degrees. Empty outdoor cricket ground. The pitch is a very long thin light tan horizontal strip, foreshortened in depth, across a green field. Both complete sets of real wooden cricket stumps standing on it near the left and right edges at 10% and 90% of the image width. Middle of wicket to middle of wicket is 20.1168 meters horizontally. Each wicket is SMALL and only 0.7112 metres tall, about 5 percent of frame height. The wicket bases sit on the two bowling crease lines. Clearly painted white crease rectangles at both ends in perspective, popping creases each 1.2192m inward toward the middle of the pitch from the bowling crease, with two parallel short white return creases joining them on each side, 2.6416m apart. No lines across middle of pitch. Strong low down view with the wickets against grass, behind them see only a low line of distant trees, pavilion and band of pale sky. Bright daylight. Camera exactly level and centred. No people, no logo, no overlay, no text. Both sets of stumps and crease line markings completely within frame.
