# LUT Studio

Fit a 3D color lookup table, inspect the result on a photograph and export a reusable `.cube` file.

**[▶ Open the color lab](https://amoshu121.github.io/lut-studio/)**　 · 　[Quick start](#fit-a-table)　 · 　[Training](#image-conditioned-training)　 · 　[Checks](https://github.com/amoshu121/lut-studio/actions/workflows/checks.yml)

[![The same mountain scene before and after the Ember LUT, with a draggable divider and strength controls](docs/preview.png)](https://amoshu121.github.io/lut-studio/)

*Ember at full strength on [Mountain Landscape at Sunset](https://commons.wikimedia.org/wiki/File:Mountain_Landscape_at_Sunset_(50299037338).jpg) by Glacier National Park, public domain.*

### Try a grade

Open a local photo, drag the divider and lower the strength to blend the grade with the original. Export the blended table or save the processed PNG. Images stay in the browser. The preview and PNG are limited to 1,920 pixels on the longer side.

| Profile | Effect | Fitted table |
| --- | --- | --- |
| Ember | Warm highlights and deeper blues | [ember.cube](docs/ember.cube) |
| Lagoon | Cooler shadows with a green tint | [lagoon.cube](docs/lagoon.cube) |
| Silver | Desaturated, slightly cool tones | [silver.cube](docs/silver.cube) |

### Fit a table

The browser uses three tables fitted offline. Regenerate them with Python 3.12, or pass aligned RGB samples from your own paired images. Each table stores 729 RGB triplets in red-fastest order.

```sh
python -m pip install numpy scipy
python calibrate.py
python -m unittest test_calibrate
```

For custom data, put two normalized `N × 3` arrays named `source` and `target` in a NumPy archive. Corresponding rows must describe the same pixel before and after grading.

```sh
python calibrate.py --pairs colors.npz --out outputs/custom.cube
```

### How much does smoothing help?

The [calibrator](calibrate.py) solves a sparse least-squares problem over a 9³ lattice. Each RGB sample touches eight corners. Penalizing second differences discourages sharp bends in poorly sampled regions while preserving linear ramps.

| Held-out PSNR ↑ | No curvature penalty | Penalty 0.02 | Gain |
| --- | ---: | ---: | ---: |
| Ember | 43.30 dB | **51.69 dB** | +8.39 dB |
| Lagoon | 41.69 dB | **48.80 dB** | +7.11 dB |
| Silver | 61.08 dB | **64.96 dB** | +3.88 dB |

Both fits use the same 2,304 synthetic RGB samples and the same 32,768 independent evaluation samples, with seed 11. PSNR uses peak 1.0. This experiment measures reconstruction of three known color functions. It does not evaluate artistic preference or generalization of a neural style encoder.

### Image-conditioned training

A separate [PyTorch pipeline](train.py) predicts a table from a reference image. A ResNet encoder feeds a [direct, basis or volumetric decoder](modules/model_factory.py). The [differentiable sampler](modules/lut3d.py) lets image loss propagate to the RGB grid.

Place paired images with matching filenames under `data/original` and `data/graded`. The example enables curvature regularization, paired augmentation and gradient clipping. For mixed batches, the supervised LUT term averages only over examples with labels.

```sh
python -m pip install -r requirements.txt
python -m unittest test_lut
python train.py --content_dir data/original --target_dir data/graded --generator_arch gan3d --lut_size 17 --save_dir checkpoints --augment --lambda_curve 0.1 --clip_grad 1
python export_lut.py --ckpt checkpoints/best.pth --style reference.jpg --lut_path outputs/grade.cube
```

For the optional local UI, install `gradio` and run `python app.py --ckpt checkpoints/best.pth`. Supply trusted checkpoints. The repository includes the three calibrated tables and excludes third-party presets and neural weights.

[Cube I/O](lut_io.py) supports normalized RGB domains. Legacy blue-fastest exports require conversion before reuse.
