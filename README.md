# LUT Studio

Fit a 3D color lookup table, inspect the result on a photograph and export a reusable `.cube` file.

**[▶ Open the color lab](https://amoshu121.github.io/lut-studio/)**　 · 　[Quick start](#fit-a-table)　 · 　[Training](#image-conditioned-training)　 · 　[Checks](https://github.com/amoshu121/lut-studio/actions/workflows/checks.yml)

[![The mountain scene before and after neural grading, with a draggable divider and strength controls](docs/preview.png)](https://amoshu121.github.io/lut-studio/)

*Adaptive at full strength on [Mountain Landscape at Sunset](https://commons.wikimedia.org/wiki/File:Mountain_Landscape_at_Sunset_(50299037338).jpg) by Glacier National Park, public domain.*

### Adaptive neural grading

The browser runs a [trained image encoder and eight learned LUT bases](adaptive.py) on your device. A small convolutional network reads the image alongside channel statistics and predicts a mixture of 3D color transforms. The selected table applies to the whole image. A global LUT cannot make spatially selective edits.

| 150 unseen photographs | Mean PSNR ↑ | Mean absolute RGB error ↓ |
| --- | ---: | ---: |
| Unchanged input | 21.02 dB | 0.0857 |
| Average table across training photos | 21.87 dB | 0.0778 |
| **Adaptive** | **22.48 dB** | **0.0723** |

The experiment uses paired JPEG previews from [MIT–Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/). Expert A supplies the input. Expert C supplies the training target and evaluation reference only. All metrics use 48 × 48 RGB images, with channel values in [0, 1]. They measure resemblance to one editor's rendering at thumbnail resolution. Full-resolution RAW enhancement and aesthetic preference remain untested.

<details>
<summary><b>Reproduce the training or export a table from a new photo</b></summary>

Install PyTorch, torchvision, Pillow and NumPy. Use the [trained weights](weights/adaptive.pt) to export directly.

```sh
python adaptive.py --input docs/reflection.jpg --out outputs/scene.cube
```

For research use, review the [Adobe](https://data.csail.mit.edu/graphics/fivek/legal/LicenseAdobe.txt) and [Adobe–MIT](https://data.csail.mit.edu/graphics/fivek/legal/LicenseAdobeMIT.txt) terms before downloading. Cite Bychkovsky, Paris, Chan and Durand, *Learning Photographic Global Tonal Adjustment with a Database of Input / Output Image Pairs*, CVPR 2011.

```sh
python fivek.py data/five
python adaptive.py --train data/five
python export_web.py
```

Shuffle the FiveK index with seed 121. The first 1,200 scenes train the encoder and decoder, the next 150 select the checkpoint, and the last 150 measure performance. AdamW, a cosine schedule, paired flips and curvature and monotonicity penalties run for 36 epochs. Validation PSNR peaked at epoch 5. [Training history and test results](weights/adaptive.json) · [Browser inference](docs/neural.js)

</details>

### Try a grade

Open a local photo, drag the divider and lower the strength to blend the grade with the original. Export the blended table or save the processed PNG. Images stay in the browser. The preview and PNG are limited to 1,920 pixels on the longer side.

| Profile | Effect | Fitted table |
| --- | --- | --- |
| Ember | Warm highlights and deeper blues | [ember.cube](docs/ember.cube) |
| Lagoon | Cooler shadows with a green tint | [lagoon.cube](docs/lagoon.cube) |
| Silver | Desaturated, slightly cool tones | [silver.cube](docs/silver.cube) |

### Fit a table

The three fixed looks use tables fitted offline. Regenerate them with Python 3.12, or pass aligned RGB samples from your own paired images. Each table stores 729 RGB triplets in red-fastest order.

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

For the optional local UI, install `gradio` and run `python app.py --ckpt checkpoints/best.pth`. Supply trusted checkpoints. The adaptive weights above are specific to the eight-basis network. This separate reference-style GAN requires its own checkpoint.

[Cube I/O](lut_io.py) supports normalized RGB domains. Legacy blue-fastest exports require conversion before reuse.
