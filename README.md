# LUT Studio

[![Checks](https://github.com/amoshu121/lut-studio/actions/workflows/checks.yml/badge.svg)](https://github.com/amoshu121/lut-studio/actions/workflows/checks.yml)

Learn an RGB color transform from a reference image, then export the lookup table to a color grading tool. The training pipeline supports a direct residual decoder, a mixture of bases and a conditional 3D convolutional generator.

## Try the sampler

With Python 3.12 in a fresh environment, fit a 9³ grid to an analytic warm tone curve on synthetic RGB samples. The demo saves `outputs/warm.cube`, loads it again and reports reconstruction error on those same samples.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v test_lut
```

This small example optimizes the lookup table directly. The image-conditioned model requires separate training.

## Train on your own image pairs

Place original and graded RGB files with matching names under `data/original` and `data/graded`. Use enough pairs for separate training and validation batches.

```sh
python train.py --content_dir data/original --target_dir data/graded --generator_arch gan3d --lut_size 17 --save_dir checkpoints
python export_lut.py --ckpt checkpoints/best.pth --style reference.jpg --lut_path outputs/grade.cube
```

For the local UI, install `gradio` and run `python app.py --ckpt checkpoints/best.pth`. Supply trusted checkpoints only. Training images, third-party presets and trained weights are excluded.

## Where to look

- The [generator factory](modules/model_factory.py) selects the decoder from checkpoint settings.
- The [sampler](modules/lut3d.py) interpolates eight corners per pixel and propagates gradients back to the grid.
- [Cube I/O](lut_io.py) converts between red-fastest files and internal RGB tensor indices. Only normalized domains are supported. Tables exported by older blue-fastest builds require conversion before reuse.
- [Tests](test_lut.py) check the first nonblack entry against a known identity table, plus batched interpolation, gradients and an untrained ResNet forward pass.
