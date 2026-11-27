# Methodology

## 1. Model

VGG16 pretrained on ImageNet (`torchvision.models.VGG16_Weights.DEFAULT`). Only `model.features` (the 13 convolutional layers plus ReLU/pooling) is used. The model is set to `eval()`, every parameter has `requires_grad=False`, and ReLUs are made non-in-place so captured convolution outputs are never overwritten.

Convolutional layer names map to indices in `model.features`:

| name | index | name | index | name | index |
|---|---|---|---|---|---|
| conv1_1 | 0 | conv3_1 | 10 | conv4_3 | 21 |
| conv1_2 | 2 | conv3_2 | 12 | conv5_1 | 24 |
| conv2_1 | 5 | conv3_3 | 14 | conv5_2 | 26 |
| conv2_2 | 7 | conv4_1 | 17 | conv5_3 | 28 |
| | | conv4_2 | 19 | | |

Layers can be given as `conv4_3`, `features.21`, `"21"` or `21`. The activation is taken at the convolution output (before ReLU).

## 2. Preprocessing

PIL (RGB) -> `uint8` array -> float in [0, 1] -> ImageNet normalisation `(x - mean) / std` with mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` -> tensor `(1, 3, H, W)`. Converting back reverses the normalisation and clamps to [0, 1]. During Deep Dream the tensor is clamped per channel to the range that corresponds to valid pixel values.

## 3. Feature maps

A forward pass stops at the deepest requested layer; activations of all requested layers are collected. Each layer yields a tensor `(C, H, W)`. For display, `N` channels are selected (default: highest mean activation, alternatively the first N), capped at `C`, and each channel is min-max normalised independently.

## 4. Deep Dream

Let `F(x)` be the activation of the chosen layer and

```
L(x) = mean(F(x))            (objective "mean"; "l2" uses mean(F(x)^2))
x_{t+1} = x_t + eta * g_t,   g_t = (dL/dx_t) / (mean|dL/dx_t| + 1e-8)
```

* The only tensor with `requires_grad=True` is the image. `loss.backward()` therefore yields a gradient for the image only.
* The gradient is normalised by its mean absolute value so the learning rate has a similar meaning for every layer, whatever the activation scale.
* **Jitter:** before each step the image is rolled by a random offset in `[-jitter, jitter]` pixels in both directions, and rolled back after the update. This reduces fixed-grid artefacts.
* **Clamping:** after each step pixels are limited to the valid colour range.

### Octaves

For `k = octaves-1 ... 0` the original is resized to `size / octave_scale^k` (smallest first):

```
detail = 0
for each scale (small -> large):
    original_s = resize(original, scale)
    detail     = resize(detail, scale)
    dream      = gradient_ascent(original_s + detail)
    detail     = dream - original_s
return dream (full size)
```

The detail added by smaller scales is carried upward, so coarse patterns found at low resolution are refined at higher resolution. If the image is too small (smallest scale below 48 px) the number of octaves is reduced with a warning.

## 5. Parameters

| parameter | effect |
|---|---|
| `layer` | which patterns are amplified; deeper layers tend to give larger, more complex motifs |
| `iterations` | more steps = stronger effect |
| `learning_rate` | step size on the normalised gradient; too large gives noisy/saturated images |
| `octaves` / `octave_scale` | number of scales / ratio between them |
| `jitter` | random shift size; 0 disables it |
| `objective` | `mean` or `l2` |

## 6. Limitations

* Channels and layers do not correspond to human-readable concepts; descriptions of what they "detect" are tendencies observed in images.
* The look of a dream depends heavily on the input image, layer, and settings, and on the model's training data (ImageNet).
* Running on CPU works but is slow for large images and many octaves.

## References

- Mordvintsev, Olah, Tyka. *Inceptionism: Going Deeper into Neural Networks* (Google Research Blog, 2015).
- Simonyan & Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition* (2014).
