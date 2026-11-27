# Deep Dream & Feature Map Visualizer

An educational deep-learning project that shows how a pretrained CNN (VGG16) responds to an image internally: first by **visualizing intermediate feature maps**, then by **running Deep Dream**, i.e. gradient *ascent* on the input image of a frozen network.

> Normal training changes the **weights** to **reduce** a loss.
> Deep Dream keeps the model **fixed** and changes the **input image** to **increase** selected activations.

## Features

- VGG16 (ImageNet) feature extraction with torchvision's modern weights API
- Intermediate feature-map grids and shallow-vs-deep layer comparison
- Real gradient-ascent Deep Dream (forward pass, activation objective, backward pass, gradient w.r.t. the input, update). No filters or fake effects
- Multi-scale (octave) optimization with jitter and detail re-injection
- Layer comparison and parameter experiments (learning rate, iterations, octaves)
- Automatic CPU/GPU selection (works on CPU, just slower)
- Reproducible experiments (seed, YAML config) and automatically saved outputs
- Readable errors for missing images, invalid layers, bad files, too many requested channels

## Concept

Let `F(x)` be the activation of a chosen convolutional layer for image `x`, and `L(x) = mean(F(x))`. Deep Dream repeats

```
x_{t+1} = x_t + eta * dL/dx_t
```

where `eta` is the step size. The CNN weights never change. The pixels move in the direction that makes the layer respond more strongly, which amplifies the patterns the layer is sensitive to. Doing this at several image scales (octaves) produces richer structures than a single resolution. Details are in [`docs/methodology.md`](docs/methodology.md).

## Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[Preprocessing<br/>RGB, resize, ImageNet normalisation]
    B --> C[Frozen VGG16<br/>requires_grad = False]
    C --> D[Intermediate Conv Layer]
    D --> E[Activation Objective<br/>L = mean of activation]
    E --> F[Backward Pass<br/>gradient w.r.t. INPUT]
    F --> G[Gradient Ascent<br/>x = x + lr * grad]
    G -->|repeat, per octave| C
    G --> H[Dream Image]
    D -.-> I[Feature Map Grids]
```

## Project structure

```text
deep-dream-feature-visualizer/
├── README.md  requirements.txt  LICENSE  .gitignore
├── notebooks/deep_dream_feature_visualizer.ipynb   # main interactive demo
├── src/
│   ├── model.py            # VGG16 loading/freezing, layer names
│   ├── preprocessing.py    # PIL <-> tensor conversion
│   ├── feature_maps.py     # activation extraction, channel selection
│   ├── deep_dream.py       # gradient ascent, octaves
│   ├── visualization.py    # all Matplotlib figures
│   └── utils.py            # config, device, paths, errors
├── configs/config.yaml     # defaults for notebook and script
├── scripts/run_deep_dream.py
├── data/input/             # put your image here (see data/README.md)
├── outputs/{feature_maps,deep_dream,comparisons}/
└── docs/methodology.md
```

## Installation

Python 3.10 or 3.11 is recommended.

```bash
git clone <repository>
cd deep-dream-feature-visualizer
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch first by following the selector at <https://pytorch.org/get-started/locally/>, then run the command above. The first run downloads the VGG16 weights (~528 MB) and caches them.

## Add an input image

Copy any image into `data/input/`. See [`data/README.md`](data/README.md) for royalty-free sources such as Unsplash. No image is bundled, to avoid licensing issues.

## Running the notebook

```bash
jupyter notebook notebooks/deep_dream_feature_visualizer.ipynb
```

Run the cells top to bottom. The notebook follows 14 sections: introduction, setup, loading VGG16, loading the image, exploring layers, feature-map extraction and comparison, basic Deep Dream, multi-scale Deep Dream, layer comparison, parameter experiments, final results, what we learned, and a conclusion. Figures are saved to `outputs/`.

## Running from the command line

```bash
python scripts/run_deep_dream.py
```

```bash
python scripts/run_deep_dream.py \
    --image data/input/example.jpg \
    --layer features.28 \
    --iterations 40
```

Other options: `--layer conv4_3`, `--learning-rate`, `--octaves`, `--octave-scale`, `--jitter`, `--max-size 384` (faster on CPU), `--cpu`, `--overwrite`, `--config path.yaml`. The dream image goes to `outputs/deep_dream/` and an original-vs-dream comparison to `outputs/comparisons/`.

## Configuration

All defaults live in [`configs/config.yaml`](configs/config.yaml):

```yaml
deep_dream:
  layer: features.28     # conv5_3 (names like conv4_3 also work)
  iterations: 40
  learning_rate: 0.01
  octaves: 3
  octave_scale: 1.4
  jitter: 8
visualization:
  feature_maps: 16
```

| parameter | what it does |
|---|---|
| `layer` | which layer's activations are amplified |
| `iterations` | gradient-ascent steps per octave |
| `learning_rate` | step size on the normalised gradient |
| `octaves`, `octave_scale` | number of scales, ratio between scales |
| `jitter` | random shift (pixels) to avoid grid artefacts |

## Layers

Run `print_layer_table(model)` (Section 5 of the notebook) for the full index map. Convolutional layers: `conv1_1 (0)`, `conv1_2 (2)`, `conv2_1 (5)`, `conv2_2 (7)`, `conv3_1 (10)`, `conv3_2 (12)`, `conv3_3 (14)`, `conv4_1 (17)`, `conv4_2 (19)`, `conv4_3 (21)`, `conv5_1 (24)`, `conv5_2 (26)`, `conv5_3 (28)`.

## Results

After running the notebook, your figures appear in `outputs/`. To show them here, copy the ones you like to `docs/images/` (create it), add them with `git add -f`, and embed them, for example:

```markdown
![Layer comparison](docs/images/layer_comparison.png)
```

## Tips and troubleshooting

- **Slow on CPU:** lower `image.max_size` (e.g. 320), `octaves` or `iterations`.
- **Out of GPU memory:** lower `image.max_size`.
- **"Input image not found":** put an image in `data/input/`.
- **"Invalid layer":** the message lists the valid names.
- **Subtle effect:** try an earlier layer, a higher `learning_rate`, or more `iterations`.
- Outputs are never overwritten by default (`_001`, `_002`, ... are appended). Set `output.overwrite: true` or pass `--overwrite` to change that.

## License

MIT, see [LICENSE](LICENSE). Replace `<Your Name>` with your name.

## References

- Mordvintsev, Olah, Tyka, *Inceptionism: Going Deeper into Neural Networks*, 2015.
- Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, 2014.
