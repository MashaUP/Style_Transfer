# Style transfer on piano-rolls

**Take the harmony of one song and the manner of another. Conditional diffusion on symbolic music, built for the Sapienza GenAI Hackathon 2026.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

![The same test item from the two generators](docs/img/two-generators.png)

Given a fragment **X** (the content) and one example **Z** in another style, the model writes eight new bars that keep the harmony of X and sound like Z. There is no melody to copy from: the solution **Y** is never used, neither in training nor in generation.

## Two generators

| | U-Net ([`diffusion_v2/`](diffusion_v2)) | Diffusion Transformer ([`Diffusion_Transformer/`](Diffusion_Transformer)) |
|:--|:--|:--|
| Size | 12.7 M parameters | 13.2 M parameters |
| How the content gets in | As a 12-row map of pitch classes over time | The same |
| How the style gets in | A 256-value vector from Z that scales and shifts every block (AdaGN) | A style vector that modulates every transformer block |
| From roll to notes | A decoder guided by the statistics of the target style | A plain threshold, no style statistics |
| Weights | In the repository | Not in the repository |

Both denoise a 6-channel roll (5 pitched tracks and drums, 128 pitches, 128 sixteenth notes) with 50 DDIM steps, and have two separate guidance weights: one for the content, one for the style. Drums are copied from X.

**Training without the answer.** Each training pair is a song and a *different* song of the same style. The network learns to rebuild the first from its own pitch classes plus the style of the second, so Y is never needed.

## Results

The score is the harmonic mean of content preservation (CP: do the pitch classes match X?) and style fit (SF: do four histograms match the target style?).

| Validation, 60 items | CP | SF | Score |
|:--|--:|--:|--:|
| U-Net, first decoder | 0.857 | 0.618 | 0.716 |
| U-Net, decoder tuned on 600 configurations | 0.857 | 0.654 | **0.740** |

Every configuration is in [`sweep_v2_results.csv`](diffusion_v2/sweep_v2_results.csv). The decoder was chosen on these same 60 items, so 0.740 is an optimistic estimate.

## What the metric does not hear

The figure at the top is the most useful thing we learned. The score only looks at *pitch classes* (C, D, E...), never at the octave. The source reaches the model as pitch classes too, so nothing says where on the keyboard a note belongs.

- The U-Net decoder moves each pitch class to the octave the target style uses most: notes stay in one register.
- The Transformer has no such step. In its submission the median moment plays **one pitch class across eight octaves**, and 30% of the notes fall outside a piano.

The second one is legal, even plausible for the metric, and unlistenable. Also, our tuned decoder reads the official style profiles, the same statistics used to compute SF: part of its gain is fitting the metric, not music.

## Find your way around

| Path | Content |
|:--|:--|
| [`diffusion_v2/diffusion.py`](diffusion_v2/diffusion.py) | Model, noise schedule, DDIM sampling with two guidance weights |
| [`diffusion_v2/dataset_diffusion.py`](diffusion_v2/dataset_diffusion.py) | Training pairs without Y |
| [`diffusion_v2/decode.py`](diffusion_v2/decode.py) | From the generated roll to notes: density, register, duration, velocity |
| [`diffusion_v2/generate_submission_v2.py`](diffusion_v2/generate_submission_v2.py) | Generates the whole test set with the tuned settings |
| [`diffusion_v2/test/`](diffusion_v2/test) | Decoder experiments and diagnostics |
| [`Diffusion_Transformer/`](Diffusion_Transformer) | The Transformer: inference script and Kaggle notebook |
| [`utility/`](utility) | Official package of the hackathon: data, metric, submission format |
| [`outputs/submission.csv`](outputs/submission.csv) | Last submission (Transformer). The U-Net one is in the [commit of 3 June](https://github.com/MashaUP/GenAI_Hackathon/blob/e843f818bcdbf829d3676af99eccb17bdf3f7653/outputs/submission.csv) |

## Run it

The competition dataset is private and is not here: without it you can read the code, not reproduce the numbers. If you have it, unzip it into `data/` (`manifest.csv`, the rolls and `style_profiles/`), then:

```bash
pip install -r requirements.txt
cd diffusion_v2
python generate_submission_v2.py      # writes ../outputs/submission.csv
```

[`local_diffusion_run_all.ipynb`](diffusion_v2/local_diffusion_run_all.ipynb) trains, evaluates and generates in one go; the Kaggle notebook does the same there. The Transformer script still contains a Windows path of ours at the top: change `WORKSPACE_DIR` before running it outside Kaggle.

## What we would do next

- Add the register to the conditioning, so the octave is learned and not repaired afterwards.
- Score with something that hears octaves and voices, or simply ask people.

## Team

[Andrea Masciarelli](https://github.com/MashaUP), [Luca Zualdi](https://github.com/Zunza5)

Our code is under the [MIT license](LICENSE). `utility/` belongs to the organisers of the hackathon.
