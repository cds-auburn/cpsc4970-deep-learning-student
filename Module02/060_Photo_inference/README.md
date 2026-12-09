# Photo classifier

A model somebody else trained. Give it a color photo and it returns 1,000
scores, one for each thing it knows how to name (tiger, bald eagle, golden
retriever, …).

This is the demo for lecture M2-060.

## The model

[MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
from torchvision, with the `IMAGENET1K_V1` weights. It is small: about 2.5
million parameters in a 10 MB file.

It was trained on [ImageNet](https://www.image-net.org/): about 1.28 million
labeled photos in 1,000 classes. On ImageNet's own test photos its top answer
is right about 68% of the time.

Want more?

- [torchvision's models and pretrained weights](https://docs.pytorch.org/vision/stable/models.html)
- [The paper about the network](https://arxiv.org/abs/1905.02244)

## Files

| File | What it is |
|---|---|
| `photo_inference.py` | A script that names what is in all four photos. |
| `photo_model.py` | Helpers: `load_model()` and `prepare_image(path, metadata)`. |
| `prepare_photo_demo.py` | Downloads the weights (about 10 MB). Run it once. |
| `metadata.json` | The 1,000 labels, the image size, each channel's mean and standard deviation, and where the weights come from. |
| `tiger.jpg`, `eagle.jpg`, `retriever.jpg`, `giraffe.jpg` | The four example photos. |

## Setup

You need PyTorch and torchvision (the course image has them). A CPU is fine.
From this folder:

```sh
python prepare_photo_demo.py
python photo_inference.py
```

Only `prepare_photo_demo.py` needs a network connection. It puts the weights
in `artifacts/`, which Git ignores, so run it once on each computer. It checks
the file against the hash in `metadata.json`. If the check fails, delete
`artifacts/` and run it again.

After that everything runs offline. `load_model()` never downloads anything:
if the weights are missing or changed, it stops and says so.

We checked all of this with Python 3.11, PyTorch 2.2.2 and torchvision 0.17.2
on a Mac, using the CPU. We have **not** checked it in the course Docker image
yet.

## Input preparation

The model wants a float32 tensor of shape `(N, 3, 224, 224)`: `N` photos,
three color channels, 224 pixels high and wide. One photo is
`(1, 3, 224, 224)`.

The steps, in order:

1. Open the photo as RGB.
2. Resize it so the shorter side is 256 pixels.
3. Keep the middle 224 by 224 pixels. (The edges are lost!)
4. Divide by 255, so the values run from 0 to 1.
5. Standardize each channel: `(value - mean) / std`, with `metadata["mean"]`
   and `metadata["std"]`. There is one of each for red, green and blue.
6. Move the channels first: `(224, 224, 3)` becomes `(3, 224, 224)`.
7. Stack the photos into `(N, 3, 224, 224)`.

`prepare_image(path, metadata)` does steps 1 to 6 for one photo.

The mean and standard deviation came from the ImageNet training photos. Don't
compute new ones from your own photo!

Don't skip a step, either. Nothing will complain: you just get a wrong answer
with a big score. (Leave out step 4 and the tiger becomes "face powder".)

## Interpreting outputs

`model(batch)` returns shape `(N, 1000)`: 1,000 scores for each photo, in the
order of `metadata["labels"]`. Each score is between 0 and 1, and a photo's
1,000 scores add up to 1.

The largest score is the prediction. `scores.argmax(dim=1)` gives one position
per photo, and `metadata["labels"]` turns a position into a name.

The scores look like probabilities, but don't trust them as probabilities. The
model from `load_model()` ends with a step that rescales each row's scores so
they are positive and add up to 1. We look at that step later in the course.

The model can only answer with one of its 1,000 labels. There is no "giraffe"
among them, and no "I don't know".

## What we got

| Photo | Top three |
|---|---|
| `tiger.jpg` | tiger 0.970, tiger cat 0.030, jaguar 0.000 |
| `eagle.jpg` | bald eagle 0.997, kite 0.003, vulture 0.000 |
| `retriever.jpg` | golden retriever 0.799, cocker spaniel 0.082, bloodhound 0.051 |
| `giraffe.jpg` | cheetah 0.945, llama 0.021, leopard 0.009 |

Other library versions can give slightly different numbers.

## The lecture notebook

The notebook from the lecture is added to this folder after the lecture is
recorded. Open it from here so it can find the helpers, the model files and
the photos. Do the Setup steps above first.

## The photos

All four come from Wikimedia Commons, resized to 960 pixels wide.

| File | Source |
|---|---|
| `tiger.jpg` | [Panthera tigris tigris](https://commons.wikimedia.org/wiki/File:Panthera_tigris_tigris.jpg), John and Karen Hollingsworth, U.S. Fish and Wildlife Service. Public domain. |
| `eagle.jpg` | [Bald eagle closeup](https://commons.wikimedia.org/wiki/File:Bald.eagle.closeup.arp-sh.750pix.jpg), Adrian Pingstone. Public domain. |
| `retriever.jpg` | [Golden Retriever Chewing A Stick](https://commons.wikimedia.org/wiki/File:Golden_Retriever_Chewing_A_Stick.jpg), Commons user Cheetyuh. CC0. |
| `giraffe.jpg` | [Giraffe at Nairobi National Park, Kenya](https://commons.wikimedia.org/wiki/File:Giraffe_at_Nairobi_National_Park,_Kenya.jpg), an official White House photo. Public domain. |

The weights are torchvision's, under its
[BSD 3-Clause license](https://github.com/pytorch/vision/blob/main/LICENSE).
