# Image filters and seam carving

Classic image tricks, written from scratch with NumPy.

## Seam carving

Squashing a photo to make it narrower distorts everything in it. Seam carving removes the least interesting path of pixels instead, one at a time. Here the photo loses 30% of its width:

| Paths to remove | Result |
|---|---|
| ![Seams in red](output/part3/tower_seams.png) | ![Narrower photo](output/part3/tower_carved.png) |

The same idea can erase an object and then fill the photo back to its old width. It has limits: it ruined a close-up of a face, because there were no boring paths left to remove.

## Also here

- **Edge detection**, plain and with smoothing first
- **Hybrid images** that look like a cat up close and a man from far away
- **Blending** two photos without a visible join, such as half an apple and half an orange
- **Shrinking images** without strange patterns appearing

Everything is in `code/lab.ipynb`, and [REPORT.md](REPORT.md) shows all the results.

## Run it

```bash
pip install -r requirements.txt jupyterlab
jupyter lab code/lab.ipynb
```

## Made by

Adham Anas and Badr Elsayed, for a computer vision course at Alexandria University. The helpers for loading and lining up images came with the course. Image sources are in [CREDITS.md](CREDITS.md).
