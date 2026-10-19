# Assignment 1: Fine Detail and the Big Picture

**Team Members:**
- Badr Elsayed
- Adham Anas
- [Third Member Name] — [ID]

---

## Part 1: Fine Details

### 1.1 Convolution

We implemented 2-D convolution from scratch and used zero padding so that the
output has the same spatial dimensions as the input. The implementation supports
three execution strategies:

1. **Vectorized convolution:** `sliding_window_view` creates all image patches
   and `tensordot` computes their products with the flipped kernel.
2. **Loop convolution:** each output pixel is computed explicitly by multiplying
   the corresponding patch by the 180-degree rotated kernel and summing.
3. **SVD/separable convolution:** the kernel is decomposed with SVD. If its
   numerical rank is one, the 2-D operation is replaced by two 1-D operations;
   otherwise the vectorized implementation is used.

The convolution convention is therefore

$$
(I * K)(y,x)=\sum_u\sum_v I(y-u,x-v)K(u,v).
$$

#### Correctness

The three implementations were compared against
`scipy.signal.convolve2d(..., mode="same")` using both a separable Sobel-like
kernel and a non-separable kernel. All comparisons returned `True`:

| Kernel | Vectorized vs. SciPy | Loop vs. SciPy | SVD vs. SciPy |
| :--- | :---: | :---: | :---: |
| Separable `[[1,2,1],[0,0,0],[-1,-2,-1]]` | True | True | True |
| Non-separable test kernel | True | True | True |

These checks validate both the kernel flip and the padding/output-size
handling.

#### Runtime comparison

The notebook measures execution time for odd kernel sizes from 3 through 31
using normalized, separable Gaussian-like kernels. The loop implementation
performs the most individual Python operations and grows the slowest as the
kernel becomes larger. The vectorized implementation is substantially faster
because the inner products execute in NumPy. The SVD/separable implementation
uses the smallest number of operations for rank-one kernels and is the most
appropriate method for large separable Gaussian filters. The timing plot is
generated in the Part 1.1 notebook cell.

### 1.2 Finite-Difference Derivatives

For the grayscale facade image, we used centered finite differences:

$$
D_x=[1\;\;0\;\;-1],\qquad
D_y=\begin{bmatrix}1\\0\\-1\end{bmatrix}.
$$

The horizontal and vertical derivatives are

$$
I_x=I*D_x,\qquad I_y=I*D_y,
$$

and the edge strength is the gradient magnitude

$$
G=\sqrt{I_x^2+I_y^2}.
$$

The resulting derivative images show intensity changes in the corresponding
directions, while the gradient-magnitude image highlights facade boundaries,
window edges, and other high-contrast structures. Thresholding the magnitude
also produces a binary edge visualization.

![Finite-difference derivative results](images/part1_output/finiteDifferenceOperator.png)

### 1.3 Difference of Gaussians

To make the derivative less sensitive to high-frequency noise, we first
constructed a normalized Gaussian kernel with $\sigma=2.0$ and combined it
with the same centered derivative filters. The effective filters are

$$
D_x^{\mathrm{DoG}}=D_x*G_\sigma,\qquad
D_y^{\mathrm{DoG}}=D_y*G_\sigma.
$$

We then computed

$$
G_{\mathrm{DoG}}
=\sqrt{(I*D_x^{\mathrm{DoG}})^2+(I*D_y^{\mathrm{DoG}})^2}.
$$

Compared with the raw finite-difference result, DoG suppresses small texture
variations and produces cleaner, more stable structural edges. This smoothing
is also useful later in the assignment because seam energies should emphasize
meaningful boundaries rather than isolated noise.

![Difference-of-Gaussians derivative results](images/part1_output/DoG.png)

---

## Part 2: The Big Picture

### 2.1 Hybrid Images

Hybrid images combine the low frequencies of one aligned image with the high
frequencies of another. We selected corresponding points in the two images
(the eye locations for the man/cat examples), warped the second image to the
first, and used Gaussian filtering with $\sigma=5.0$:

$$
L(I_1)=G_{\sigma_1}*I_1,
$$

$$
H(I_2)=I_2-(G_{\sigma_2}*I_2),
$$

$$
I_{\mathrm{hybrid}}=L(I_1)+H(I_2).
$$

The low-pass component retains the broad shapes of the first image, while the
high-pass component contributes fine edges from the aligned second image. At
close viewing distances the high-frequency image dominates; from farther away,
the low-frequency image becomes more noticeable. The notebook applies this
pipeline to the man/cat pair and also tests man/panda and panda/cat pairs.

| Stage | Purpose |
| :--- | :--- |
| Original image 1 | Source of low frequencies |
| Aligned image 2 | Source of high frequencies |
| Low-pass image | Smooth structure from image 1 |
| High-pass image | Fine detail from image 2 |
| Hybrid image | Sum of the two frequency bands |

The notebook also displays the log-magnitude Fourier spectrum for every stage.
The low-pass spectrum is concentrated near the center, whereas the high-pass
spectrum contains stronger outer-frequency content. The hybrid spectrum
contains contributions from both regions.

![Man input used for the hybrid experiment](images/part2_frequencies/hybrid_man.jpg)
![Cat input used for the hybrid experiment](images/part2_frequencies/hybrid_cat.jpg)

### 2.2 Aliasing and Anti-Aliasing

We downsampled the rings image by a factor of four in two ways:

1. Direct subsampling, taking every fourth row and column.
2. Gaussian prefiltering followed by the same subsampling.

Direct subsampling violates the sampling requirement when the image contains
frequencies above the new Nyquist limit. The rings therefore develop false
patterns, moire, and apparent changes in spacing. Gaussian prefiltering removes
much of this high-frequency content before decimation, producing a smoother
and more faithful result.

| Operation | Expected observation |
| :--- | :--- |
| Direct downsampling | Strong aliasing and false low-frequency patterns |
| Gaussian downsampling | Reduced aliasing, but less fine detail |

The same principle explains why a real repeating texture such as brick can
alias less obviously than the synthetic rings: the brick image contains
irregularity and broadband detail, while the regular rings make sampling
artifacts immediately visible.

![Rings image used for the aliasing experiment](images/part2_frequencies/rings.png)
![Brick texture used for comparison](images/part2_frequencies/brick.png)

### 2.3 Gaussian and Laplacian Pyramids

The Gaussian pyramid was built recursively. At each level, the image is
smoothed with a separable five-tap Gaussian filter

$$
\frac{1}{16}[1\;\;4\;\;6\;\;4\;\;1]
$$

in both directions and then downsampled by two. The resulting levels represent
the image at progressively coarser spatial scales.

The Laplacian pyramid stores the detail removed between adjacent Gaussian
levels:

$$
L_i=G_i-\operatorname{up}(G_{i+1}),
$$

where upsampling inserts zeros, applies the same Gaussian reconstruction
filter, and compensates for the factor-of-two sampling change. The final
Laplacian level is the coarsest Gaussian level.

The facade experiment uses five levels. The Gaussian pyramid shows decreasing
resolution and retained large-scale structure. The Laplacian pyramid shows
fine edges at early levels and increasingly broad structures at later levels.
Adding the reconstructed levels from coarse to fine recovers the original
image, subject to the normal boundary and cropping effects of the filters.

### 2.4 Multiresolution Blending

For blending, we constructed Laplacian pyramids $L_1$ and $L_2$ for the two
images and a Gaussian pyramid $G_M$ for the mask. Each level is combined as

$$
B_i=G_{M,i}L_{1,i}+(1-G_{M,i})L_{2,i},
$$

then the blended Laplacian pyramid is reconstructed.

#### Apple-orange blend

The first experiment uses a half-white/half-black mask for the apple and orange
images. A hard cut creates an abrupt seam at the mask boundary. Pyramid
blending transitions across several scales, so low-frequency illumination and
color change gradually while high-frequency details remain local. The result
is the characteristic seamless “oraple” appearance.

![Apple source image](images/part2_frequencies/apple.jpg)
![Orange source image](images/part2_frequencies/orange.jpg)

#### Irregular mask and color blending

The second experiment aligns the man and cat images and blends them with the
provided irregular mask. The notebook visualizes $M L_1$, $(1-M)L_2$, and their
sum at every pyramid level, making the contribution of each source explicit.
For color images, blending is performed independently for the three channels
and the channels are stacked again to form the final RGB result. This avoids
the grayscale-only limitation and preserves color transitions across the
irregular boundary.

The same procedure can be applied to the supplied hand/eye pair: align the
eye to the palm, create an irregular binary mask around the inserted region,
and blend the two Laplacian pyramids using the Gaussian mask pyramid. This
exercise tests the method on a non-rectangular boundary, where a hard cut is
especially noticeable.

![Hand image for the irregular-mask exercise](images/part2_frequencies/hand.jpg)
![Eye image for the irregular-mask exercise](images/part2_frequencies/eye.jpg)

The multiresolution method is preferable to a pixelwise hard cut because it
reduces visible seams while preserving high-frequency features on the correct
side of the mask.

---

## Part 3: Seam Carving

### 3.1 Finding & Removing Seams

We resize images content-aware by finding and removing the lowest-energy 8-connected vertical seams one by one.

#### 1. Results

| Energy Map | Removed Seams (30% in Red) | Carved Result (RGB) |
| :---: | :---: | :---: |
| ![Energy Map](output/part3/tower_energy.png) | ![Removed Seams](output/part3/tower_seams.png) | ![Carved Output](output/part3/tower_carved.png) |

#### 2. How the Dynamic Program Finds the Cheapest Seam

- **Energy:** We compute the gradient magnitude $\sqrt{dx^2 + dy^2}$ using our finite difference filters on the grayscale image.
- **DP Table:** We compute the cumulative minimum energy $M(y, x)$ row by row:
  $$M(y, x) = E(y, x) + \min \big( M(y-1, x-1), \; M(y-1, x), \; M(y-1, x+1) \big)$$
- **Backtracking:** We pick the minimum value in the bottom row $\arg\min_x M(H-1, x)$ and trace back up to row $0$ using back-pointers to extract the cheapest seam.
- **Carving:** The seam is deleted across all 3 color channels, reducing width by 1 pixel. The energy is recomputed and repeated.

#### 3. Why Trying Every Possible Seam Would Take Forever

- At each row, every pixel has up to **3** choices in the row below.
- For an image of size $H \times W$, the total number of possible seams is:
  $$\text{Total Seams} \approx W \times 3^{H-1}$$
- For Broadway Tower ($714 \times 484$), this yields:
  $$484 \times 3^{713} \approx 10^{343} \text{ possible seams}$$
- Exhaustive search would take longer than the age of the universe.
- **Dynamic programming** reuses overlapping subproblems, reducing complexity to **$O(H \cdot W)$**, finding each seam in milliseconds.

---

### 3.2 Results and Comparisons

We narrow images by 30% width and compare Seam Carving with **Standard Resizing** (squashing) and **Center Cropping**.

#### 1. Energy Functions Comparison (Finite Difference vs. Difference of Gaussians)

| Original Image | Seams via Finite Difference (1.2) | Seams via DoG (1.3) |
| :---: | :---: | :---: |
| ![Original](images/part3_seams/rocket.jpg) | ![FD Seams](output/part3/rocket_seams_fd.png) | ![DoG Seams](output/part3/rocket_seams_dog.png) |

**Difference between the two energy functions:**
- **Finite Differences (1.2):** Sensitive to high-frequency pixel noise and subtle local texture variations. Seams tend to zigzag more around fine details.
- **DoG (1.3):** Incorporates Gaussian smoothing before differentiation, removing high-frequency noise and emphasizing true structural edges. Seams are smoother, more coherent, and steer clear of broader salient regions.

---

#### 2. Comparison on Starter Pack & Extra Images

##### (1) Rocket (`rocket.jpg`)
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/rocket.jpg) | ![Resized](output/part3/rocket_resized.png) | ![Cropped](output/part3/rocket_cropped.png) | ![Carved](output/part3/rocket_carved.png) |

##### (2) Home (`home.jpg`)
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/home.jpg) | ![Resized](output/part3/home_resized.png) | ![Cropped](output/part3/home_cropped.png) | ![Carved](output/part3/home_carved.png) |

##### (3) Starry Night (`starry_night.jpg`)
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/starry_night.jpg) | ![Resized](output/part3/starry_night_resized.png) | ![Cropped](output/part3/starry_night_cropped.png) | ![Carved](output/part3/starry_night_carved.png) |

##### (4) Extra 1: Landscape (`1.jpg`)
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/extra/1.jpg) | ![Resized](output/part3/1_resized.png) | ![Cropped](output/part3/1_cropped.png) | ![Carved](output/part3/1_carved.png) |

##### (5) Extra 2: Abstract Flow (`2.jpg`)
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/extra/2.jpg) | ![Resized](output/part3/2_resized.png) | ![Cropped](output/part3/2_cropped.png) | ![Carved](output/part3/2_carved.png) |

##### (6) Extra 3: Person / Portrait (`3.jpg`) — Distortion Case
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/extra/3.jpg) | ![Resized](output/part3/3_resized.png) | ![Cropped](output/part3/3_cropped.png) | ![Carved](output/part3/3_carved.png) |

##### (7) Extra 4: Symmetrical Face Portrait (`4.jpg`) — Severe Failure Case
| Original | Resized (Scaling) | Cropped (Center) | Seam Carved (Failed) |
| :---: | :---: | :---: | :---: |
| ![Original](images/part3_seams/extra/4.jpg) | ![Resized](output/part3/4_resized.png) | ![Cropped](output/part3/4_cropped.png) | ![Carved](output/part3/4_carved.png) |

---

#### 3. Analysis: Where Seam Carving Succeeds vs. Fails

- **Where it succeeds (e.g. `1.jpg` lake landscape):** Images with expansive, low-energy backgrounds (skies, water, smooth gradients). Seams safely pass through the uniform water and sky, preserving the aspect ratio of the mountains and shoreline without squashing them (unlike resizing) or losing perimeter content (unlike cropping).
- **Why it fails on the failure cases (`3.jpg` and `4.jpg` face portraits):**
  - **Human facial anatomy & symmetry:** Faces have smooth, low-gradient skin areas (cheeks, forehead, chin) surrounded by high-contrast features (eyes, eyebrows, nose bridge, lips). Seams gravitate heavily toward the flat skin regions while dodging the eyes and nose.
  - In `4.jpg`, removing vertical seams through the cheeks narrows the face unnaturally while leaving the outer ear edges and cheekbones bulging, completely warping skull proportions and destroying natural bilateral symmetry. Once background pixels are exhausted, seam carving cannot preserve human anatomical structure.

---

## Bonus: Object Removal and Insertion

### 1. Results

| Photo with Mask (in Red) | Object Removed ($k$ Seams) | Width Restored (New Seams in Green) |
| :---: | :---: | :---: |
| ![Masked](output/part3/bonus_mask.png) | ![Removed](output/part3/bonus_removed.png) | ![Restored](output/part3/bonus_restored.png) |

---

### 2. Why $k$ Seams Come from the Copy, Not by Inserting the Cheapest Seam $k$ Times

- If we repeatedly find and duplicate the single cheapest seam on the reduced image $k$ times, the exact same seam path (or adjacent identical pixels) is chosen repeatedly. This causes a **noticeable stretched blur or unnatural repeated stripe** along that single vertical line.
- Instead, finding all $k$ optimal seams on a **copy** of the reduced image identifies $k$ *distinct, distributed* low-energy paths across the image.
- Duplicating those $k$ distinct paths spreads the inserted pixels naturally throughout flat, inconspicuous regions, restoring the original width seamlessly without visible banding artifacts.
