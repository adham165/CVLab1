# Assignment 1: Fine Detail and the Big Picture

**Team Members:**
- Badr Elsayed
- Adham Anas
- [Third Member Name] — [ID]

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
