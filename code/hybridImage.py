from matplotlib import pyplot as plt

from derivative import build_gaussian_kernel
from convolution import Convolution
from align_images import align_images
from utils import load_image, show

def hybrid_image(image1, image2, sigma1, sigma2, pts1, pts2):
    # 1. Align the second image to the first
    aligned_im2 = align_images(image1, image2, pts1, pts2) 
    
    # 2. Create Gaussian kernels
    kernel1 = build_gaussian_kernel(sigma1)
    kernel2 = build_gaussian_kernel(sigma2)

    # 3. Low-pass the first image (which was our anchor, so we use original image1)
    c1 = Convolution(kernel1)
    c1.padMode = 'reflect'
    low_frequencies = c1.convolve(image1)

    # 4. High-pass the second aligned image
    c2 = Convolution(kernel2)
    c2.padMode = 'reflect'
    low_frequencies_image2 = c2.convolve(aligned_im2)
    high_frequencies = aligned_im2 - low_frequencies_image2

    # 5. Add the two together
    hybrid = low_frequencies + high_frequencies
    
    return image1, aligned_im2, low_frequencies, high_frequencies, hybrid


