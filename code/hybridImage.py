from matplotlib import pyplot as plt

from derivative import build_gaussian_kernel
from convolution import Convolution
from align_images import align_images
from utils import load_image, show
import numpy as np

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

def compute_log_fourier(image):
    """Computes log magnitude of 2D Fourier Transform: log(1 + |FFTShift(FFT2(I))|)"""
    # Convert to 2D grayscale if image has multiple channels
    if image.ndim == 3:
        image = np.mean(image, axis=2)
        
    fft = np.fft.fft2(image)
    fft_shifted = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shifted)
    
    # Adding 1 avoids log(0) and anchors minimum background value to 0
    return np.log(1 + magnitude)

def visualize_hybrid_and_fft(image1, image2, sigma1, sigma2, pts1, pts2):
    # Get all 5 stages from hybrid pipeline
    im1, im2_aligned, low_pass, high_pass, hybrid = hybrid_image(
        image1, image2, sigma1, sigma2, pts1, pts2
    )
    
    stages = [
        ("Image 1 (Low)", im1),
        ("Image 2 Aligned (High)", im2_aligned),
        ("Low-Pass Filtered", low_pass),
        ("High-Pass Filtered", high_pass),
        ("Hybrid Image", hybrid)
    ]
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    
    for idx, (title, img) in enumerate(stages):
        # Top Row: Spatial Domain Images
        axes[0, idx].imshow(img, cmap='gray')
        axes[0, idx].set_title(title, fontsize=11, fontweight='bold')
        axes[0, idx].axis('off')
        
        # Bottom Row: Frequency Domain Log Magnitudes
        log_fft = compute_log_fourier(img)
        axes[1, idx].imshow(log_fft, cmap='gray')
        axes[1, idx].set_title(f"FFT: {title}", fontsize=10)
        axes[1, idx].axis('off')
        
    plt.tight_layout()
    plt.show()

# Example Call:
# visualize_hybrid_and_fft(im1, im2, sigma1=3.0, sigma2=3.0, pts1=pts1, pts2=pts2)
