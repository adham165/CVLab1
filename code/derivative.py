import numpy as np

from convolution import Convolution
from utils import load_image, save_image, show

def finiteDifferenceOperator(inputMatrix):
    Dx = np.array([[1, 0, -1]])
    Dy = np.array([[1], [0], [-1]])

    conv_x = Convolution(Dx)
    conv_y = Convolution(Dy)

    dx = conv_x.convolve(inputMatrix)
    dy = conv_y.convolve(inputMatrix)

    diff_matrix = np.hypot(dx, dy)

    return {
        "dx": dx,
        "dy": dy,
        "diff_matrix": diff_matrix
    }

def build_gaussian_kernel(sigma):
    k = int(np.ceil(3 * sigma))
    coords = np.arange(-k, k + 1)
    x, y = np.meshgrid(coords, coords)
    kernel = (1.0 / (2 * np.pi * sigma**2)) * np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)
    return kernel

def DoG(inputMatrix, sigma):
    gaussian_kernel = build_gaussian_kernel(sigma)
    
    Dx = np.array([[1, 0, -1]])
    Dy = np.array([[1], [0], [-1]])
    
    # Create the DoG filters
    DoG_x_kernel = Convolution(Dx).convolve(gaussian_kernel)
    DoG_y_kernel = Convolution(Dy).convolve(gaussian_kernel)
    
    # Apply to image
    img_dx = Convolution(DoG_x_kernel).convolve(inputMatrix)
    img_dy = Convolution(DoG_y_kernel).convolve(inputMatrix)
    
    diff_matrix = np.hypot(img_dx, img_dy)
    
    return {
        "kernel_x": DoG_x_kernel, # Returning the kernels for visualization
        "kernel_y": DoG_y_kernel,
        "dx": DoG_x_kernel,
        "dy": DoG_y_kernel,
        "diff_matrix": diff_matrix
    }

def im_show(diff):
    threshold = 0.2  # Adjust this value based on your image's specific scaling
    edgeImage = (diff["diff_matrix"] > threshold).astype(float)
    dx_display = (diff["dx"] + 1.0) / 2.0
    dy_display = (diff["dy"] + 1.0) / 2.0
    show(dx_display, dy_display, diff["diff_matrix"],edgeImage,
            titles=["dx", "dy", "Gradient magnitude", "Edges, corner enlarged"], size=4 )
    
def im_show_dog(diff):
    # Normalize the gradient magnitude to 0.0 - 1.0 so a consistent threshold works
    mag_normalized = diff["diff_matrix"] / np.max(diff["diff_matrix"])
    
    threshold = 0.15
    edgeImage = (mag_normalized > threshold).astype(float)
    
    # Dynamically scale the kernels for display so min is 0 (black) and max is 1 (white)
    kx_display = (diff["kernel_x"] - np.min(diff["kernel_x"])) / (np.max(diff["kernel_x"]) - np.min(diff["kernel_x"]))
    ky_display = (diff["kernel_y"] - np.min(diff["kernel_y"])) / (np.max(diff["kernel_y"]) - np.min(diff["kernel_y"]))
    
    # Plotting the kernels as the first two images, matching the expected output
    show(kx_display, ky_display, mag_normalized, edgeImage,
            titles=["DoG in x", "DoG in y", "Gradient magnitude", "Edges"], size=4)

#im = load_image("images/part1_filters/facade.png", gray=True)
#diff = finiteDifferenceOperator(im)
#diff2 = DoG(im, 2.0)
#im_show(diff)
#im_show_dog(diff2)

