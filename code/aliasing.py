from derivative import build_gaussian_kernel
from convolution import Convolution
import numpy as np
from utils import load_image, save_image, show

class alias:
    def __init__(self):
        kernel_x = np.array([1, 4, 6, 4, 1]) / 16.0
        kernel_y = np.array([[1], [4], [6], [4], [1]]) / 16.0
        self.conv_x = Convolution(kernel_x)
        self.conv_x.padMode = 'reflect'
        self.conv_y = Convolution(kernel_y)
        self.conv_y.padMode = 'reflect'

    def downsample(self, image, factor):
        downsampled_image = image[::factor, ::factor]
        return downsampled_image

    def gausianDownsample(self, image, factor, sigma):
        kernel = build_gaussian_kernel(sigma)
        conv = Convolution(kernel)
        conv.padMode = 'reflect'
        blurred_image = conv.convolve(image)
        downsampled_image = self.downsample(blurred_image, factor)
        return downsampled_image

    def specialGaussianDownsample(self, image, factor):
        blurred_image_x = self.conv_x.convolve(image)
        blurred_image = self.conv_y.convolve(blurred_image_x)
        downsampled_image = self.downsample(blurred_image, factor)
        return downsampled_image

    def upsample(self, image, factor):
        new_img = np.zeros((image.shape[0] * factor, image.shape[1] * factor), dtype=image.dtype)
        new_img[::factor, ::factor] = image
        new_img = self.conv_x.convolve(new_img)
        new_img = self.conv_y.convolve(new_img)
        new_img = new_img * (factor ** 2)
        return new_img

    def gaussianPyramid(self, image, levels):
        pyramid = [image]
        current_image = image
        for i in range(1, levels):
            current_image = self.specialGaussianDownsample(current_image, 2)
            pyramid.append(current_image)
        return pyramid

    def laplacianPyramid(self, image, levels):
        gaussian_pyramid = self.gaussianPyramid(image, levels)
        laplacian_pyramid = []
        for i in range(levels - 1):
            upsampled_image = self.upsample(gaussian_pyramid[i + 1], 2)
            if upsampled_image.shape != gaussian_pyramid[i].shape:
                upsampled_image = upsampled_image[:gaussian_pyramid[i].shape[0], :gaussian_pyramid[i].shape[1]]
            laplacian = gaussian_pyramid[i] - upsampled_image
            laplacian_pyramid.append(laplacian)
        laplacian_pyramid.append(gaussian_pyramid[-1])
        return laplacian_pyramid

    def reconstructFromLaplacianPyramid(self, laplacian_pyramid, levels):
        if levels > len(laplacian_pyramid):
            raise ValueError("Levels cannot be greater than the length of the laplacian pyramid.")
        current_image = laplacian_pyramid[-1]
        for i in range(levels - 2, -1, -1):
            upsampled_image = self.upsample(current_image, 2)
            if upsampled_image.shape != laplacian_pyramid[i].shape:
                upsampled_image = upsampled_image[:laplacian_pyramid[i].shape[0], :laplacian_pyramid[i].shape[1]]
            current_image = upsampled_image + laplacian_pyramid[i]

        return current_image

im = load_image("images/part2_frequencies/rings.png", gray=True)
aliasing = alias()
downsampled_image = aliasing.downsample(im, 4)
gaussian_downsampled_image = aliasing.gausianDownsample(im, 4, 2.0)
show(im, downsampled_image, gaussian_downsampled_image)