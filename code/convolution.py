import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

class Convolution:
    def __init__(self, kernel):
        self.kernel = kernel
        self.kernalRankIS1 = self.KernelRankCheck()
        self.padMode = 'constant'

    def KernelRankCheck(self):
        if len(self.kernel.shape) != 2:
            raise ValueError("Kernel must be 2D.")
        algebraic_rank = np.linalg.matrix_rank(self.kernel)
        return algebraic_rank == 1

    def pad_matrix(self, inputMatrix , padding_X=0, padding_Y=0, mode='constant'):
        if mode == 'constant':
            outputMatrix = np.pad(inputMatrix, ((padding_Y, padding_Y), (padding_X, padding_X)), mode='constant', constant_values=0)
        elif mode == 'reflect':
            outputMatrix = np.pad(inputMatrix, ((padding_Y, padding_Y), (padding_X, padding_X)), mode='reflect')
        return outputMatrix

    def loop_convolve(self, inputMatrix):
        kernel_flipped = self.kernel[::-1, ::-1]
        outputMatrix = np.zeros((inputMatrix.shape[0] - self.kernel.shape[0] + 1,
                                    inputMatrix.shape[1] - self.kernel.shape[1] + 1))
        for i in range(outputMatrix.shape[0]):
            for j in range(outputMatrix.shape[1]):
                outputMatrix[i, j] = np.sum(inputMatrix[i:i + self.kernel.shape[0],
                                                         j:j + self.kernel.shape[1]] * kernel_flipped)
        return outputMatrix

    def vectorized_convolve(self, inputMatrix):
        kernel_flipped = self.kernel[::-1, ::-1]
        windows = sliding_window_view(inputMatrix, window_shape=self.kernel.shape)
        outputMatrix = np.tensordot(windows, kernel_flipped, axes=((2, 3), (0, 1)))
        return outputMatrix
    
    def VerticalConvolve(self, inputMatrix, v_kernel):
        v_kernel_flipped = v_kernel[::-1, ::-1]
        windows = sliding_window_view(inputMatrix, window_shape=v_kernel.shape)
        outputMatrix = np.tensordot(windows, v_kernel_flipped, axes=((2, 3), (0, 1)))
        return outputMatrix
    
    def HorizontalConvolve(self, inputMatrix, h_kernel):
        h_kernel_flipped = h_kernel[::-1, ::-1]
        windows = sliding_window_view(inputMatrix, window_shape=h_kernel.shape)
        outputMatrix = np.tensordot(windows, h_kernel_flipped, axes=((2, 3), (0, 1)))
        return outputMatrix
    
    def SVD_convolve(self, inputMatrix):
        u, s, vh = np.linalg.svd(self.kernel)
        rank = np.sum(s > 1e-10)
        if rank == 1:
            u1 = u[:, 0] * s[0]
            v1 = vh[0, :]
            tempMatrix = self.VerticalConvolve(inputMatrix, v1[np.newaxis, :])
            outputMatrix = self.HorizontalConvolve(tempMatrix, u1[:, np.newaxis])
            return outputMatrix
        else:
            return self.vectorized_convolve(inputMatrix)
        
    def convolve(self, inputMatrix , type='vectorized'):
        padding_x = self.kernel.shape[1] // 2
        padding_y = self.kernel.shape[0] // 2
        inputMatrix = self.pad_matrix(inputMatrix, padding_X=padding_x, padding_Y=padding_y)

        if type == 'loop':
            return self.loop_convolve(inputMatrix)
        elif type == 'vectorized':
            return self.vectorized_convolve(inputMatrix)
        elif type == 'SVD':
            return self.SVD_convolve(inputMatrix)
        else:
            raise ValueError("Type must be 'loop', 'vectorized', or 'SVD'.")

