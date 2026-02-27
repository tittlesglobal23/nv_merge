#include "image_concatenator.hpp"
#include <iostream>

// CUDA kernel to fill a region with black
__global__ void fillBlackKernel(unsigned char* dst, int pitch, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        dst[y * pitch + x] = 0;
    }
}

ImageConcatenator::ImageConcatenator() {
}

ImageConcatenator::~ImageConcatenator() {
}

bool ImageConcatenator::copyImageToPosition(
    const nvjpegImage_t& src,
    nvjpegImage_t& dst,
    int dst_y_offset,
    int src_width,
    int src_height,
    cudaStream_t stream) {
    
    // copy each channel
    for (int c = 0; c < 3; ++c) {
        unsigned char* src_ptr = src.channel[c];
        unsigned char* dst_ptr = dst.channel[c] + dst_y_offset * dst.pitch[c];
        
        cudaError_t err = cudaMemcpy2DAsync(
            dst_ptr,                    // destination
            dst.pitch[c],               // destination pitch
            src_ptr,                    // source
            src.pitch[c],               // source pitch
            src_width,                  // width(in bytes)
            src_height,                 // height
            cudaMemcpyDeviceToDevice,
            stream
        );
        
        if (err != cudaSuccess) {
            std::cerr << "cudaMemcpy2DAsync failed: " 
                     << cudaGetErrorString(err) << std::endl;
            return false;
        }
    }
    
    return true;
}

bool ImageConcatenator::fillBlack(
    nvjpegImage_t& dst,
    int dst_y_offset,
    int width,
    int height,
    cudaStream_t stream) {
    
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);
    
    // fill each channel with black
    for (int c = 0; c < 3; ++c) {
        unsigned char* dst_ptr = dst.channel[c] + dst_y_offset * dst.pitch[c];
        fillBlackKernel<<<grid, block, 0, stream>>>(
            dst_ptr, dst.pitch[c], width, height);
    }
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "fillBlackKernel failed: " 
                 << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    return true;
}

bool ImageConcatenator::concatenateVertical(
    const std::array<nvjpegImage_t, 4>& src_images,
    const std::array<bool, 4>& valid_images,
    nvjpegImage_t& dst_image,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height,
    cudaStream_t stream) {
    
    // calculate offsets and copy/fill images
    for (int i = 0; i < 4; ++i) {
        int y_offset = i * src_height;
        
        if (valid_images[i]) {
            // copy image to destination
            if (!copyImageToPosition(src_images[i], dst_image,
                                    y_offset, src_width, src_height, stream)) {
                return false;
            }
        } else {
            // fill black region
            if (!fillBlack(dst_image, y_offset, src_width, src_height, stream)) {
                return false;
            }
        }
    }
    
    return true;
}