#include "nvjpeg_encoder.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

#define CHECK_NVJPEG(call) \
    { \
        nvjpegStatus_t status = call; \
        if (status != NVJPEG_STATUS_SUCCESS) { \
            throw std::runtime_error("nvJPEG encoder error at " + std::string(__FILE__) + \
                                   ":" + std::to_string(__LINE__)); \
        } \
    }

NvJpegEncoder::NvJpegEncoder(int quality) : quality_(quality) {
    CHECK_NVJPEG(nvjpegCreateSimple(&handle_));
    setupEncoder();
}

NvJpegEncoder::~NvJpegEncoder() {
    nvjpegEncoderStateDestroy(encoder_state_);
    nvjpegEncoderParamsDestroy(encoder_params_);
    nvjpegDestroy(handle_);
}

void NvJpegEncoder::setupEncoder() {
    CHECK_NVJPEG(nvjpegEncoderStateCreate(handle_, &encoder_state_, nullptr));
    CHECK_NVJPEG(nvjpegEncoderParamsCreate(handle_, &encoder_params_, nullptr));
    
    // set quality
    CHECK_NVJPEG(nvjpegEncoderParamsSetQuality(encoder_params_, quality_, nullptr));
    
    // set optimized huffman coding
    CHECK_NVJPEG(nvjpegEncoderParamsSetOptimizedHuffman(encoder_params_, 1, nullptr));
    
    // set sampling factors (4:4:4)
    CHECK_NVJPEG(nvjpegEncoderParamsSetSamplingFactors(
        encoder_params_, NVJPEG_CSS_444, nullptr));
}

bool NvJpegEncoder::encode(
    const nvjpegImage_t& device_image,
    int width,
    int height,
    uint8_t* host_output_buffer,
    size_t& output_size,
    cudaStream_t stream) {
    
    std::lock_guard<std::mutex> lock(mutex_);

    try {
        // encode image 
        CHECK_NVJPEG(nvjpegEncodeImage(
            handle_,
            encoder_state_,
            encoder_params_,
            &device_image,
            NVJPEG_INPUT_RGB,
            width,
            height,
            stream
        ));
        
        // get encoded size
        size_t length;
        CHECK_NVJPEG(nvjpegEncodeRetrieveBitstream(
            handle_,
            encoder_state_,
            nullptr,
            &length,
            stream
        ));
        
        // synchronize stream and ensure encoding is done
        cudaStreamSynchronize(stream);
        
        // get encoded bitstream
        CHECK_NVJPEG(nvjpegEncodeRetrieveBitstream(
            handle_,
            encoder_state_,
            host_output_buffer,
            &length,
            0 // stream already synchronized
        ));
        
        output_size = length;
        return true;
        
    } catch (const std::exception& e) {
        std::cerr << "Encode error: " << e.what() << std::endl;
        return false;
    }
}