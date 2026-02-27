#include "nvjpeg_decoder.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

#define CHECK_NVJPEG(call) \
    { \
        nvjpegStatus_t status = call; \
        if (status != NVJPEG_STATUS_SUCCESS) { \
            throw std::runtime_error("nvJPEG error at " + std::string(__FILE__) + \
                                   ":" + std::to_string(__LINE__) + " Status: " + std::to_string(status)); \
        } \
    }

NvJpegDecoder::NvJpegDecoder() {
    CHECK_NVJPEG(nvjpegCreateSimple(&handle_));
    setupResources();
}

NvJpegDecoder::~NvJpegDecoder() {
    nvjpegJpegStateDestroy(state_);
    nvjpegJpegStateDestroy(batched_state_);
    nvjpegBufferPinnedDestroy(pinned_buffer_);
    nvjpegBufferDeviceDestroy(device_buffer_);
    nvjpegDecoderDestroy(decoder_);
    nvjpegJpegStreamDestroy(jpeg_stream_);
    nvjpegDecodeParamsDestroy(decode_params_);
    nvjpegDestroy(handle_);
}

bool NvJpegDecoder::getImageInfo(
    uint8_t* host_buffer,
    size_t buffer_size,
    int& width,
    int& height)
{
    std::lock_guard<std::mutex> lock(mutex_);

    if (buffer_size == 0 || host_buffer == nullptr) {
        return false;
    }

    int nComponents = 0;
    nvjpegChromaSubsampling_t subsampling;
    int widths[NVJPEG_MAX_COMPONENT];
    int heights[NVJPEG_MAX_COMPONENT];

    try {
        CHECK_NVJPEG(nvjpegGetImageInfo(
            handle_,
            host_buffer,
            buffer_size,
            &nComponents,
            &subsampling,
            widths,
            heights));
    } catch (const std::exception& e) {
        std::cerr << "nvjpegGetImageInfo error: " << e.what() << std::endl;
        return false;
    }

    width  = widths[0];
    height = heights[0];
    return true;
}

void NvJpegDecoder::setupResources() {
    // CHECK_NVJPEG(nvjpegDecoderCreate(handle_, NVJPEG_BACKEND_DEFAULT, &decoder_));
  
    CHECK_NVJPEG(nvjpegDecoderCreate(handle_, NVJPEG_BACKEND_HYBRID, &decoder_));

    CHECK_NVJPEG(nvjpegDecoderStateCreate(handle_, decoder_, &state_));
    CHECK_NVJPEG(nvjpegBufferPinnedCreate(handle_, nullptr, &pinned_buffer_));
    CHECK_NVJPEG(nvjpegBufferDeviceCreate(handle_, nullptr, &device_buffer_));
    CHECK_NVJPEG(nvjpegJpegStreamCreate(handle_, &jpeg_stream_));
    CHECK_NVJPEG(nvjpegDecodeParamsCreate(handle_, &decode_params_));

    // planar RGB
    CHECK_NVJPEG(nvjpegDecodeParamsSetOutputFormat(decode_params_, NVJPEG_OUTPUT_RGB));

    // batched decode state
    CHECK_NVJPEG(nvjpegJpegStateCreate(handle_, &batched_state_));
    CHECK_NVJPEG(nvjpegDecodeBatchedInitialize(
        handle_,
        batched_state_,
        4,                  // batch size
        1,                  // phase
        NVJPEG_OUTPUT_RGB   // planar RGB
    ));
}

bool NvJpegDecoder::decodeSingle(
    uint8_t* host_buffer,
    size_t buffer_size,
    nvjpegImage_t& output_image,
    cudaStream_t stream) {

    std::lock_guard<std::mutex> lock(mutex_);
    
    if (buffer_size == 0) {
        return false;
    }

    try {
        // Parse JPEG stream
        CHECK_NVJPEG(nvjpegJpegStreamParse(
            handle_,
            host_buffer,
            buffer_size,
            0,  // save metadata
            0,  // no need to parse entire stream
            jpeg_stream_
        ));
        
        // Host-side decode
        CHECK_NVJPEG(nvjpegStateAttachPinnedBuffer(
            state_,
            pinned_buffer_
        ));
        
        CHECK_NVJPEG(nvjpegDecodeJpegHost(
            handle_,
            decoder_,
            state_,
            decode_params_,
            jpeg_stream_
        ));
        
        // Transfer to device
        CHECK_NVJPEG(nvjpegStateAttachDeviceBuffer(
            state_,
            device_buffer_
        ));
        
        CHECK_NVJPEG(nvjpegDecodeJpegTransferToDevice(
            handle_,
            decoder_,
            state_,
            jpeg_stream_,
            stream
        ));
        
        // Device-side decode
        CHECK_NVJPEG(nvjpegDecodeJpegDevice(
            handle_,
            decoder_,
            state_,
            &output_image,
            stream
        ));
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Decode error: " << e.what() << std::endl;
        return false;
    }
}

// bool NvJpegDecoder::decodeBatched(
//     const std::array<uint8_t*, 4>& host_buffers,
//     const std::array<size_t, 4>& buffer_sizes,
//     std::array<nvjpegImage_t, 4>& output_images,
//     cudaStream_t stream,
//     int pipeline_id) {
    
//     // Decode each image individually
//     for (int i = 0; i < 4; ++i) {
//         if (buffer_sizes[i] > 0) {
//             if (!decodeSingle(host_buffers[i], buffer_sizes[i], 
//                              output_images[i], stream, pipeline_id)) {
//                 return false;
//             }
//         }
//     }
    
//     return true;
// }

bool NvJpegDecoder::decodeBatched(
    const std::array<uint8_t*, 4>& host_buffers,
    const std::array<size_t, 4>& buffer_sizes,
    std::array<nvjpegImage_t, 4>& output_images,
    cudaStream_t stream) {
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    const unsigned char* raw_inputs[4];
    size_t lengths[4];

    for (int i = 0; i < 4; ++i) {
        raw_inputs[i] = host_buffers[i];
        lengths[i]    = buffer_sizes[i];
    }

    try {
        CHECK_NVJPEG(nvjpegDecodeBatched(
            handle_,
            batched_state_,
            raw_inputs,
            lengths,
            output_images.data(),
            stream
        ));
        cudaStreamSynchronize(stream);

        return true;
    }
    catch (const std::exception& e) {
        std::cerr << "DecodeBatched error: " << e.what() << std::endl;
        return false;
    }
}