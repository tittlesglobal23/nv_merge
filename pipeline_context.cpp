#include "pipeline_context.hpp"
#include "memory_pool.hpp"
#include <iostream>
#include <cstring>
#include <stdexcept>

void PipelineContext::initialize(int id, MemoryPool& pool,
                                 size_t max_jpeg_size,
                                 int source_width, int source_height,
                                 int concat_width, int concat_height,
                                 int target_width, int target_height,
                                 NvJpegDecoder* decoder_,
                                 NvJpegEncoder* encoder_) {
    pipeline_id = id;

    // Bind dedicated decoder / encoder for this pipeline
    decoder = decoder_;
    encoder = encoder_;
    
    // Get dedicated memory for this pipeline
    pipeline_memory = pool.getPipelineMemory(id);
    if (!pipeline_memory) {
        throw std::runtime_error("Failed to get pipeline memory for pipeline " + std::to_string(id));
    }
    
    // Validate pipeline memory allocation
    if (pipeline_memory->pinned_jpeg_buffers.size() != 5) {
        throw std::runtime_error("Pipeline memory not properly allocated (expected 5 JPEG buffers)");
    }
    if (pipeline_memory->device_decode_buffers.size() != 4) {
        throw std::runtime_error("Pipeline memory not properly allocated (expected 4 decode buffers)");
    }
    if (!pipeline_memory->device_concat_buffer || !pipeline_memory->device_resized_buffer) {
        throw std::runtime_error("Pipeline memory not properly allocated (missing concat/resize buffers)");
    }
    
    // Create CUDA stream
    cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to create CUDA stream: " + std::string(cudaGetErrorString(err)));
    }
    
    // Map pinned host buffers from dedicated memory
    for (int i = 0; i < 4; ++i) {
        h_jpeg_buffers[i] = static_cast<uint8_t*>(pipeline_memory->pinned_jpeg_buffers[i]);
        jpeg_sizes[i] = 0;
    }
    
    // 5th JPEG buffer (for encoded output)
    h_extra_jpeg_buffer = static_cast<uint8_t*>(pipeline_memory->pinned_jpeg_buffers[4]);
    extra_jpeg_size = 0;
    
    // Use extra buffer as encoded output buffer
    h_encoded_buffer = h_extra_jpeg_buffer;
    encoded_size = 0;
    
    // Note: The specific layout of d_src_images in each batch,
    // will be dynamically set based on nvjpegGetImageInfo + MemoryPool::ensureDecodeBuffer,
    // so we no longer bind based on source_width/source_height here.

    // Setup concatenated image buffer (planar RGB)
    {
        uint8_t* base_ptr = static_cast<uint8_t*>(pipeline_memory->device_concat_buffer);
        size_t plane_size = static_cast<size_t>(concat_width) * concat_height;
        
        d_concat_image.channel[0] = base_ptr;                      // R plane
        d_concat_image.channel[1] = base_ptr + plane_size;         // G plane
        d_concat_image.channel[2] = base_ptr + 2 * plane_size;     // B plane
        d_concat_image.pitch[0] = concat_width;
        d_concat_image.pitch[1] = concat_width;
        d_concat_image.pitch[2] = concat_width;
    }
    
    // Setup resized image buffer (planar RGB)
    {
        uint8_t* base_ptr = static_cast<uint8_t*>(pipeline_memory->device_resized_buffer);
        size_t plane_size = static_cast<size_t>(target_width) * target_height;
        
        d_resized_image.channel[0] = base_ptr;                      // R plane
        d_resized_image.channel[1] = base_ptr + plane_size;         // G plane
        d_resized_image.channel[2] = base_ptr + 2 * plane_size;     // B plane
        d_resized_image.pitch[0] = target_width;
        d_resized_image.pitch[1] = target_width;
        d_resized_image.pitch[2] = target_width;
    }
    
    // Create synchronization events
    cudaEventCreate(&decode_done);
    cudaEventCreate(&concat_done);
    cudaEventCreate(&resize_done);
    cudaEventCreate(&encode_done);
    
    in_use = false;
    processing_done = false;
    
    std::cout << "Pipeline " << id << " initialized successfully with planar RGB buffers" << std::endl;
}

void PipelineContext::cleanup() {
    // Synchronize stream before cleanup
    if (stream) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
    
    // Destroy events
    if (decode_done) {
        cudaEventDestroy(decode_done);
        decode_done = nullptr;
    }
    if (concat_done) {
        cudaEventDestroy(concat_done);
        concat_done = nullptr;
    }
    if (resize_done) {
        cudaEventDestroy(resize_done);
        resize_done = nullptr;
    }
    if (encode_done) {
        cudaEventDestroy(encode_done);
        encode_done = nullptr;
    }
    
    // Note: Memory is owned by MemoryPool, don't free here
    pipeline_memory = nullptr;
}

void PipelineContext::reset() {
    // Reset JPEG sizes
    for (int i = 0; i < 4; ++i) {
        jpeg_sizes[i] = 0;
        input_files[i].clear();
    }
    
    extra_jpeg_size = 0;
    encoded_size = 0;
    output_file.clear();
    processing_done = false;
}