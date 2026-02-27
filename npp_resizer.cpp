#include "npp_resizer.hpp"
#include <nppi_geometry_transforms.h>
#include <npp.h>
#include <iostream>

NppResizer::NppResizer() : mode_(NPPI_INTER_LANCZOS) {
}

NppResizer::~NppResizer() {
}

bool NppResizer::resize(
    const nvjpegImage_t& src_image,
    nvjpegImage_t& dst_image,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height,
    cudaStream_t stream) {
    
    // CRITICAL: Lock to prevent concurrent NPP calls from different pipelines
    std::lock_guard<std::mutex> lock(npp_mutex_);
    
    // set NPP stream (now protected by mutex)
    nppSetStream(stream);
    
    // source and destination sizes
    NppiSize src_size = {src_width, src_height};
    NppiRect src_roi = {0, 0, src_width, src_height};
    NppiSize dst_size = {dst_width, dst_height};
    NppiRect dst_roi = {0, 0, dst_width, dst_height};
    
    // for each channel
    for (int c = 0; c < 3; ++c) {
        NppStatus status = nppiResize_8u_C1R(
            src_image.channel[c],
            src_image.pitch[c],
            src_size,
            src_roi,
            dst_image.channel[c],
            dst_image.pitch[c],
            dst_size,
            dst_roi,
            mode_
        );
        
        // cudaStreamSynchronize(stream);

        if (status != NPP_SUCCESS) {
            std::cerr << "NPP resize failed for channel " << c 
                     << ", error code: " << status << std::endl;
            return false;
        }
    }
    
    // NPP operations are queued to the stream
    // They will execute asynchronously after we release the lock
    
    return true;
}