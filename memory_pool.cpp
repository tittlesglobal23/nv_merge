#include "memory_pool.hpp"
#include "config.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

MemoryPool::MemoryPool(size_t pinned_pool_size, size_t device_pool_size)
    : pinned_allocated_(0), device_allocated_(0) {
}

MemoryPool::~MemoryPool() {
    // Clean up per-pipeline dedicated memory
    for (auto& pm_ptr : pipeline_memories_) {
        if (!pm_ptr) continue;
        auto& pm = *pm_ptr;

        // Free pinned JPEG buffers
        for (void* ptr : pm.pinned_jpeg_buffers) {
            if (ptr) {
                cudaFreeHost(ptr);
            }
        }
        pm.pinned_jpeg_buffers.clear();

        // Free device decode buffers
        for (void* ptr : pm.device_decode_buffers) {
            if (ptr) {
                cudaFree(ptr);
            }
        }
        pm.device_decode_buffers.clear();
        pm.device_decode_sizes.clear();

        // Free concat and resized buffers
        if (pm.device_concat_buffer) {
            cudaFree(pm.device_concat_buffer);
            pm.device_concat_buffer = nullptr;
        }
        if (pm.device_resized_buffer) {
            cudaFree(pm.device_resized_buffer);
            pm.device_resized_buffer = nullptr;
        }
    }

    // Clean up general pinned memory pool
    for (auto& block : pinned_blocks_) {
        if (block.ptr) {
            cudaFreeHost(block.ptr);
            block.ptr = nullptr;
            block.size = 0;
            block.in_use = false;
        }
    }
    pinned_blocks_.clear();

    // Clean up general device memory pool
    for (auto& block : device_blocks_) {
        if (block.ptr) {
            cudaFree(block.ptr);
            block.ptr = nullptr;
            block.size = 0;
            block.in_use = false;
        }
    }
    device_blocks_.clear();
}

bool MemoryPool::checkDeviceMemory(size_t required_size) {
    size_t free_mem = 0;
    size_t total_mem = 0;
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);
    
    if (err != cudaSuccess) {
        std::cerr << "Warning: Failed to query device memory: " 
                  << cudaGetErrorString(err) << std::endl;
        return true; // Proceed anyway, let cudaMalloc fail if needed
    }
    
    if (required_size > free_mem) {
        std::cerr << "Error: Insufficient device memory!\n"
                  << "  Required: " << required_size / (1024*1024) << " MB\n"
                  << "  Available: " << free_mem / (1024*1024) << " MB\n"
                  << "  Total: " << total_mem / (1024*1024) << " MB" << std::endl;
        return false;
    }
    
    return true;
}

void* MemoryPool::allocPinned(size_t size) {
    std::lock_guard<std::mutex> lock(pinned_mutex_);
    
    // Find unused block with sufficient size
    for (auto& block : pinned_blocks_) {
        if (!block.in_use && block.size >= size) {
            block.in_use = true;
            return block.ptr;
        }
    }
    
    // Allocate new block
    void* ptr = nullptr;
    cudaError_t err = cudaMallocHost(&ptr, size);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to allocate pinned memory: " + 
                               std::string(cudaGetErrorString(err)));
    }
    
    pinned_blocks_.push_back({ptr, size, true});
    pinned_allocated_.fetch_add(size, std::memory_order_relaxed);
    
    return ptr;
}

void* MemoryPool::allocDevice(size_t size) {
    std::lock_guard<std::mutex> lock(device_mutex_);
    
    // Find unused block with sufficient size
    for (auto& block : device_blocks_) {
        if (!block.in_use && block.size >= size) {
            block.in_use = true;
            return block.ptr;
        }
    }
    
    // Check available device memory before allocation
    if (!checkDeviceMemory(size)) {
        throw std::runtime_error("Insufficient device memory for allocation");
    }
    
    // Allocate new block
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to allocate device memory: " + 
                               std::string(cudaGetErrorString(err)));
    }
    
    device_blocks_.push_back({ptr, size, true});
    device_allocated_.fetch_add(size, std::memory_order_relaxed);
    
    return ptr;
}

void MemoryPool::freePinned(void* ptr) {
    std::lock_guard<std::mutex> lock(pinned_mutex_);
    
    for (auto& block : pinned_blocks_) {
        if (block.ptr == ptr) {
            block.in_use = false;
            return;
        }
    }
}

void MemoryPool::freeDevice(void* ptr) {
    std::lock_guard<std::mutex> lock(device_mutex_);
    
    for (auto& block : device_blocks_) {
        if (block.ptr == ptr) {
            block.in_use = false;
            return;
        }
    }
}

void MemoryPool::preallocate(size_t num_pipelines,
                            size_t max_jpeg_size,
                            size_t concat_image_size,
                            size_t resized_image_size) {
    // Validate input parameters
    if (num_pipelines == 0) {
        throw std::invalid_argument("Number of pipelines must be greater than 0");
    }
    
    if (max_jpeg_size == 0 || concat_image_size == 0 || resized_image_size == 0) {
        throw std::invalid_argument("Buffer sizes must be greater than 0");
    }
    
    // Here, we no longer assume 2048x2000; the decode buffer is dynamically allocated per image.
    size_t total_pinned_per_pipeline = max_jpeg_size * 5;  // 5 JPEG buffers
    size_t total_device_per_pipeline =
        concat_image_size +        // 1 concat buffer
        resized_image_size;        // 1 resized buffer
    
    size_t total_pinned = total_pinned_per_pipeline * num_pipelines;
    size_t total_device = total_device_per_pipeline * num_pipelines;
    
    // Check device memory availability
    size_t free_mem = 0;
    size_t total_mem = 0;
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);
    
    if (err == cudaSuccess) {
        std::cout << "Device memory status:\n"
                  << "  Total: " << total_mem / (1024*1024) << " MB\n"
                  << "  Free: " << free_mem / (1024*1024) << " MB\n"
                  << "  Required (fixed part): " << total_device / (1024*1024) << " MB" << std::endl;
        
        if (total_device > free_mem) {
            throw std::runtime_error(
                "Insufficient device memory! Required: " + 
                std::to_string(total_device / (1024*1024)) + " MB, Available: " + 
                std::to_string(free_mem / (1024*1024)) + " MB");
        }
    }
    
    // Clear existing pipeline memories
    pipeline_memories_.clear();
    pipeline_memories_.reserve(num_pipelines);   // Use reserve, not resize
    
    size_t allocated_pinned = 0;
    size_t allocated_device = 0;
    
    // Allocate dedicated memory for each pipeline
    for (size_t i = 0; i < num_pipelines; ++i) {
        //auto& pm = pipeline_memories_[i];

        pipeline_memories_.emplace_back(std::make_unique<PipelineMemory>());
        auto& pm = *pipeline_memories_[i];
        
        try {
            // Allocate 5 JPEG input buffers (pinned)
            pm.pinned_jpeg_buffers.resize(5);
            for (int j = 0; j < 5; ++j) {
                void* ptr = nullptr;
                err = cudaMallocHost(&ptr, max_jpeg_size);
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        "Failed to allocate pinned memory for pipeline " + 
                        std::to_string(i) + ", buffer " + std::to_string(j) + 
                        ": " + std::string(cudaGetErrorString(err)));
                }
                pm.pinned_jpeg_buffers[j] = ptr;
                allocated_pinned += max_jpeg_size;
            }
            
            // Decode buffers: only initialize to nullptr here, specific sizes are allocated dynamically per image
            pm.device_decode_buffers.assign(4, nullptr);
            pm.device_decode_sizes.assign(4, 0);
            
            // Allocate concatenated image buffer (device)
            err = cudaMalloc(&pm.device_concat_buffer, concat_image_size);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    "Failed to allocate concat buffer for pipeline " + 
                    std::to_string(i) + ": " + std::string(cudaGetErrorString(err)));
            }
            allocated_device += concat_image_size;
            
            // Allocate resized image buffer (device)
            err = cudaMalloc(&pm.device_resized_buffer, resized_image_size);
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    "Failed to allocate resized buffer for pipeline " + 
                    std::to_string(i) + ": " + std::string(cudaGetErrorString(err)));
            }
            allocated_device += resized_image_size;
            
        } catch (const std::exception& e) {
            // Clean up on failure
            std::cerr << "Memory allocation failed: " << e.what() << std::endl;
            throw;
        }
    }
    

    pinned_allocated_.store(allocated_pinned, std::memory_order_relaxed);
    device_allocated_.store(allocated_device, std::memory_order_relaxed);
    
    std::cout << "Pre-allocated memory for " << num_pipelines << " pipelines:\n"
              << "  Pinned: " << allocated_pinned / (1024*1024) << " MB\n"
              << "  Device (fixed part): " << allocated_device / (1024*1024) << " MB\n"
              << "  Note: per-image decode buffers are allocated dynamically.\n";
}

PipelineMemory* MemoryPool::getPipelineMemory(size_t pipeline_id) {
    if (pipeline_id >= pipeline_memories_.size()) {
        throw std::out_of_range(
            "Pipeline ID " + std::to_string(pipeline_id) + 
            " out of range (max: " + std::to_string(pipeline_memories_.size() - 1) + ")");
    }
    return pipeline_memories_[pipeline_id].get();
}


void MemoryPool::ensureDecodeBuffer(size_t pipeline_id,
                                    int buffer_index,
                                    size_t required_size) {
    if (pipeline_id >= pipeline_memories_.size()) {
        throw std::out_of_range(
            "Pipeline ID " + std::to_string(pipeline_id) + 
            " out of range (max: " + std::to_string(pipeline_memories_.size() - 1) + ")");
    }
    if (buffer_index < 0 || buffer_index >= 4) {
        throw std::out_of_range("Decode buffer index out of range (0..3)");
    }

    auto& pm = *pipeline_memories_[pipeline_id];

    // Add a lock to the memory operations of this pipeline to ensure that there 
    // will be no concurrent modifications to its own decode buffer within the same pipeline.
    std::lock_guard<std::mutex> lock(pm.mutex);

    // Existing buffer with sufficient capacity, reuse it directly
    if (pm.device_decode_buffers[buffer_index] &&
        pm.device_decode_sizes[buffer_index] >= required_size) {
        return;
    }

    // A larger buffer is needed: free the old one and then reallocate
    if (pm.device_decode_buffers[buffer_index]) {
        cudaFree(pm.device_decode_buffers[buffer_index]);
        device_allocated_.fetch_sub(pm.device_decode_sizes[buffer_index],
                                    std::memory_order_relaxed);
        pm.device_decode_buffers[buffer_index] = nullptr;
        pm.device_decode_sizes[buffer_index] = 0;
    }

    if (!checkDeviceMemory(required_size)) {
        throw std::runtime_error("Insufficient device memory for decode buffer");
    }

    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, required_size);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            "Failed to allocate device decode buffer: " +
            std::string(cudaGetErrorString(err)));
    }

    pm.device_decode_buffers[buffer_index] = ptr;
    pm.device_decode_sizes[buffer_index] = required_size;
    device_allocated_.fetch_add(required_size, std::memory_order_relaxed);
}