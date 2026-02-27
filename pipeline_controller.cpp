#include "pipeline_controller.hpp"
#include <iostream>

#ifdef _WIN32
#include <direct.h>
#define MKDIR(path) _mkdir(path)
#else
#include <sys/stat.h>
#define MKDIR(path) mkdir(path, 0755)
#endif

#include <sys/types.h>

PipelineController::PipelineController(const FullConfig& config)
    : config_(config) {
    if (!initialize()) {
        throw std::runtime_error("Failed to initialize pipeline controller");
    }
}

PipelineController::~PipelineController() {
    waitForCompletion();
    
    // Cleanup pipelines
    for (auto& pipeline : pipelines_) {
        if (pipeline) {
            pipeline->cleanup();
        }
    }
}

bool PipelineController::initialize() {
    std::cout << "Initializing pipeline controller (core modules)..." << std::endl;
    
    try {
        // Create memory pool
        memory_pool_ = std::make_unique<MemoryPool>(
            config_.pinned_memory_pool,
            config_.device_memory_pool
        );
        
        // Create processing modules(At this point, the image size is not yet known, so only size-independent objects are created)
        info_decoder_ = std::make_unique<NvJpegDecoder>();
        concatenator_ = std::make_unique<ImageConcatenator>();
        resizer_ = std::make_unique<NppResizer>();
        io_manager_ = std::make_unique<IOManager>(
            config_.num_read_threads,
            config_.num_write_threads
        );

        // per-pipeline decoder/encoder are created in initializeForDirectory
        decoders_.clear();
        encoders_.clear();
        
        std::cout << "Core modules created, waiting for directory initialization..." << std::endl;
        return true;
        
    } catch (const std::exception& e) {
        std::cerr << "Initialization failed: " << e.what() << std::endl;
        return false;
    }
}

int PipelineController::acquirePipeline() {
    std::unique_lock<std::mutex> lock(pipeline_mutex_);
    pipeline_cv_.wait(lock, [this]() {
        return !available_pipeline_ids_.empty();
    });
    
    int id = available_pipeline_ids_.front();
    available_pipeline_ids_.pop();
    pipelines_[id]->in_use = true;
    
    return id;
}

void PipelineController::updateConfigFromImageSize(int img_w, int img_h)
{
    // Source image size
    if (config_.source_width == 0 || config_.source_height == 0) {
        config_.source_width  = img_w;
        config_.source_height = img_h;
    }

    // Concat: default vertical concatenation of batch_size images
    if (config_.concat_width == 0) {
        config_.concat_width = config_.source_width;
    }
    if (config_.concat_height == 0) {
        config_.concat_height = config_.source_height * config_.batch_size;
    }

    // Target: if not specified by user, keep the same as source
    if (config_.target_width == 0) {
        config_.target_width = config_.source_width;
    }
    if (config_.target_height == 0) {
        config_.target_height = config_.source_height;
    }
}

bool PipelineController::initializeForDirectory(const std::string& input_dir)
{
    std::cout << "Initializing for directory: " << input_dir << std::endl;

    // 1.Find the first JPEG
    auto files = io_manager_->getJpegFiles(input_dir);
    if (files.empty()) {
        std::cerr << "No JPEG files found in " << input_dir << std::endl;
        return false;
    }

    // 2.Read the first JPEG into a regular host buffer
    std::vector<uint8_t> tmp(config_.max_jpeg_size);
    size_t jpeg_size = 0;
    if (!io_manager_->readJpegSync(files[0], tmp.data(), jpeg_size, config_.max_jpeg_size)) {
        std::cerr << "Failed to read sample JPEG: " << files[0] << std::endl;
        return false;
    }

    // 3. Use nvjpeg to get the actual width and height
    int img_w = 0, img_h = 0;
    if (!info_decoder_->getImageInfo(tmp.data(), jpeg_size, img_w, img_h)) {
        std::cerr << "Failed to get image info from sample JPEG: " << files[0] << std::endl;
        return false;
    }

    std::cout << "Sample image size detected: " << img_w << "x" << img_h << std::endl;

    // 4. Backfill config_ according to the actual size
    updateConfigFromImageSize(img_w, img_h);

    std::cout << "Resolved sizes:\n"
              << "  source: " << config_.source_width  << "x" << config_.source_height  << "\n"
              << "  concat: " << config_.concat_width  << "x" << config_.concat_height  << "\n"
              << "  target: " << config_.target_width  << "x" << config_.target_height  << std::endl;

    // 5. Calculate the number of bytes using the new config_ and pre-allocate video memory
    size_t concat_image_size =
        static_cast<size_t>(config_.concat_width) *
        static_cast<size_t>(config_.concat_height) * 3;
    size_t resized_image_size =
        static_cast<size_t>(config_.target_width) *
        static_cast<size_t>(config_.target_height) * 3;

    std::cout << "Pre-allocating memory for " << config_.num_pipelines << " pipelines..." << std::endl;
    memory_pool_->preallocate(config_.num_pipelines,
                              config_.max_jpeg_size,
                              concat_image_size,
                              resized_image_size);

    if (memory_pool_->getNumPipelines() != static_cast<size_t>(config_.num_pipelines)) {
        std::cerr << "Memory pool pipeline count mismatch" << std::endl;
        return false;
    }

    // 创建 per-pipeline decoder / encoder
    decoders_.clear();
    encoders_.clear();
    decoders_.resize(config_.num_pipelines);
    encoders_.resize(config_.num_pipelines);
    for (int i = 0; i < config_.num_pipelines; ++i) {
        decoders_[i] = std::make_unique<NvJpegDecoder>();
        encoders_[i] = std::make_unique<NvJpegEncoder>(config_.jpeg_quality);
    }

    // 6. Initialize each PipelineContext
    pipelines_.clear();
    while (!available_pipeline_ids_.empty()) {
        available_pipeline_ids_.pop();
    }

    pipelines_.resize(config_.num_pipelines);
    for (int i = 0; i < config_.num_pipelines; ++i) {
        pipelines_[i] = std::make_unique<PipelineContext>();
        pipelines_[i]->initialize(
            i,
            *memory_pool_,
            config_.max_jpeg_size,
            config_.source_width,
            config_.source_height,
            config_.concat_width,
            config_.concat_height,
            config_.target_width,
            config_.target_height,
            decoders_[i].get(),
            encoders_[i].get()
        );
        available_pipeline_ids_.push(i);
    }

    std::cout << "Directory-specific initialization done." << std::endl;
    return true;
}

void PipelineController::releasePipeline(int pipeline_id) {
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    pipelines_[pipeline_id]->in_use = false;
    pipelines_[pipeline_id]->reset();
    available_pipeline_ids_.push(pipeline_id);
    pipeline_cv_.notify_one();
}

void PipelineController::processBatch(
    int pipeline_id,
    const std::array<std::string, 4>& input_files,
    const std::string& output_file) {
    
    auto& ctx = pipelines_[pipeline_id];
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // 1 read 4 images
        std::array<bool, 4> valid_images = {false, false, false, false};
        for (int i = 0; i < 4; ++i) {
            if (!input_files[i].empty()) {
                if (io_manager_->readJpegSync(
                    input_files[i],
                    ctx->h_jpeg_buffers[i],
                    ctx->jpeg_sizes[i],
                    config_.max_jpeg_size)) {
                    valid_images[i] = true;
                    if (config_.verbose) {
                        std::cout << "Read: " << input_files[i] 
                                 << " (" << ctx->jpeg_sizes[i] << " bytes)" << std::endl;
                    }
                }
            }
        }

        // 1.5 用 nvjpegGetImageInfo 读取宽高 + 按需分配 decode buffer
        int src_width = 0;
        int src_height = 0;
        bool src_dim_inited = false;

        for (int i = 0; i < 4; ++i) {
            if (!valid_images[i]) {
                std::memset(&ctx->d_src_images[i], 0, sizeof(nvjpegImage_t));
                continue;
            }

            int w = 0, h = 0;
            if (!ctx->decoder->getImageInfo(
                    ctx->h_jpeg_buffers[i],
                    ctx->jpeg_sizes[i],
                    w, h)) {
                std::cerr << "Failed to get JPEG image info for file: "
                          << input_files[i] << std::endl;
                releasePipeline(pipeline_id);
                return;
            }

            if (!src_dim_inited) {
                src_width = w;
                src_height = h;
                src_dim_inited = true;
            } else {
                if (w != src_width || h != src_height) {
                    std::cerr << "Inconsistent image size in batch. "
                              << "Expected " << src_width << "x" << src_height
                              << ", got " << w << "x" << h
                              << " for file: " << input_files[i] << std::endl;
                    releasePipeline(pipeline_id);
                    return;
                }
            }

            size_t plane_size   = static_cast<size_t>(w) * h;
            size_t required_size = plane_size * 3;

            memory_pool_->ensureDecodeBuffer(pipeline_id, i, required_size);

            PipelineMemory* pm = ctx->pipeline_memory;
            uint8_t* base_ptr = static_cast<uint8_t*>(pm->device_decode_buffers[i]);

            std::memset(&ctx->d_src_images[i], 0, sizeof(nvjpegImage_t));
            ctx->d_src_images[i].channel[0] = base_ptr;
            ctx->d_src_images[i].channel[1] = base_ptr + plane_size;
            ctx->d_src_images[i].channel[2] = base_ptr + 2 * plane_size;
            ctx->d_src_images[i].pitch[0]   = w;
            ctx->d_src_images[i].pitch[1]   = w;
            ctx->d_src_images[i].pitch[2]   = w;
        }

        if (!src_dim_inited) {
            // 整个 batch 都是空的（几乎不会发生），直接返回
            releasePipeline(pipeline_id);
            return;
        }
        
        // ==== 2 解码：满 4 张用 batched，不足 4 张用单张解码 ====
        int valid_count = 0;
        for (int i = 0; i < 4; ++i) {
            if (valid_images[i]) ++valid_count;
        }

       bool decode_ok = true;
        if (valid_count == 4) {
            decode_ok = ctx->decoder->decodeBatched(
                ctx->h_jpeg_buffers,
                ctx->jpeg_sizes,
                ctx->d_src_images,
                ctx->stream);
        } else if (valid_count > 0) {
            for (int i = 0; i < 4; ++i) {
                if (!valid_images[i]) continue;
                if (!ctx->decoder->decodeSingle(
                        ctx->h_jpeg_buffers[i],
                        ctx->jpeg_sizes[i],
                        ctx->d_src_images[i],
                        ctx->stream)) {
                    decode_ok = false;
                    break;
                }
            }
        } else {
            decode_ok = true;
        }

        if (!decode_ok) {
            std::cerr << "Failed to decode batch" << std::endl;
            releasePipeline(pipeline_id);
            return;
        }

        // 这里即使 valid_count==0，record 一个空 stream 的 event 也没问题
        cudaEventRecord(ctx->decode_done, ctx->stream);
        cudaEventSynchronize(ctx->decode_done);

        // 3 concat：对 valid 的复制，invalid 的用 fillBlack 补齐黑色
        int concat_width  = src_width;
        int concat_height = src_height * 4;  // 始终按 4 个 slot 布局，多出来的用黑补

        if (!concatenator_->concatenateVertical(
            ctx->d_src_images,
            valid_images,
            ctx->d_concat_image,
            src_width,
            src_height,
            concat_width,
            concat_height,
            ctx->stream)) {
            std::cerr << "Failed to concatenate images" << std::endl;
            releasePipeline(pipeline_id);
            return;
        }

        cudaEventRecord(ctx->concat_done, ctx->stream);
        cudaEventSynchronize(ctx->concat_done);
        
        // 4 resize：对“已经用真实图片+黑色补齐”的大图做缩放
        if (!resizer_->resize(
            ctx->d_concat_image,
            ctx->d_resized_image,
            concat_width,
            concat_height,
            config_.target_width,
            config_.target_height,
            ctx->stream)) {
            std::cerr << "Failed to resize image" << std::endl;
            releasePipeline(pipeline_id);
            return;
        }
        
        cudaEventRecord(ctx->resize_done, ctx->stream);
        cudaEventSynchronize(ctx->resize_done);
        
        // 5 encode + 6 write（保持原来逻辑）
        if (!ctx->encoder->encode(
            ctx->d_resized_image,
            config_.target_width,
            config_.target_height,
            ctx->h_encoded_buffer,
            ctx->encoded_size,
            ctx->stream)) {
            std::cerr << "Failed to encode image" << std::endl;
            releasePipeline(pipeline_id);
            return;
        }

        cudaEventRecord(ctx->encode_done, ctx->stream);
        cudaEventSynchronize(ctx->encode_done);
        
        if (!io_manager_->writeJpegSync(
            output_file,
            ctx->h_encoded_buffer,
            ctx->encoded_size)) {
            std::cerr << "Failed to write output file: " << output_file << std::endl;
            releasePipeline(pipeline_id);
            return;
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(end_time - start_time).count();
        
        stats_.batches_processed++;
        stats_.images_processed += 4;
        
        if (config_.verbose) {
            std::cout << "Batch processed in " << elapsed << "s, output: " 
                     << output_file << " (" << ctx->encoded_size << " bytes)" << std::endl;
        }
        
    } catch (const std::exception& e) {
        std::cerr << "Error processing batch: " << e.what() << std::endl;
    }
    
    releasePipeline(pipeline_id);
}

bool PipelineController::processDirectory(
    const std::string& input_dir,
    const std::string& output_dir) {
    
    stats_.start_time = std::chrono::high_resolution_clock::now();
    
    // create output directory if not exists
    MKDIR(output_dir.c_str());
    
    // get list of JPEG files
    auto files = io_manager_->getJpegFiles(input_dir);
    if (files.empty()) {
        std::cerr << "No JPEG files found in " << input_dir << std::endl;
        return false;
    }
    
    std::cout << "Found " << files.size() << " JPEG files" << std::endl;

        auto get_base_name_no_ext = [](const std::string& path) {
        size_t pos = path.find_last_of("/\\");
        std::string name = (pos == std::string::npos) ? path : path.substr(pos + 1);
        size_t dot = name.find_last_of('.');
        if (dot != std::string::npos) {
            name = name.substr(0, dot);
        }
        return name;
    };
    
    // process files in batches of 4
    std::vector<std::thread> threads;
    
    for (size_t i = 0; i < files.size(); i += 4) {
        // prepare batch of 4 files
        std::array<std::string, 4> batch_files;
        for (int j = 0; j < 4; ++j) {
            if (i + j < files.size()) {
                batch_files[j] = files[i + j];
            } else {
                batch_files[j] = "";  // empty string for missing images
            }
        }
        
        // output file name: first image name + "_merge"
        std::string base_name = batch_files[0].empty()
            ? ("output_" + std::to_string(i / 4))
            : get_base_name_no_ext(batch_files[0]);
#ifdef _WIN32
        std::string output_file = output_dir + "\\" + base_name + "_merge.jpg";
#else
        std::string output_file = output_dir + "/" + base_name + "_merge.jpg";
#endif
        
        // get available pipeline
        int pipeline_id = acquirePipeline();
        
        threads.emplace_back([this, pipeline_id, batch_files, output_file]() {
            processBatch(pipeline_id, batch_files, output_file);
        });
        
        // restrict number of concurrent threads
        if (threads.size() >= static_cast<size_t>(config_.num_pipelines)) {
            for (auto& t : threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
            threads.clear();
        }
    }
    
    // wait for remaining threads
    for (auto& t : threads) {
        if (t.joinable()) {
            t.join();
        }
    }
    
    waitForCompletion();
    
    return true;
}

void PipelineController::waitForCompletion() {
    // synchronize all pipelines
    for (auto& pipeline : pipelines_) {
        cudaStreamSynchronize(pipeline->stream);
    }
}

void PipelineController::printStatistics() const {
    auto end_time = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double>(
        end_time - stats_.start_time).count();
    
    std::cout << "\n=== Processing Statistics ===" << std::endl;
    std::cout << "Total batches: " << stats_.batches_processed << std::endl;
    std::cout << "Total images: " << stats_.images_processed << std::endl;
    std::cout << "Total time: " << total_time << " seconds" << std::endl;
    std::cout << "Throughput: " << stats_.batches_processed / total_time 
              << " batches/sec" << std::endl;
    std::cout << "Throughput: " << stats_.images_processed / total_time 
              << " images/sec" << std::endl;
    std::cout << "============================\n" << std::endl;
}