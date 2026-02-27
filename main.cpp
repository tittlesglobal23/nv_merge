#include "pipeline_controller.hpp"
#include <iostream>
#include <cstring>

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " <input_dir> <output_dir> [options]" << std::endl;
    std::cout << "\nOptions:" << std::endl;
    std::cout << "  --pipelines <N>     Number of concurrent pipelines (default: 4)" << std::endl;
    std::cout << "  --quality <Q>       JPEG quality 1-100 (default: 90)" << std::endl;
    std::cout << "  --width <W>         Target width (default: 2048)" << std::endl;
    std::cout << "  --height <H>        Target height (default: 2000)" << std::endl;
    std::cout << "  --verbose           Enable verbose output" << std::endl;
    std::cout << "  --help              Show this help message" << std::endl;
    std::cout << "\nExample:" << std::endl;
    std::cout << "  " << program_name << " ./input ./output --pipelines 8 --quality 95" << std::endl;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printUsage(argv[0]);
        return 1;
    }
    
    // check for help flag
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0) {
            printUsage(argv[0]);
            return 0;
        }
    }
    
    std::string input_dir = argv[1];
    std::string output_dir = argv[2];
    
    // config parameters with default values
    FullConfig config;
    
    // retrieve optional parameters
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--pipelines") == 0 && i + 1 < argc) {
            config.num_pipelines = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--quality") == 0 && i + 1 < argc) {
            config.jpeg_quality = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            config.target_width = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            config.target_height = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--verbose") == 0) {
            config.verbose = true;
        }
    }
    
    // print configuration
    std::cout << "\n=== Configuration ===" << std::endl;
    std::cout << "Input directory: " << input_dir << std::endl;
    std::cout << "Output directory: " << output_dir << std::endl;
    std::cout << "Number of pipelines: " << config.num_pipelines << std::endl;
    std::cout << "Source image size: " << config.source_width << "x" 
              << config.source_height << std::endl;
    std::cout << "Concat image size: " << config.concat_width << "x" 
              << config.concat_height << std::endl;
    std::cout << "Target image size: " << config.target_width << "x" 
              << config.target_height << std::endl;
    std::cout << "JPEG quality: " << config.jpeg_quality << std::endl;
    std::cout << "=====================\n" << std::endl;
    
    try {
        // create pipeline
        PipelineController controller(config);
        
        // Use the real size of the first image to initialize config_ and video memory
        if (!controller.initializeForDirectory(input_dir)) {
            std::cerr << "Initialization failed!" << std::endl;
            return 1;
        }

        // process directory
        if (!controller.processDirectory(input_dir, output_dir)) {
            std::cerr << "Processing failed!" << std::endl;
            return 1;
        }
        
        // print statistics
        controller.printStatistics();
        
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }
    
    std::cout << "Processing completed successfully!" << std::endl;
    return 0;
}