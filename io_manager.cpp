#include "io_manager.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>

#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

IOManager::IOManager(int num_read_threads, int num_write_threads)
    : num_read_threads_(num_read_threads),
      num_write_threads_(num_write_threads) {
}

IOManager::~IOManager() {
}

bool IOManager::readJpegSync(const std::string& filename,
                             uint8_t* buffer,
                             size_t& size,
                             size_t max_size) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return false;
    }
    
    std::streamsize file_size = file.tellg();
    if (file_size > static_cast<std::streamsize>(max_size)) {
        std::cerr << "File too large: " << filename << std::endl;
        return false;
    }
    
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buffer), file_size)) {
        std::cerr << "Failed to read file: " << filename << std::endl;
        return false;
    }
    
    size = file_size;
    return true;
}

bool IOManager::writeJpegSync(const std::string& filename,
                              uint8_t* buffer,
                              size_t size) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to create file: " << filename << std::endl;
        return false;
    }
    
    if (!file.write(reinterpret_cast<char*>(buffer), size)) {
        std::cerr << "Failed to write file: " << filename << std::endl;
        return false;
    }
    
    return true;
}

std::vector<std::string> IOManager::getJpegFiles(const std::string& directory) {
    std::vector<std::string> files;
    
#ifdef _WIN32
    // Windows implementation
    std::string search_path = directory + "\\*.jpg";
    WIN32_FIND_DATAA find_data;
    HANDLE hFind = FindFirstFileA(search_path.c_str(), &find_data);
    
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (!(find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                files.push_back(directory + "\\" + find_data.cFileName);
            }
        } while (FindNextFileA(hFind, &find_data));
        FindClose(hFind);
    }
    
    // Also search for .jpeg files
    search_path = directory + "\\*.jpeg";
    hFind = FindFirstFileA(search_path.c_str(), &find_data);
    
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (!(find_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                files.push_back(directory + "\\" + find_data.cFileName);
            }
        } while (FindNextFileA(hFind, &find_data));
        FindClose(hFind);
    }
    
#else
    // Linux implementation
    DIR* dir = opendir(directory.c_str());
    if (!dir) {
        std::cerr << "Failed to open directory: " << directory << std::endl;
        return files;
    }
    
    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string filename = entry->d_name;
        
        // check for .jpg or .jpeg extension
        if (filename.size() > 4) {
            std::string ext = filename.substr(filename.size() - 4);
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            
            if (ext == ".jpg") {
                files.push_back(directory + "/" + filename);
            } else if (filename.size() > 5) {
                ext = filename.substr(filename.size() - 5);
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".jpeg") {
                    files.push_back(directory + "/" + filename);
                }
            }
        }
    }
    
    closedir(dir);
#endif
    
    // sort files alphabetically
    // std::sort(files.begin(), files.end());

    // Sort by the number before the first '_' in the file name (high-performance version)
    auto extract_leading_number = [](const std::string& path) -> int {
        // Find the starting position of the file name
        size_t start = path.find_last_of("/\\");
        if (start == std::string::npos) start = 0;
        else ++start;

        int value = 0;
        for (size_t i = start; i < path.size(); ++i) {
            char c = path[i];
            if (c == '_') break;
            if (c < '0' || c > '9') break;
            value = value * 10 + (c - '0');
        }
        return value;
    };

    const size_t n = files.size();
    std::vector<int> keys;
    keys.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        keys.push_back(extract_leading_number(files[i]));
    }

    std::vector<size_t> indices(n);
    for (size_t i = 0; i < n; ++i) indices[i] = i;

    std::sort(indices.begin(), indices.end(),
              [&](size_t a, size_t b) {
                  if (keys[a] != keys[b]) return keys[a] < keys[b];
                  // If the numbers are the same, sort them by the lexicographical order of the complete path.
                  return files[a] < files[b];
              });

    std::vector<std::string> sorted;
    sorted.reserve(n);
    for (size_t i : indices) {
        sorted.push_back(std::move(files[i]));
    }
    files.swap(sorted);

    return files;


}