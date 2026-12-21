#include "runtime/kernel_loader.hpp"

#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "runtime/rt.h"
#pragma GCC diagnostic pop

namespace asckit::runtime {

namespace {

#ifdef ASCKIT_HOTLOAD_KERNELS
bool read_file_bytes(const std::string& path, std::vector<uint8_t>* out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out->resize(static_cast<size_t>(sz));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out->data()), sz));
}
#endif

}  // namespace

KernelLoader::~KernelLoader() {
    unload_all();
}

const EmbeddedKernelDesc* KernelLoader::find_desc(const char* kernel_name) const {
    size_t count = 0;
    const EmbeddedKernelDesc* table = get_embedded_kernels(&count);
    for (size_t i = 0; i < count; ++i) {
        if (std::string(table[i].name) == kernel_name) {
            return &table[i];
        }
    }
    return nullptr;
}

asckit_status_t KernelLoader::load_bundle_locked(const EmbeddedKernelDesc& desc,
                                                 std::string*              err_out) {
    const void* elf_ptr  = desc.elf_data;
    size_t      elf_size = desc.elf_size;
    bool        hotload  = false;
    std::vector<uint8_t> disk_buf;

#ifdef ASCKIT_HOTLOAD_KERNELS
    if (const char* dir = std::getenv("ASCKIT_KERNEL_DIR")) {
        if (dir[0] != '\0') {
            std::string path = dir;
            if (path.back() != '/') {
                path.push_back('/');
            }
            path += desc.filename;
            if (read_file_bytes(path, &disk_buf)) {
                elf_ptr  = disk_buf.data();
                elf_size = disk_buf.size();
                hotload  = true;
            }
        }
    }
#endif

    if (elf_ptr == nullptr || elf_size == 0) {
        if (err_out) {
            *err_out = std::string("empty ELF binary for kernel: ") + desc.name;
        }
        return ASCKIT_ERR_KERNEL_LOAD;
    }

    rtDevBinary_t bin{};
    bin.magic   = RT_DEV_BINARY_MAGIC_ELF;
    bin.version = 0;
    bin.data    = elf_ptr;
    bin.length  = elf_size;

    void* bin_handle = nullptr;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    rtError_t r = rtDevBinaryRegister(&bin, &bin_handle);
#pragma GCC diagnostic pop
    if (r != RT_ERROR_NONE) {
        if (err_out) {
            *err_out = std::string("rtDevBinaryRegister failed for ") + desc.name +
                       " (rc=" + std::to_string(r) + ")";
        }
        return ASCKIT_ERR_KERNEL_LOAD;
    }

    LoadedBundle bundle;
    bundle.bin_handle = bin_handle;
    bundle.hotloaded  = hotload;

    for (size_t i = 0; i < desc.entry_count; ++i) {
        const char* entry = desc.entries[i];
        int stub_val = 0;
        // Store the stub integer directly inside bundle.stubs map node so its
        // address remains stable across unordered_map rehashes.
        auto [it, inserted] = bundle.stubs.emplace(entry, stub_val);
        (void)inserted;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        r = rtFunctionRegister(bin_handle, &it->second, entry,
                               reinterpret_cast<const void*>(entry), 0);
        if (r != RT_ERROR_NONE) {
            if (err_out) {
                *err_out = std::string("rtFunctionRegister failed for ") + entry +
                           " (rc=" + std::to_string(r) + ")";
            }
            rtDevBinaryUnRegister(bin_handle);
            return ASCKIT_ERR_KERNEL_LOAD;
        }
#pragma GCC diagnostic pop
    }

    bundles_.emplace(desc.name, std::move(bundle));
    return ASCKIT_OK;
}

asckit_status_t KernelLoader::get_entry(const char*  kernel_name,
                                        const char*  entry_name,
                                        void**       stub_out,
                                        std::string* err_out) {
    if (!kernel_name || !entry_name || !stub_out) {
        if (err_out) {
            *err_out = "null argument to KernelLoader::get_entry";
        }
        return ASCKIT_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    auto bit = bundles_.find(kernel_name);
    if (bit == bundles_.end()) {
        const EmbeddedKernelDesc* desc = find_desc(kernel_name);
        if (desc == nullptr) {
            if (err_out) {
                *err_out = std::string("unknown kernel bundle: ") + kernel_name;
            }
            return ASCKIT_ERR_KERNEL_LOAD;
        }
        asckit_status_t st = load_bundle_locked(*desc, err_out);
        if (st != ASCKIT_OK) {
            return st;
        }
        bit = bundles_.find(kernel_name);
    }

    auto sit = bit->second.stubs.find(entry_name);
    if (sit == bit->second.stubs.end()) {
        if (err_out) {
            *err_out = std::string("unknown kernel entry: ") + entry_name;
        }
        return ASCKIT_ERR_KERNEL_LOAD;
    }

    *stub_out = static_cast<void*>(&sit->second);
    return ASCKIT_OK;
}

asckit_status_t KernelLoader::launch(void*        stub,
                                     uint32_t     blocks,
                                     void*        args,
                                     uint32_t     args_size,
                                     aclrtStream  stream,
                                     int32_t*     rt_err_out,
                                     std::string* err_out) {
    if (!stub || blocks == 0) {
        if (err_out) {
            *err_out = "invalid stub or block count";
        }
        return ASCKIT_ERR_INVALID_ARG;
    }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    rtError_t r = rtKernelLaunch(stub, blocks, args, args_size, nullptr, stream);
#pragma GCC diagnostic pop
    if (rt_err_out) {
        *rt_err_out = static_cast<int32_t>(r);
    }
    if (r != RT_ERROR_NONE) {
        if (err_out) {
            *err_out = "rtKernelLaunch failed (rc=" + std::to_string(r) + ")";
        }
        return ASCKIT_ERR_KERNEL_LAUNCH;
    }
    return ASCKIT_OK;
}

bool KernelLoader::loaded_from_hotload(const char* kernel_name) const {
    if (!kernel_name) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = bundles_.find(kernel_name);
    return it != bundles_.end() && it->second.hotloaded;
}

void KernelLoader::unload_all() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& kv : bundles_) {
        if (kv.second.bin_handle != nullptr) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
            rtDevBinaryUnRegister(kv.second.bin_handle);
#pragma GCC diagnostic pop
            kv.second.bin_handle = nullptr;
        }
    }
    bundles_.clear();
}

}  // namespace asckit::runtime
