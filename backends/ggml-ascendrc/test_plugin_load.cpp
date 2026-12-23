#include <cstdio>
#include <dlfcn.h>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <libggml-ascendrc.so>\n", argv[0]);
        return 2;
    }

    void * handle = dlopen(argv[1], RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }

    const char * required[] = { "ggml_backend_init", "ggml_backend_score" };
    for (const char * sym : required) {
        if (!dlsym(handle, sym)) {
            std::fprintf(stderr, "missing symbol: %s\n", sym);
            dlclose(handle);
            return 1;
        }
    }

    dlclose(handle);
    std::printf("plugin load smoke OK\n");
    return 0;
}
