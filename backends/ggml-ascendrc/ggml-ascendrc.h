#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_ASCENDRC_NAME "AscendRC"

GGML_BACKEND_API ggml_backend_t     ggml_backend_ascendrc_init(int device);
GGML_BACKEND_API bool               ggml_backend_is_ascendrc(ggml_backend_t backend);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_ascendrc_reg(void);

#ifdef __cplusplus
}
#endif
