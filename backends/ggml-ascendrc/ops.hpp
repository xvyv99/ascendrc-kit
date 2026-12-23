#pragma once

#include "ggml.h"

namespace ggml_ascendrc {

struct AscendRCContext;

bool supports_op(const ggml_tensor * op);
enum ggml_status compute_node(AscendRCContext * ctx, ggml_tensor * node);

}  // namespace ggml_ascendrc
