#pragma once

struct ggml_cgraph;
struct ggml_backend_graph_optimize_params;

namespace ggml_ascendrc {

struct AscendRCContext;

void optimize_graph(AscendRCContext * ctx,
                    ggml_cgraph * cgraph,
                    ggml_backend_graph_optimize_params * params);

}  // namespace ggml_ascendrc
