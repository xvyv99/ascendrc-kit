#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <gtest/gtest.h>

namespace asckit::test {

struct CompareStats {
    size_t total         = 0;
    size_t errors        = 0;
    double max_abs       = 0.0;
    double max_rel       = 0.0;
    double cosine        = 1.0;
    size_t first_bad_idx = 0;
    double first_bad_ref = 0.0;
    double first_bad_got = 0.0;
};

template <typename T>
inline CompareStats compare_arrays(const T* ref, const T* got, size_t n,
                                   double atol, double rtol) {
    CompareStats s;
    s.total = n;
    double dot = 0.0, norm_r = 0.0, norm_g = 0.0;
    bool recorded_first = false;

    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        const double abs_err = std::fabs(r - g);
        const double denom   = std::fmax(std::fabs(r), 1e-12);
        const double rel_err = abs_err / denom;

        if (abs_err > s.max_abs) s.max_abs = abs_err;
        if (rel_err > s.max_rel) s.max_rel = rel_err;

        dot    += r * g;
        norm_r += r * r;
        norm_g += g * g;

        const bool bad = std::isnan(r) || std::isnan(g) ||
                         abs_err > (atol + rtol * std::fabs(r));
        if (bad) {
            if (!recorded_first) {
                s.first_bad_idx = i;
                s.first_bad_ref = r;
                s.first_bad_got = g;
                recorded_first  = true;
            }
            ++s.errors;
        }
    }

    if (norm_r > 0.0 && norm_g > 0.0) {
        s.cosine = dot / (std::sqrt(norm_r) * std::sqrt(norm_g));
    }
    return s;
}

template <typename T>
inline void expect_allclose(const T* ref, const T* got, size_t n,
                            double atol, double rtol, const char* label = "") {
    CompareStats s = compare_arrays(ref, got, n, atol, rtol);
    EXPECT_EQ(s.errors, 0u)
        << label << " mismatch: " << s.errors << "/" << s.total
        << " max_abs=" << s.max_abs << " max_rel=" << s.max_rel
        << " cosine=" << s.cosine
        << " first_bad[" << s.first_bad_idx << "] ref=" << s.first_bad_ref
        << " got=" << s.first_bad_got;
}

}  // namespace asckit::test
