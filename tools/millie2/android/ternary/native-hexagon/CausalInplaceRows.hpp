#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace millie_htp {
// Preserve three original rows at each chunk boundary before any writer runs.
// Descending traversal then makes a four-tap causal operation safe in place,
// regardless of the order in which the pool executes independent chunks.
template<class Pool, class Operation>
void causal_inplace_rows(std::vector<float>& values, const std::vector<float>& past,
                         size_t width, size_t chunk_rows, Pool& pool, Operation operation) {
    if (!width || !chunk_rows || values.empty() || values.size()%width || past.size()!=3*width)
        throw std::runtime_error("Invalid causal in-place row extent");
    const size_t rows=values.size()/width, chunks=(rows+chunk_rows-1)/chunk_rows;
    std::vector<float> halos(chunks*3*width);
    for (size_t chunk=0; chunk<chunks; ++chunk) {
        const size_t first=chunk*chunk_rows;
        for (size_t tap=0; tap<3; ++tap) {
            const auto at=static_cast<ptrdiff_t>(first)+static_cast<ptrdiff_t>(tap)-3;
            const float* source=at<0?past.data()+(at+3)*width:values.data()+at*width;
            std::copy_n(source,width,halos.data()+(chunk*3+tap)*width);
        }
    }
    pool.run(chunks,[&](size_t chunk) {
        const size_t first=chunk*chunk_rows, end=std::min(rows,first+chunk_rows);
        for (size_t t=end; t-->first;) {
            std::array<const float*,4> source;
            for (size_t tap=0; tap<4; ++tap) {
                const auto at=static_cast<ptrdiff_t>(t)+static_cast<ptrdiff_t>(tap)-3;
                source[tap]=at<static_cast<ptrdiff_t>(first)
                    ?halos.data()+(chunk*3+static_cast<size_t>(at-static_cast<ptrdiff_t>(first)+3))*width
                    :values.data()+at*width;
            }
            operation(t,source);
        }
    },true);
}
}
