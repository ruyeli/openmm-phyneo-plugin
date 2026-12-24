#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace atm {
// Limit empty-space overhead in vapor slabs. Coarsening preserves the
// minimum cell width needed to search just the adjacent periodic cells.
inline std::array<int, 3> cellGrid(const double* lengths, double radius, int n) {
    if (!(radius > 0 && std::isfinite(radius)) || n <= 0)
        throw std::invalid_argument("Invalid ATM cell parameters");
    std::array<int, 3> grid;
    const int limit = int(std::min<long long>(std::numeric_limits<int>::max(), std::max(64LL, 4LL*n)));
    for (int k = 0; k < 3; k++) {
        if (!(lengths[k] > 0 && std::isfinite(lengths[k])))
            throw std::invalid_argument("Invalid ATM cell lengths");
        grid[k] = std::max(1, int(std::min(double(limit), std::floor(lengths[k]/radius))));
    }
    while (grid[0] > limit/grid[1]/grid[2])
        *std::max_element(grid.begin(), grid.end()) /= 2;
    return grid;
}
}
