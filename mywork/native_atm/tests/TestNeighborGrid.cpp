#include "CellGrid.h"
#include <stdexcept>

int main() {
    const double box[] = {6.68, 6.68, 33.4};
    const int particles = 26460;
    if (atm::cellGrid(box, 1.2, particles) != std::array<int, 3>{5, 5, 27})
        throw std::runtime_error("Unexpected grid for the 450 K slab");
    for (double radius : {0.9, 1.2, box[0]/5, 0.05}) {
        const auto grid = atm::cellGrid(box, radius, particles);
        if (1LL*grid[0]*grid[1]*grid[2] > 4*particles)
            throw std::runtime_error("Too many cells");
        for (int k = 0; k < 3; ++k)
            if (grid[k] < 1 || box[k]/grid[k] < radius)
                throw std::runtime_error("Cell width does not cover the search radius");
    }
    try {
        atm::cellGrid(box, 0, particles);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("Zero radius accepted");
}
