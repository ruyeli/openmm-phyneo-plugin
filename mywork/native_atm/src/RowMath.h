// Shared by the NVRTC kernel and its host-side boundary tests.
#ifndef ATM_INLINE
#define ATM_INLINE inline
#endif
namespace atm {
// Both edge vectors have norm < rc. Their conversion, subtraction and dot
// product introduce absolute error of order float epsilon times rc^2.
// Recompute well before a rounding error could change the cutoff decision.
// Recompute very short differences too, where cancellation is significant.
ATM_INLINE bool needsExactDifference(float r2, float cutoff2) {
    return !(r2 > 1.e-4f*cutoff2 &&
             (r2 < (1.f-4.e-6f)*cutoff2 || r2 > (1.f+4.e-6f)*cutoff2));
}
}
