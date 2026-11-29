#pragma once
#include "v5_stages.h"

// Device-resident S6 with conservative tile rejection before inverse warping.
namespace v6 {
void warp_blend(const uint8_t* a, int aw, int ah, const uint8_t* b, int bw, int bh,
                const V5HomographyResult* device_result, Image& panorama);
// Untimed comparison of the canvas mask and crop with tile rejection disabled.
bool verify_warp_tiles(const Image& a, const Image& b, const Homography& homography,
                       int& rejected_tiles);
}
