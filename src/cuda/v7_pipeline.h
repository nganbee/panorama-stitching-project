// File: v7_pipeline.h
// Authors: Team 8 (Thụ: V7 owner)
// Description: V7 pipeline entry points. Enable with PANORAMA_WITH_V7.
// External sources: none.
#pragma once
#include "../core_headers/common.h"

// V7 = V6's device-resident S1-S4/S6 with warp-per-hypothesis scoring
// for RANSAC in S5 (v7_stage5.cu).
bool run_v7(const Image& A, const Image& B, PipelineResult& out);

// CLI smoke test: V7 must reproduce V6 bit for bit on a synthetic pair
// (same keypoints, matches, inliers, H and panorama bytes).
bool cuda_selftest_v7();
