// Unified V0–V7 benchmark and untimed parity checks.
// Reuse V6's measurement and single-version profiling modes.
#define main benchmark_single_version
#include "../v6/benchmark_pair.cpp"
#undef main
#include "../v2/verify_helpers.h"
#include <algorithm>
#include <memory>

namespace {
constexpr int versions = 8;

struct Parity {
    bool pass = false, features = false, inliers = false, shape = false;
    double projection = -1, mae = -1;
    int max_rgb = -1;
};

Parity compare_outputs(const PipelineResult& ref, const PipelineResult& result,
                       const Image& right, bool exact) {
    Parity p;
    p.features = ref.nKpA == result.nKpA && ref.nKpB == result.nKpB &&
                 ref.nMatches == result.nMatches &&
                 v2_equal_keypoints(ref.keypointsA, result.keypointsA) &&
                 v2_equal_keypoints(ref.keypointsB, result.keypointsB) &&
                 v2_equal_matches(ref.matches, result.matches);
    p.inliers = ref.nInliers == result.nInliers;
    p.projection = v2_projection_error(ref.H, result.H, right.w, right.h, ref.keypointsB);
    p.shape = valid_rgb_image(result.panorama) && ref.panorama.w == result.panorama.w &&
              ref.panorama.h == result.panorama.h;
    if (p.shape) {
        p.max_rgb = 0;
        double sum = 0;
        for (size_t i = 0; i < ref.panorama.data.size(); ++i) {
            const int d = std::abs(int(ref.panorama.data[i])-int(result.panorama.data[i]));
            p.max_rgb = std::max(p.max_rgb,d);
            sum += d;
        }
        p.mae = sum / ref.panorama.data.size();
    }
    const bool h_ok = exact ? p.projection == 0 &&
                              std::equal(ref.H.h, ref.H.h + 9, result.H.h)
                            : p.projection <= 1e-3;
    p.pass = p.features && p.inliers && p.shape && p.max_rgb <= (exact ? 0 : 1) && h_ok;
    return p;
}

void write_parity(std::ostream& out, const Parity& p) {
    out << std::boolalpha << "{\"pass\":" << p.pass << ",\"features\":" << p.features
        << ",\"inliers\":" << p.inliers << ",\"shape\":" << p.shape << ",\"projection_px\":";
    if (std::isfinite(p.projection)) out << p.projection; else out << "null";
    out << ",\"rgb_max\":" << p.max_rgb << ",\"rgb_mae\":" << p.mae << '}';
}

void verify(const Image& a, const Image& b, const std::string& out_dir) {
    std::ofstream output(out_dir + "/verification.json");
    if (!output) throw std::runtime_error("Cannot write verification");
    PipelineResult baseline, previous;
    bool baseline_ok = false, previous_ok = false;
    output << std::setprecision(17) << '[';
    for (int v = 0; v < versions; ++v) {
        PipelineResult result;
        result.collect_debug = true;
        bool ok = false;
        std::string error;
        try {
            ok = get_version(v)(a,b,result) && valid_rgb_image(result.panorama);
            if (!ok) error = "Pipeline failed to produce a panorama";
        } catch (const std::exception& e) { error = e.what(); }
        Parity cpu, adjacent;
        if (v && ok && baseline_ok) cpu = compare_outputs(baseline,result,b,false);
        if (v && ok && previous_ok) {
            const PipelineResult& ref = v == 1 ? baseline : previous;
            adjacent = compare_outputs(ref,result,b,v != 1 && v != 4);
        }
        if (v) output << ',';
        const char* status = !ok ? (v && !baseline_ok ? "consistent_failure" : "pipeline_failed")
                                : v == 0 ? "baseline" : !baseline_ok ? "baseline_unavailable"
                                : cpu.pass ? "pass" : "parity_failed";
        output << "{\"version\":" << v << ",\"status\":" << json_string(status)
               << ",\"error\":" << json_string(error) << ",\"vs_v0\":";
        if (v && ok && baseline_ok) write_parity(output,cpu); else output << "null";
        output << ",\"vs_previous\":";
        if (v && ok && previous_ok) write_parity(output,adjacent); else output << "null";
        output << '}';
        if (v == 0) { baseline = std::move(result); baseline_ok = ok; }
        else { previous = std::move(result); }
        previous_ok = ok;
    }
    output << "]\n";
    if (!output) throw std::runtime_error("Cannot finish verification");
}
}

int main(int argc, char** argv) {
    if (argc == 7 && std::string(argv[1]) != "--all")
        return benchmark_single_version(argc,argv);
    if (argc != 7 || std::string(argv[1]) != "--all") return 2;
    try {
        const Image a = load(argv[2]), b = load(argv[3]);
        const std::string out_dir = argv[4];
        const int runs = std::stoi(argv[5]), start = std::stoi(argv[6]) % 7;
        if (runs < 5 || start < 0) throw std::runtime_error("Invalid measurement parameters");
        int device;
        cudaDeviceProp props{};
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaGetDeviceProperties(&props,device) != cudaSuccess)
            throw std::runtime_error("CUDA device unavailable");
        std::array<std::unique_ptr<Measurement>,versions> measurements;
        std::array<std::string,versions> errors;
        for (int v = 0; v < versions; ++v)
            measurements[v].reset(new Measurement(v));

        const auto warmup = [&](int v) {
            try { measurements[v]->warmup(a,b); }
            catch (const std::exception& e) { errors[v] = e.what(); }
        };
        const auto timed = [&](int v, int position) {
            if (!errors[v].empty()) return;
            try { measurements[v]->measure(a,b,position); }
            catch (const std::exception& e) { errors[v] = e.what(); }
        };

        warmup(0);
        for (int i = 0; i < runs; ++i) timed(0,i);
        for (int i = 0; i < 7; ++i) warmup(1 + (start + i) % 7);
        for (int round = 0; round < runs; ++round)
            for (int i = 0; i < 7; ++i)
                timed(1 + (start + round + i) % 7, round * 7 + i);

        for (int v = 0; v < versions; ++v) {
            const std::string prefix = out_dir + "/v" + std::to_string(v);
            if (errors[v].empty()) {
                try { measurements[v]->write(a,b,prefix + ".png",prefix + ".json",props.name,v != 0); }
                catch (const std::exception& e) { errors[v] = e.what(); }
            }
            if (!errors[v].empty()) failed(prefix + ".json",errors[v]);
            measurements[v].reset();
        }
        verify(a,b,out_dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
