/**
 * Correctness tests for the C++ RMI container (cpp/include/rmi.hpp).
 *
 *   test_rmi                       Run built-in tests (needs models/rmi_parameters.json and
 *                                  tests/reference_predictions.json, run from repo root).
 *   test_rmi --data D --model M [--queries Q ...]
 *                                  Additionally check every lookup on dataset D against
 *                                  std::lower_bound, for all dataset keys and each query file.
 *   test_rmi --dump --data D --model M --queries Q --out out.csv
 *                                  Write key,leaf,prediction,lower,upper,lookup for each query
 *                                  (used by tests/test_cpp_rmi.py to cross-check Python).
 */

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "dataset_loader.hpp"
#include "nlohmann/json.hpp"
#include "rmi.hpp"

using namespace learned_index;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::cerr << "FAIL [" << __LINE__ << "]: " << msg << "\n";           \
        }                                                                        \
    } while (0)

static size_t ref_lower_bound(const std::vector<int64_t>& d, int64_t key) {
    return static_cast<size_t>(std::lower_bound(d.begin(), d.end(), key) - d.begin());
}

static nlohmann::json make_model(int64_t n, double s1_slope, double s1_icept,
                                 const std::vector<nlohmann::json>& leaves) {
    nlohmann::json j;
    j["format_version"] = 1;
    j["num_keys"] = n;
    j["num_leaf_models"] = leaves.size();
    j["prediction_rules"] = {
        {"routing", "truncate_toward_zero_then_clamp"},
        {"leaf_prediction", "floor_then_clamp"},
        {"search_bounds", "inclusive"},
        {"empty_leaf", "full_dataset_search"},
    };
    j["stage1"] = {{"slope", s1_slope}, {"intercept", s1_icept}};
    j["leaf_models"] = nlohmann::json::array();
    for (size_t i = 0; i < leaves.size(); ++i) {
        nlohmann::json l = leaves[i];
        l["model_index"] = i;
        j["leaf_models"].push_back(l);
    }
    return j;
}

static nlohmann::json leaf(double slope, double icept, int64_t lo, int64_t hi) {
    return {{"slope", slope}, {"intercept", icept}, {"is_empty", false},
            {"min_error", lo}, {"max_error", hi}};
}

static nlohmann::json empty_leaf(double slope, double icept) {
    return {{"slope", slope}, {"intercept", icept}, {"is_empty", true},
            {"min_error", nullptr}, {"max_error", nullptr}};
}

// Exhaustively compare RMI lookup with std::lower_bound for keys around every
// data point plus extreme values.
static void check_all_lookups(const RMIContainer& rmi, const std::vector<int64_t>& data,
                              const std::string& label) {
    std::vector<int64_t> probes = {std::numeric_limits<int64_t>::min(),
                                   std::numeric_limits<int64_t>::max(), data.front() - 1,
                                   data.back() + 1, 0};
    for (int64_t k : data) {
        probes.push_back(k);
        probes.push_back(k - 1);
        probes.push_back(k + 1);
    }
    int bad = 0;
    for (int64_t k : probes) {
        if (rmi.lookup(data.data(), k) != ref_lower_bound(data, k)) ++bad;
    }
    CHECK(bad == 0, label << ": " << bad << " lookups disagree with std::lower_bound");
}

static void test_reference_fixture() {
    std::cout << "[test] reference fixture (models/rmi_parameters.json)\n";
    RMIContainer rmi;
    rmi.load_json("models/rmi_parameters.json");

    std::ifstream f("tests/reference_predictions.json");
    CHECK(f.is_open(), "cannot open tests/reference_predictions.json");
    if (!f.is_open()) return;
    nlohmann::json ref;
    f >> ref;

    std::vector<int64_t> keys = ref["keys"].get<std::vector<int64_t>>();
    rmi.check_dataset(keys.size());
    CHECK(rmi.num_leaf_models() == ref["num_leaf_models"].get<int64_t>(), "leaf count");

    for (const auto& e : ref["expected"]) {
        const int64_t key = e["key"].get<int64_t>();
        const SearchRange r = rmi.search_range(key);
        CHECK(r.leaf_index == e["leaf_index"].get<size_t>(), "leaf index for key " << key);
        CHECK(r.prediction == e["integer_prediction"].get<int64_t>(), "prediction for key " << key);
        CHECK(r.lower == e["search_range"][0].get<size_t>(), "lower for key " << key);
        CHECK(r.upper == e["search_range"][1].get<size_t>(), "upper for key " << key);
        CHECK(rmi.lookup(keys.data(), key) == e["actual_position"].get<size_t>(),
              "lookup position for key " << key);
    }
    check_all_lookups(rmi, keys, "fixture");
}

static void test_wrong_bounds_expand() {
    std::cout << "[test] expansion when window misses the target\n";
    std::vector<int64_t> data;
    for (int64_t i = 0; i < 1000; ++i) data.push_back(i * 3);
    const int64_t n = static_cast<int64_t>(data.size());

    // Single leaf that always predicts position 500 with a zero-width window:
    // every key except data[500] forces expansion left or right.
    RMIContainer rmi;
    rmi.load(make_model(n, 0.0, 0.0, {leaf(0.0, 500.0, 0, 0)}));
    check_all_lookups(rmi, data, "constant predictor");

    // Predictor that is wildly off in both directions.
    rmi.load(make_model(n, 0.0, 0.0, {leaf(-1.0, 2000.0, -3, 3)}));
    check_all_lookups(rmi, data, "inverted predictor");
}

static void test_empty_leaf_and_routing_clamp() {
    std::cout << "[test] empty leaves, routing clamp, prediction clamp\n";
    std::vector<int64_t> data = {-50, -10, 0, 7, 7, 7, 40, 41, 1000, 5000};
    const int64_t n = static_cast<int64_t>(data.size());

    // Stage 1 slope huge -> most keys clamp to the last leaf; middle leaf is empty.
    RMIContainer rmi;
    rmi.load(make_model(n, 1e12, -1e9,
                        {leaf(0.0, 0.0, 0, 3), empty_leaf(0.0, 0.0), leaf(0.0, 1e18, -9, 0)}));
    CHECK(rmi.num_empty_leaves() == 1, "empty leaf count");
    CHECK(rmi.route(std::numeric_limits<int64_t>::min()) == 0, "route clamps low");
    CHECK(rmi.route(std::numeric_limits<int64_t>::max()) == 2, "route clamps high");
    CHECK(rmi.predict(0, 2) == n - 1, "prediction clamps high");
    check_all_lookups(rmi, data, "clamp model");

    // Route every key into the empty leaf: must fall back to full-dataset search.
    rmi.load(make_model(n, 0.0, static_cast<double>(n) / 2.0,
                        {leaf(0.0, 0.0, 0, 0), empty_leaf(0.0, 0.0), leaf(0.0, 0.0, 0, 0)}));
    for (int64_t k : data) {
        const SearchRange r = rmi.search_range(k);
        CHECK(r.leaf_index == 1, "routes to empty leaf");
        CHECK(r.lower == 0 && r.upper == static_cast<size_t>(n - 1), "empty leaf full window");
    }
    check_all_lookups(rmi, data, "empty-leaf model");

    CHECK(rmi.tighten_empty_leaves(data.data(), data.size()) == 1, "tightens one empty leaf");
    CHECK(rmi.num_empty_leaves() == 0, "no empty leaves after tightening");
    for (int64_t k : data) {
        const SearchRange r = rmi.search_range(k);
        CHECK(r.upper - r.lower == 0, "tightened window is a single slot");
    }
    check_all_lookups(rmi, data, "empty-leaf model (tightened)");
}

static void test_tighten_many_empty_leaves() {
    std::cout << "[test] tighten_empty_leaves on skewed data\n";
    // Skewed keys + a linear router leave most leaves empty; misses fall into them.
    std::vector<int64_t> data;
    // 1900 dense keys, then 100 keys spread out to 1e9: the sparse tail spans many
    // leaves in key space but has fewer keys than leaves, so leaves are left empty.
    for (int64_t i = 0; i < 1900; ++i) data.push_back(i);
    for (int64_t i = 1; i <= 100; ++i) data.push_back(i * 10000000);
    const int64_t n = static_cast<int64_t>(data.size());
    const int64_t m = 200;
    const double slope = static_cast<double>(n) / static_cast<double>(data.back());

    // Train leaves exactly like Python: per-leaf least squares + error bounds.
    std::vector<std::vector<int64_t>> pos(m);
    RMIContainer probe;
    std::vector<nlohmann::json> leaves(m, empty_leaf(0.0, 0.0));
    probe.load(make_model(n, slope, 0.0, leaves));
    for (int64_t i = 0; i < n; ++i) pos[probe.route(data[i])].push_back(i);
    for (int64_t l = 0; l < m; ++l) {
        if (pos[l].empty()) continue;
        double mx = 0, my = 0;
        for (int64_t i : pos[l]) { mx += data[i]; my += i; }
        mx /= pos[l].size(); my /= pos[l].size();
        double num = 0, den = 0;
        for (int64_t i : pos[l]) { num += (data[i] - mx) * (i - my); den += (data[i] - mx) * (data[i] - mx); }
        double a = den == 0 ? 0.0 : num / den, b = my - a * mx;
        int64_t lo = n, hi = -n;
        for (int64_t i : pos[l]) {
            int64_t p = std::max<int64_t>(0, std::min<int64_t>(n - 1, (int64_t)std::floor(a * data[i] + b)));
            lo = std::min(lo, i - p); hi = std::max(hi, i - p);
        }
        leaves[l] = leaf(a, b, lo, hi);
    }
    RMIContainer rmi;
    rmi.load(make_model(n, slope, 0.0, leaves));
    const int64_t empties = rmi.num_empty_leaves();
    CHECK(empties > 0, "fixture should have empty leaves");
    check_all_lookups(rmi, data, "skewed (spec)");
    CHECK(static_cast<int64_t>(rmi.tighten_empty_leaves(data.data(), data.size())) == empties,
          "all empty leaves tightened");
    check_all_lookups(rmi, data, "skewed (tightened)");

    // Negative stage-1 slope: tightening must refuse (routing not monotone).
    RMIContainer neg;
    neg.load(make_model(n, -1.0, 0.0, {leaf(0.0, 0.0, 0, 0), empty_leaf(0.0, 0.0)}));
    CHECK(neg.tighten_empty_leaves(data.data(), data.size()) == 0, "negative slope not tightened");
}

static void test_duplicates_random() {
    std::cout << "[test] random data with duplicates, perfect-bounds model\n";
    std::mt19937_64 rng(7);
    std::vector<int64_t> data(5000);
    for (auto& x : data) x = static_cast<int64_t>(rng() % 20000) - 10000;
    std::sort(data.begin(), data.end());
    const int64_t n = static_cast<int64_t>(data.size());

    // One linear leaf; compute true error bounds the same way Python does.
    const double slope = static_cast<double>(n) / 20000.0;
    const double icept = 10000.0 * slope;
    int64_t lo = 0, hi = 0;
    for (int64_t i = 0; i < n; ++i) {
        int64_t p = static_cast<int64_t>(std::floor(slope * static_cast<double>(data[i]) + icept));
        p = std::max<int64_t>(0, std::min<int64_t>(p, n - 1));
        lo = std::min(lo, i - p);
        hi = std::max(hi, i - p);
    }
    RMIContainer rmi;
    rmi.load(make_model(n, 0.0, 0.0, {leaf(slope, icept, lo, hi)}));
    check_all_lookups(rmi, data, "duplicates");
    for (int64_t i = 0; i < n; ++i) {
        const SearchRange r = rmi.search_range(data[i]);
        if (!(r.lower <= static_cast<size_t>(i) && static_cast<size_t>(i) <= r.upper)) {
            CHECK(false, "trained key outside its window at position " << i);
            break;
        }
    }
}

static void test_rejects_bad_json() {
    std::cout << "[test] rejects malformed model files\n";
    auto expect_throw = [](nlohmann::json j, const char* what) {
        RMIContainer rmi;
        bool threw = false;
        try { rmi.load(j); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "should reject: " << what);
    };
    auto good = make_model(10, 0.0, 0.0, {leaf(0.0, 0.0, 0, 1)});
    auto j = good; j["format_version"] = 2;                expect_throw(j, "format_version");
    j = good; j["prediction_rules"]["routing"] = "round"; expect_throw(j, "prediction rules");
    j = good; j["num_leaf_models"] = 2;                    expect_throw(j, "leaf count mismatch");
    j = good; j["leaf_models"][0]["min_error"] = 5;        expect_throw(j, "min > max");
    j = good; j["leaf_models"][0]["is_empty"] = true;      expect_throw(j, "empty with bounds");
    j = good; j["num_keys"] = 0;                           expect_throw(j, "num_keys 0");

    RMIContainer rmi;
    rmi.load(good);
    bool threw = false;
    try { rmi.check_dataset(11); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "dataset size mismatch should throw");
}

static void test_dataset(const std::string& data_path, const std::string& model_path,
                         const std::vector<std::string>& query_paths) {
    std::cout << "[test] dataset " << data_path << " with " << model_path << "\n";
    std::vector<int64_t> data = load_binary_keys(data_path);
    RMIContainer rmi;
    rmi.load_json(model_path);
    rmi.check_dataset(data.size());

    // Every trained key must lie inside its predicted window (the error-bound guarantee).
    size_t outside = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        const SearchRange r = rmi.search_range(data[i]);
        // With duplicates, any occurrence counts; check the first occurrence.
        const size_t first = ref_lower_bound(data, data[i]);
        if (!(r.lower <= i && i <= r.upper) && !(r.lower <= first && first <= r.upper)) ++outside;
    }
    CHECK(outside == 0, outside << " trained keys fall outside their error window");

    size_t bad = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        if (rmi.lookup(data.data(), data[i]) != ref_lower_bound(data, data[i])) ++bad;
    }
    CHECK(bad == 0, bad << " dataset-key lookups wrong");

    for (const auto& qp : query_paths) {
        std::vector<int64_t> q = load_binary_keys(qp);
        size_t wrong = 0;
        for (int64_t k : q) {
            if (rmi.lookup(data.data(), k) != ref_lower_bound(data, k)) ++wrong;
        }
        CHECK(wrong == 0, qp << ": " << wrong << " / " << q.size() << " query lookups wrong");
        std::cout << "       " << qp << ": " << q.size() - wrong << "/" << q.size() << " correct\n";
    }

    RMIContainer tight = rmi;
    tight.tighten_empty_leaves(data.data(), data.size());
    for (const auto& qp : query_paths) {
        std::vector<int64_t> q = load_binary_keys(qp);
        size_t wrong = 0;
        for (int64_t k : q) {
            if (tight.lookup(data.data(), k) != ref_lower_bound(data, k)) ++wrong;
        }
        CHECK(wrong == 0, qp << ": " << wrong << " tightened lookups wrong");
    }
    size_t tbad = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        if (tight.lookup(data.data(), data[i]) != ref_lower_bound(data, data[i])) ++tbad;
    }
    CHECK(tbad == 0, tbad << " tightened dataset-key lookups wrong");
}

static int dump(const std::string& data_path, const std::string& model_path,
                const std::string& query_path, const std::string& out_path) {
    std::vector<int64_t> data = load_binary_keys(data_path);
    std::vector<int64_t> q = load_binary_keys(query_path);
    RMIContainer rmi;
    rmi.load_json(model_path);
    rmi.check_dataset(data.size());
    std::ofstream out(out_path);
    out << "key,leaf,prediction,lower,upper,lookup\n";
    for (int64_t k : q) {
        const SearchRange r = rmi.search_range(k);
        out << k << ',' << r.leaf_index << ',' << r.prediction << ',' << r.lower << ','
            << r.upper << ',' << rmi.lookup(data.data(), k) << '\n';
    }
    return 0;
}

int main(int argc, char* argv[]) {
    std::string data_path, model_path, out_path;
    std::vector<std::string> query_paths;
    bool do_dump = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--queries" && i + 1 < argc) query_paths.push_back(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--dump") do_dump = true;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    try {
        if (do_dump) {
            if (data_path.empty() || model_path.empty() || query_paths.size() != 1 || out_path.empty()) {
                std::cerr << "--dump needs --data, --model, one --queries and --out\n";
                return 2;
            }
            return dump(data_path, model_path, query_paths[0], out_path);
        }

        test_reference_fixture();
        test_wrong_bounds_expand();
        test_empty_leaf_and_routing_clamp();
        test_duplicates_random();
        test_tighten_many_empty_leaves();
        test_rejects_bad_json();
        if (!data_path.empty() && !model_path.empty()) {
            test_dataset(data_path, model_path, query_paths);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << ": " << g_checks - g_failures << "/"
              << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
