// Unified M2.1 (GDN blk.0 + PLE blk.1) & M2.2 (QSA blk.3 + blk.39 + blk.40) Single-Layer Gate Runner
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const fs::path self_dir = (argc > 0 && argv[0] != nullptr)
                                  ? fs::absolute(fs::path(argv[0])).parent_path()
                                  : fs::current_path();
    const fs::path gdn_bin = self_dir / "test_single_layer_gdn";
    const fs::path qsa_bin = self_dir / "test_single_layer_qsa";

    std::cout << "=== Excalibur Unified M2 Single-Layer Parity Suite (M2.1 GDN+PLE & M2.2 QSA) ===\n";
    const int rc_gdn = std::system(("\"" + gdn_bin.string() + "\"").c_str());
    if (rc_gdn != 0) {
        std::cerr << "[FAIL] test_single_layer_gdn exited with status " << rc_gdn << "\n";
        return 1;
    }
    const int rc_qsa = std::system(("\"" + qsa_bin.string() + "\"").c_str());
    if (rc_qsa != 0) {
        std::cerr << "[FAIL] test_single_layer_qsa exited with status " << rc_qsa << "\n";
        return 1;
    }
    std::cout << "=== ALL M2.1 & M2.2 SINGLE-LAYER PARITY GATES PASSED ===\n";
    return 0;
}
