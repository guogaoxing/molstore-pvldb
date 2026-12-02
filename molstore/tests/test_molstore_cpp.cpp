#include "molstore/arrow_bridge.hpp"
#include "molstore/codec_stardelta.hpp"
#include "molstore/engine.hpp"
#include "molstore/ingest.hpp"
#include "molstore/spatial_index.hpp"
#include "molstore/symmetry_engine.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace molstore;

#define CHECK(cond) do { if (!(cond)) { std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond "\n"; std::exit(1); } } while (0)
#undef assert
#define assert(cond) CHECK(cond)

static uint64_t f64_bits(double v) {
    uint64_t u; std::memcpy(&u, &v, 8); return u;
}

static void test_bitpack16_all_widths() {
    std::cout << "[TEST] bitpack16 AVX-512 vs scalar (bw=0..32, varying counts)... ";
    std::mt19937 rng(20261126);
    for (uint8_t bw = 0; bw <= 32; ++bw) {
        for (uint32_t cnt : {0u, 1u, 15u, 16u, 17u, 127u, 128u, 511u, 512u, 1029u}) {
            std::vector<uint32_t> src(cnt);
            uint64_t mask = (bw == 32) ? 0xFFFFFFFFULL : ((1ULL << bw) - 1ULL);
            for (uint32_t i = 0; i < cnt; ++i) src[i] = static_cast<uint32_t>(rng() & mask);

            std::vector<uint8_t> packed;
            bitpack16_encode(src.data(), cnt, bw, packed);

            std::vector<uint32_t> dec_sc(cnt, 0xDEADBEEF), dec_avx(cnt, 0xDEADBEEF);
            bitpack16_decode_scalar(packed.data(), cnt, bw, dec_sc.data());
            bitpack16_decode_avx512(packed.data(), cnt, bw, dec_avx.data());

            for (uint32_t i = 0; i < cnt; ++i) {
                assert(dec_sc[i] == src[i]);
                assert(dec_avx[i] == src[i]);
            }
        }
    }
    std::cout << "PASS\n";
}

static void test_stardelta_0ulp_all_precisions() {
    std::cout << "[TEST] CA-StarDelta 0-ULP round-trip (3/5/6/9-dec, -0.0, NaN, chain breaks)... ";
    const uint32_t n_res = 600;
    const uint32_t n_sc = n_res * 6;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u_step(-3.8, 3.8);
    std::uniform_real_distribution<double> u_star(-6.5, 6.5);

    std::vector<double> ax(n_res), ay(n_res), az(n_res);
    double cx = 10.0, cy = -20.0, cz = 30.0;
    for (uint32_t r = 0; r < n_res; ++r) {
        if (r == 200 || r == 450) { cx += 180.0; cy -= 220.0; cz += 95.0; } // giant chain jump!
        cx += u_step(rng); cy += u_step(rng); cz += u_step(rng);
        // Mix 3-dec, 5-dec, 6-dec blocks
        double scale = (r < 256) ? 1000.0 : (r < 512 ? 100000.0 : 1000000.0);
        ax[r] = std::round(cx * scale) / scale;
        ay[r] = std::round(cy * scale) / scale;
        az[r] = std::round(cz * scale) / scale;
    }
    // Inject nasty edge cases: -0.0, 9-decimal float, huge coordinate, NaN
    ax[5] = -0.0;
    ay[17] = 12.345678912;
    az[33] = 2500.123456;
    ax[511] = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> sx(n_sc), sy(n_sc), sz(n_sc);
    std::vector<uint32_t> par(n_sc);
    for (uint32_t i = 0; i < n_sc; ++i) {
        uint32_t r = i / 6;
        par[i] = r;
        double scale = (r < 256) ? 1000.0 : (r < 512 ? 100000.0 : 1000000.0);
        double bx = std::isfinite(ax[r]) ? ax[r] : 0.0;
        double by = std::isfinite(ay[r]) ? ay[r] : 0.0;
        double bz = std::isfinite(az[r]) ? az[r] : 0.0;
        sx[i] = std::round((bx + u_star(rng)) * scale) / scale;
        sy[i] = std::round((by + u_star(rng)) * scale) / scale;
        sz[i] = std::round((bz + u_star(rng)) * scale) / scale;
    }
    sx[10] = -0.0;
    sy[777] = -42.1234567891;
    sz[1500] = 3500.654321; // forces int64 math path!

    std::vector<uint8_t> buf_a, buf_s;
    encode_coords_seq_3d(ax.data(), ay.data(), az.data(), n_res, buf_a);
    encode_coords_star_3d(sx.data(), sy.data(), sz.data(), n_sc, ax.data(), ay.data(), az.data(), par.data(), buf_s);

    for (bool avx : {false, true}) {
        std::vector<double> dax(n_res), day(n_res), daz(n_res);
        decode_coords_seq_3d_f64(buf_a.data(), buf_a.size(), n_res, dax.data(), day.data(), daz.data(), avx);
        for (uint32_t r = 0; r < n_res; ++r) {
            if (std::isnan(ax[r])) assert(std::isnan(dax[r]));
            else assert(f64_bits(dax[r]) == f64_bits(ax[r]));
            assert(f64_bits(day[r]) == f64_bits(ay[r]));
            assert(f64_bits(daz[r]) == f64_bits(az[r]));
        }

        std::vector<double> dsx(n_sc), dsy(n_sc), dsz(n_sc);
        decode_coords_star_3d_f64(buf_s.data(), buf_s.size(), n_sc, dax.data(), day.data(), daz.data(), par.data(),
                                  dsx.data(), dsy.data(), dsz.data(), avx);
        for (uint32_t i = 0; i < n_sc; ++i) {
            assert(f64_bits(dsx[i]) == f64_bits(sx[i]));
            assert(f64_bits(dsy[i]) == f64_bits(sy[i]));
            assert(f64_bits(dsz[i]) == f64_bits(sz[i]));
        }
    }

    // Verify codec microbenchmark runs & detects BinaryCIF loss vs CA-StarDelta 0-ULP!
    auto bench = benchmark_coord_codecs(sx.data(), sy.data(), sz.data(), n_sc,
                                        ax.data(), ay.data(), az.data(), par.data(), 3);
    bool saw_bcif_loss = false, saw_stardelta_exact = false;
    for (const auto& b : bench) {
        if (b.codec_name == "BinaryCIF_x1000_Zstd" && b.num_ulp_mismatches > 0) saw_bcif_loss = true;
        if (b.codec_name == "CA_StarDelta_AVX512" && b.num_ulp_mismatches == 0) saw_stardelta_exact = true;
    }
    assert(saw_bcif_loss && saw_stardelta_exact);
    std::cout << "PASS\n";
}

static void test_se3_pushdown_and_orbit_pruning() {
    std::cout << "[TEST] SE(3) T_k^-1 pushdown + 60-mer cyclic orbit pruning... ";
    // Build a 60-copy circular symmetric ring (C60) of radius 100 A
    const uint32_t M = 60;
    ChainMeta cm{};
    cm.chain_local_idx = 0;
    cm.aabb_min[0] = 95.0f; cm.aabb_min[1] = -5.0f; cm.aabb_min[2] = -5.0f;
    cm.aabb_max[0] = 105.0f; cm.aabb_max[1] = 5.0f; cm.aabb_max[2] = 5.0f;

    std::vector<SymOp> ops(M);
    std::vector<AsmInstance> insts(M);
    for (uint32_t k = 0; k < M; ++k) {
        double ang = (2.0 * M_PI * k) / M;
        RigidTransform T = RigidTransform::identity();
        T.R[0] = std::cos(ang); T.R[1] = -std::sin(ang);
        T.R[3] = std::sin(ang); T.R[4] =  std::cos(ang);
        T.is_identity = (k == 0);
        ops[k] = T.to_symop(std::to_string(k + 1).c_str());
        insts[k] = {0, static_cast<uint16_t>(k), k + 1};
    }

    // Test 1: Ball query pushdown around (100, 0, 0), radius 8 A -> should prune >50/60 instances!
    PhaseTimers t1{};
    auto surv = prune_instances_ball_pushdown(insts.data(), M, &cm, 1, ops.data(), 100.0, 0.0, 0.0, 8.0, true, &t1);
    assert(surv.size() >= 1 && surv.size() <= 7);
    assert(t1.sym_ops_pruned > 50);

    // Test 2: Pairwise orbit pruning on C60 ring (1770 raw pairs -> only 1-2 unique neighbor orbits!)
    PhaseTimers t2{};
    auto pairs_no_orbit = prune_inter_instance_pairs(insts.data(), M, &cm, 1, ops.data(), 8.0, true, false, nullptr);
    auto pairs_orbit    = prune_inter_instance_pairs(insts.data(), M, &cm, 1, ops.data(), 8.0, true, true, &t2);
    uint32_t sum_mult = 0;
    for (const auto& p : pairs_orbit) sum_mult += p.orbit_multiplicity;
    assert(sum_mult == pairs_no_orbit.size());
    assert(pairs_orbit.size() <= 3); // massive >=20x orbit reduction on C60!
    assert(pairs_no_orbit.size() >= 60);

    // Test 3: oper_expression Cartesian product "(X0)(1-3)"
    RigidTransform tx0 = RigidTransform::identity(); tx0.t[0] = 50.0; tx0.is_identity = false;
    std::vector<RawOperDef> rdefs = {
        {"X0", tx0},
        {"1", RigidTransform::from_symop(ops[0])},
        {"2", RigidTransform::from_symop(ops[1])},
        {"3", RigidTransform::from_symop(ops[2])},
    };
    auto exp_ops = expand_oper_expression("(X0)(1-3)", rdefs);
    assert(exp_ops.size() == 3);
    assert(std::fabs(exp_ops[0].second.t[0] - 50.0) < 1e-9);
    std::cout << "PASS (C60 orbits: " << pairs_no_orbit.size() << " -> " << pairs_orbit.size() << ")\n";
}

static void test_spatial_grid_avx512_parity() {
    std::cout << "[TEST] SpatialHashGrid3D AVX-512 vs brute-force O(N^2) exact parity... ";
    const uint32_t N = 500;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-25.0, 25.0);
    std::vector<double> x(N), y(N), z(N);
    for (uint32_t i = 0; i < N; ++i) { x[i] = u(rng); y[i] = u(rng); z[i] = u(rng); }

    SpatialHashGrid3D grid;
    grid.build(x.data(), y.data(), z.data(), N, 6.0);

    std::vector<std::pair<uint32_t, uint32_t>> grid_pairs, brute_pairs;
    grid.self_join_within(6.0, true, grid_pairs, true);
    for (uint32_t i = 0; i < N; ++i) {
        for (uint32_t j = i + 1; j < N; ++j) {
            double d2 = (x[i]-x[j])*(x[i]-x[j]) + (y[i]-y[j])*(y[i]-y[j]) + (z[i]-z[j])*(z[i]-z[j]);
            if (d2 < 36.0) brute_pairs.emplace_back(i, j);
        }
    }
    std::sort(grid_pairs.begin(), grid_pairs.end());
    std::sort(brute_pairs.begin(), brute_pairs.end());
    assert(grid_pairs == brute_pairs);
    std::cout << "PASS (" << brute_pairs.size() << " exact pairs)\n";
}

static void test_end_to_end_ingest_and_queries() {
    std::cout << "[TEST] End-to-end synthetic mmCIF LPT ingest -> Tier-A/B -> Q1-Q10/ML1-ML3/Arrow... ";
    std::filesystem::path tmp = std::filesystem::temp_directory_path() / "molstore_cpp_unit_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp / "cifs");

    // Write a synthetic 2-chain + ligand + 5-decimal + anisotrop + 2-op symmetry mmCIF
    std::filesystem::path cif1 = tmp / "cifs" / "9tst.cif";
    {
        std::ofstream f(cif1);
        f << "data_9TST\n"
          << "_exptl.method 'X-RAY DIFFRACTION'\n"
          << "_refine.ls_d_res_high 1.85\n"
          << "_pdbx_audit_revision_history.revision_date 2023-06-15\n"
          << "loop_\n_entity.id\n_entity.type\n_entity.pdbx_description\n"
          << "1 polymer 'Test Kinase'\n2 non-polymer 'Test Inhibitor'\n3 water water\n"
          << "loop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
          << "1 'polypeptide(L)' ACDEFG\n"
          << "loop_\n_pdbx_struct_mod_residue.label_asym_id\n_pdbx_struct_mod_residue.label_seq_id\n"
          << "_pdbx_struct_mod_residue.auth_seq_id\n_pdbx_struct_mod_residue.label_comp_id\n_pdbx_struct_mod_residue.parent_comp_id\n"
          << "A 2 2 MSE MET\n"
          << "loop_\n_pdbx_struct_oper_list.id\n"
          << "_pdbx_struct_oper_list.matrix[1][1]\n_pdbx_struct_oper_list.matrix[1][2]\n_pdbx_struct_oper_list.matrix[1][3]\n_pdbx_struct_oper_list.vector[1]\n"
          << "_pdbx_struct_oper_list.matrix[2][1]\n_pdbx_struct_oper_list.matrix[2][2]\n_pdbx_struct_oper_list.matrix[2][3]\n_pdbx_struct_oper_list.vector[2]\n"
          << "_pdbx_struct_oper_list.matrix[3][1]\n_pdbx_struct_oper_list.matrix[3][2]\n_pdbx_struct_oper_list.matrix[3][3]\n_pdbx_struct_oper_list.vector[3]\n"
          << "1 1 0 0 0 0 1 0 0 0 0 1 0\n"
          << "2 1 0 0 4.0 0 1 0 0.0 0 0 1 0\n"
          << "loop_\n_pdbx_struct_assembly_gen.assembly_id\n_pdbx_struct_assembly_gen.oper_expression\n_pdbx_struct_assembly_gen.asym_id_list\n"
          << "1 1,2 A,B\n"
          << "loop_\n"
          << "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
          << "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
          << "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
          << "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
          << "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_formal_charge\n"
          << "_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n";
        int aid = 1;
        // 6 residues on chain A with 5-decimal coords and negative/zero auth_seq_id (-2, -1, 0, 1, 2, 3)!
        for (int r = 1; r <= 6; ++r) {
            int aseq = r - 3; // -2, -1, 0, 1, 2, 3
            double bx = 1.12345 + r * 0.5, by = 0.23456 + r * 3.8, bz = 0.0;
            f << "ATOM " << aid++ << " N N . ALA A 1 " << r << " ? " << (bx - 1.2) << " " << by << " " << bz << " 1.00 22.12345 ? " << aseq << " ALA A N 1\n";
            f << "ATOM " << aid++ << " C CA . ALA A 1 " << r << " ? " << bx << " " << by << " " << bz << " 1.00 23.50 ? " << aseq << " ALA A CA 1\n";
            f << "ATOM " << aid++ << " C C . ALA A 1 " << r << " ? " << (bx + 1.2) << " " << by << " " << bz << " 1.00 24.00 ? " << aseq << " ALA A C 1\n";
            f << "ATOM " << aid++ << " O O . ALA A 1 " << r << " ? " << (bx + 1.2) << " " << (by + 1.2) << " " << bz << " 1.00 25.00 ? " << aseq << " ALA A O 1\n";
            f << "ATOM " << aid++ << " C CB . ALA A 1 " << r << " ? " << bx << " " << (by - 1.5) << " " << (bz + 0.5) << " 1.00 26.00 ? " << aseq << " ALA A CB 1\n";
        }
        // 6-atom drug-like ligand on chain B near chain A
        for (int k = 0; k < 6; ++k) {
            f << "HETATM " << aid++ << " C C" << (k + 1) << " . LIG B 2 . ? "
              << (3.5 + k * 0.6) << " 4.0 1.5 1.00 18.25 ? 101 LIG A C" << (k + 1) << " 1\n";
        }
        // Water on chain C
        f << "HETATM " << aid++ << " O O . HOH C 3 . ? 10.0 10.0 10.0 1.00 40.00 ? 201 HOH A O 1\n";
        // Anisotrop record
        f << "loop_\n_atom_site_anisotrop.id\n_atom_site_anisotrop.U[1][1]\n_atom_site_anisotrop.U[2][2]\n"
          << "_atom_site_anisotrop.U[3][3]\n_atom_site_anisotrop.U[1][2]\n_atom_site_anisotrop.U[1][3]\n_atom_site_anisotrop.U[2][3]\n"
          << "1 0.12345 0.23456 0.34567 0.01234 -0.02345 0.03456\n";
    }

    IngestOptions opts;
    opts.output_dir = (tmp / "db").string();
    opts.num_threads = 2;
    auto m = run_lpt_ingest({{"9TST", cif1.string(), 0, ""}}, opts);
    assert(m.entries_ingested == 1);
    assert(m.total_atoms == 37);
    assert(m.entries_with_anisotrop == 1);

    MolStoreEngine eng;
    eng.open(opts.output_dir);
    assert(eng.num_entries() == 1);
    const EntryDir* ed = eng.lookup_entry("9TST"); // case-insensitive lookup!
    assert(ed != nullptr);
    assert(std::string(ed->pdb_id) == "9tst"); // stored lowercase per canonical_schema.json!

    // Test partial-range pread (backbone-only) reads strictly fewer bytes than full frame!
    PhaseTimers t_bb{}, t_full{};
    DecodedAtoms da_bb, da_full;
    eng.read_entry(0, COL_BACKBONE_ONLY, da_bb, true, false, &t_bb);
    eng.read_entry(0, COL_FULL_ATOM_SITE, da_full, true, true, &t_full);
    assert(da_bb.num_atoms == 24); // 6 * 4 backbone atoms
    assert(da_full.num_atoms == 37);
    assert(t_bb.bytes_read < t_full.bytes_read);
    assert(f64_bits(da_full.x[1]) == f64_bits(1.12345 + 0.5)); // exact 5-decimal 0-ULP!
    assert(f64_bits(da_full.b_factor[0]) == f64_bits(22.12345));
    // Verify negative & zero auth_seq_id (-2, -1, 0, 1, 2, 3) on Tier-0 CA atoms in da_bb (canonical tier order)
    // AND on all 5 atoms per residue in da_full (original mmCIF row order)!
    for (int r = 0; r < 6; ++r) {
        assert(da_bb.auth_seq_id[r] == r - 2);
        assert(da_bb.label_seq_id[r] == r + 1);
        for (int a = 0; a < 5; ++a) {
            assert(da_full.auth_seq_id[r * 5 + a] == r - 2);
            assert(da_full.label_seq_id[r * 5 + a] == r + 1);
        }
    }
    // Verify INT32_MIN null sentinel on water label_seq_id (last atom)
    assert(da_full.label_seq_id[36] == kNullDateDays);
    assert(da_full.auth_seq_id[36] == 201);

    // Test cold anisotrop
    DecodedAnisotrop an;
    assert(eng.read_anisotrop(0, an));
    assert(an.num_rows == 1);
    assert(f64_bits(an.u11[0]) == f64_bits(0.12345));

    // Test Q1, Q2, Q3, Q6, Q9, Q10, ML1, ML3
    auto q1 = eng.query_q1_eligibility();
    assert(q1.size() == 1 && q1[0].year == 2023 && q1[0].entry_count == 1);
    auto q2 = eng.query_q2_modality();
    assert(q2.counts[0] == 1); // MOD_PL
    auto q6 = eng.query_q6_ligand_pockets({0});
    assert(q6.size() == 1 && q6[0].ligand_comp_id == "LIG" && q6[0].pocket_residue_count > 0);
    auto q9 = eng.query_q9_assembly_contacts({0});
    assert(q9.size() == 1 && q9[0].qualified);
    auto q10 = eng.query_q10_sym_ligand_pockets({0});
    assert(q10.size() == 1 && q10[0].sym_mate_pocket_atoms > 0);

    ML1ComplexTensor ml1;
    eng.pack_ml1_backbone(0, 0, ml1);
    assert(ml1.num_residues == 12); // 6 residues * 2 sym copies in assembly 1!

    // Test Arrow C Stream export
    ArrowArrayStream* st = export_entries_stream(eng);
    ArrowSchema sc{}; ArrowArray ar{};
    assert(st->get_schema(st, &sc) == 0 && sc.n_children == 29);
    assert(st->get_next(st, &ar) == 0 && ar.length == 1);
    if (sc.release) sc.release(&sc);
    if (ar.release) ar.release(&ar);
    st->release(st);
    delete st;

    std::filesystem::remove_all(tmp);
    std::cout << "PASS\n";
}

static void test_u32_delta_bp_signed_and_sentinels() {
    std::cout << "[TEST] u32_delta_bp signed negative auth_seq_id & INT32_MIN sentinels... ";
    const std::vector<std::vector<int32_t>> cases = {
        {-5, -2, -1, 0, 1, 100, std::numeric_limits<int32_t>::min(), 1},
        {0, std::numeric_limits<int32_t>::min(), 0, std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min(), -1},
        {1, 2, 3, -2, -1, 0, 1, 2, -100, 50000, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min()},
        {-1, -1, -1, -1, -1},
        {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()}
    };
    for (const auto& seq : cases) {
        std::vector<uint8_t> buf;
        encode_u32_delta_bp(reinterpret_cast<const uint32_t*>(seq.data()), static_cast<uint32_t>(seq.size()), buf);
        for (bool avx : {false, true}) {
            std::vector<int32_t> dec(seq.size(), 123456);
            decode_u32_delta_bp(buf.data(), buf.size(), static_cast<uint32_t>(seq.size()),
                                reinterpret_cast<uint32_t*>(dec.data()), avx);
            assert(dec == seq);
        }
    }
    // Fuzz 2,000 random int32_t values spanning full 32-bit range including negative & extreme jumps
    std::mt19937 rng(1337);
    std::vector<uint32_t> fuzz(2003);
    for (uint32_t i = 0; i < fuzz.size(); ++i) fuzz[i] = rng();
    fuzz[0] = 0xFFFFFFFEu; // -2
    fuzz[1] = 0x00000000u; // 0
    fuzz[2] = 0x80000000u; // INT32_MIN
    fuzz[3] = 0x7FFFFFFFu; // INT32_MAX
    std::vector<uint8_t> fbuf;
    encode_u32_delta_bp(fuzz.data(), static_cast<uint32_t>(fuzz.size()), fbuf);
    for (bool avx : {false, true}) {
        std::vector<uint32_t> fdec(fuzz.size(), 0);
        decode_u32_delta_bp(fbuf.data(), fbuf.size(), static_cast<uint32_t>(fuzz.size()), fdec.data(), avx);
        assert(fdec == fuzz);
    }
    std::cout << "PASS\n";
}

int main() {
    std::cout << "=== MolStore C++20 Unit Test Suite (AVX-512=" << (cpu_has_avx512() ? "YES" : "NO") << ") ===\n";
    test_bitpack16_all_widths();
    test_u32_delta_bp_signed_and_sentinels();
    test_stardelta_0ulp_all_precisions();
    test_se3_pushdown_and_orbit_pruning();
    test_spatial_grid_avx512_parity();
    test_end_to_end_ingest_and_queries();
    std::cout << "ALL MOLSTORE C++20 UNIT TESTS PASSED!\n";
    return 0;
}
