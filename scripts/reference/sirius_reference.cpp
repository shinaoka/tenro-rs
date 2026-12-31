// Reference component and H/S timing driver linked to SIRIUS at commit 035af6f.
//
// In record-writing modes (all, components, scf-step) it writes the component
// records of the tenro-reference v1 format: projectors, Q(G), q, D, on-site
// terms, energy terms, V_loc and potentials, and optionally one complete SCF
// step (stage 2 gate), rejecting GGA functionals as documented in
// docs/reference-format.md.
//
// In timing mode (--mode=time-hs) it accepts LDA or GGA/PBE pseudopotential
// JSON inputs (including the size-M 128-atom si-paw-pbe case from
// scripts/write-large-h-case-inputs.py), initializes the density, effective
// potential and k-point Hamiltonian outside the timed loop, and times one
// block application of H, of S, and of H and S together through
// sirius::Hamiltonian_k<double>::apply_h_s (following SIRIUS commit 035af6f,
// src/hamiltonian/hamiltonian.hpp and src/hamiltonian/diagonalize.cpp,
// BSD-3-Clause).  The driver is single rank, one k group, single node.

#include "access.hpp"
#include <sirius.hpp>
#include "core/json.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "hamiltonian/hamiltonian.hpp"
#include <cfenv>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace sirius;
namespace fs = std::filesystem;

namespace {

struct Options
{
    std::string input;
    std::string output;
    std::string mode{"all"};
    std::string calculation{"unknown"};
    std::string command;
    std::string machine;
    std::map<std::string, std::string> datasets;
    int max_iter{50};
    double density_tol{1e-8};
    double energy_tol{1e-10};
    double iter_tol{1e-10};
    double step_tol{1e-12};
    int warmup{2};
    int iters{10};
    int kpoint{0};
};

[[noreturn]] void
usage_error(std::string const& msg)
{
    throw std::runtime_error(msg);
}

int
parse_int(std::string const& text, std::string const& key)
{
    size_t pos = 0;
    int value = 0;
    try {
        value = std::stoi(text, &pos);
    } catch (std::exception const&) {
        usage_error("--" + key + " expects an integer, got: " + text);
    }
    if (pos != text.size()) {
        usage_error("--" + key + " expects an integer, got: " + text);
    }
    return value;
}

Options
parse_options(int argc, char** argv)
{
    Options opt;
    auto take_value = [&](int& i, std::string const& arg, std::string const& key) -> std::string {
        auto pos = arg.find('=');
        if (pos != std::string::npos) {
            return arg.substr(pos + 1);
        }
        if (i + 1 >= argc) {
            usage_error("missing value for --" + key);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0) {
            usage_error("unexpected argument: " + arg);
        }
        auto eq = arg.find('=');
        std::string key = arg.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
        if (key == "input") {
            opt.input = take_value(i, arg, key);
        } else if (key == "output") {
            opt.output = take_value(i, arg, key);
        } else if (key == "mode") {
            opt.mode = take_value(i, arg, key);
        } else if (key == "calculation") {
            opt.calculation = take_value(i, arg, key);
        } else if (key == "command") {
            opt.command = take_value(i, arg, key);
        } else if (key == "machine") {
            opt.machine = take_value(i, arg, key);
        } else if (key == "dataset") {
            std::string value = take_value(i, arg, key);
            auto pos = value.find('=');
            if (pos == std::string::npos || pos == 0 || pos + 1 >= value.size()) {
                usage_error("--dataset expects ID=SHA256");
            }
            opt.datasets[value.substr(0, pos)] = value.substr(pos + 1);
        } else if (key == "max-iter") {
            opt.max_iter = std::stoi(take_value(i, arg, key));
        } else if (key == "density-tol") {
            opt.density_tol = std::stod(take_value(i, arg, key));
        } else if (key == "energy-tol") {
            opt.energy_tol = std::stod(take_value(i, arg, key));
        } else if (key == "iter-tol") {
            opt.iter_tol = std::stod(take_value(i, arg, key));
        } else if (key == "step-tol") {
            opt.step_tol = std::stod(take_value(i, arg, key));
        } else if (key == "warmup") {
            opt.warmup = parse_int(take_value(i, arg, key), key);
        } else if (key == "iters") {
            opt.iters = parse_int(take_value(i, arg, key), key);
        } else if (key == "kpoint") {
            opt.kpoint = parse_int(take_value(i, arg, key), key);
        } else {
            usage_error("unknown option: --" + key);
        }
    }
    if (opt.mode != "all" && opt.mode != "components" && opt.mode != "scf-step" && opt.mode != "time-hs") {
        usage_error("--mode must be all, components, scf-step or time-hs");
    }
    if (opt.mode == "time-hs") {
        if (opt.input.empty()) {
            usage_error("--input is required");
        }
        if (opt.warmup < 0) {
            usage_error("--warmup must be non-negative");
        }
        if (opt.iters < 1) {
            usage_error("--iters must be positive");
        }
        if (opt.kpoint < 0) {
            usage_error("--kpoint must be non-negative");
        }
    } else {
        if (opt.input.empty() || opt.output.empty()) {
            usage_error("--input and --output are required");
        }
        if (opt.max_iter < 1) {
            usage_error("--max-iter must be positive");
        }
    }
    return opt;
}

std::string
host_name()
{
    char buf[256]{};
    if (::gethostname(buf, sizeof(buf)) != 0) {
        return "unknown";
    }
    return buf;
}

std::string
sanitize(std::string value)
{
    for (char& c : value) {
        if (c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return value;
}

class RecordWriter
{
  public:
    explicit RecordWriter(std::string const& path)
        : os_(path)
    {
        if (!os_) {
            throw std::runtime_error("cannot open output file " + path);
        }
        os_.exceptions(std::ios::failbit | std::ios::badbit);
        os_ << "tenro-reference 1\n";
    }

    void
    close()
    {
        os_.flush();
        os_.close();
    }

    void
    begin(std::string const& kind)
    {
        os_ << "record " << kind << "\n";
    }

    void
    end()
    {
        os_ << "end\n";
    }

    void
    meta(std::string const& key, std::string const& value)
    {
        os_ << "meta " << key << " " << sanitize(value) << "\n";
    }

    void
    integer(std::string const& key, long long value)
    {
        os_ << "int " << key << " " << value << "\n";
    }

    void
    scalar(std::string const& key, double value)
    {
        os_ << "float " << key << " " << format_double(value) << "\n";
    }

    void
    array_f64(std::string const& name, std::vector<size_t> const& dims, std::vector<double> const& data)
    {
        check_size(name, dims, data.size());
        write_header(name, "f64", dims);
        size_t per_line = 4;
        for (size_t i = 0; i < data.size(); i++) {
            os_ << format_double(data[i]) << (i + 1 == data.size() || (i + 1) % per_line == 0 ? '\n' : ' ');
        }
        if (data.empty() || data.size() % per_line != 0) {
            os_ << "\n";
        }
    }

    void
    array_i64(std::string const& name, std::vector<size_t> const& dims, std::vector<long long> const& data)
    {
        check_size(name, dims, data.size());
        write_header(name, "i64", dims);
        size_t per_line = 8;
        for (size_t i = 0; i < data.size(); i++) {
            os_ << data[i] << (i + 1 == data.size() || (i + 1) % per_line == 0 ? '\n' : ' ');
        }
        if (data.empty() || data.size() % per_line != 0) {
            os_ << "\n";
        }
    }

    void
    array_c128(std::string const& name, std::vector<size_t> const& dims,
               std::vector<std::complex<double>> const& data)
    {
        check_size(name, dims, data.size());
        write_header(name, "c128", dims);
        size_t per_line = 2;
        for (size_t i = 0; i < data.size(); i++) {
            os_ << format_double(data[i].real()) << ' ' << format_double(data[i].imag())
                << (i + 1 == data.size() || (i + 1) % per_line == 0 ? '\n' : ' ');
        }
        if (data.empty() || data.size() % per_line != 0) {
            os_ << "\n";
        }
    }

  private:
    static std::string
    format_double(double value)
    {
        if (value == 0.0) {
            value = 0.0; // avoid -0
        }
        std::ostringstream out;
        out << std::scientific << std::setprecision(17) << value;
        return out.str();
    }

    void
    write_header(std::string const& name, char const* dtype, std::vector<size_t> const& dims)
    {
        os_ << "array " << name << " " << dtype << " " << dims.size();
        for (size_t d : dims) {
            os_ << " " << d;
        }
        os_ << "\n";
    }

    static void
    check_size(std::string const& name, std::vector<size_t> const& dims, size_t count)
    {
        size_t product = 1;
        for (size_t d : dims) {
            product *= d;
        }
        if (product != count) {
            throw std::runtime_error("internal array size mismatch for " + name);
        }
    }

    std::ofstream os_;
};

nlohmann::json
preprocess_input(std::string const& path)
{
    auto json = read_json_from_file(path);
    if (json.contains("unit_cell") && json["unit_cell"].contains("atom_files")) {
        auto dir = fs::path(path).parent_path();
        for (auto& item : json["unit_cell"]["atom_files"].items()) {
            fs::path p = item.value().get<std::string>();
            if (p.is_relative()) {
                item.value() = (dir / p).lexically_normal().string();
            }
        }
    }
    return json;
}

std::string
join_strings(std::vector<std::string> const& values)
{
    std::string result;
    for (size_t i = 0; i < values.size(); i++) {
        if (i) {
            result += ",";
        }
        result += values[i];
    }
    return result;
}

struct Geometry
{
    size_t num_atoms{0};
    size_t num_types{0};
    size_t num_spins{0};
    size_t num_mag_dims{0};
    size_t num_mag_comp{0};
    size_t total_matrix{0};
    size_t total_packed{0};
    std::vector<long long> atom_type;
    std::vector<double> atom_positions;
    std::vector<long long> atom_basis_size;
    std::vector<long long> atom_matrix_offset;
    std::vector<long long> atom_packed_offset;
    std::vector<long long> atom_type_nbf;
    std::vector<long long> atom_type_nrad;
};

Geometry
build_geometry(Simulation_context const& ctx)
{
    Geometry g;
    auto const& uc = ctx.unit_cell();
    g.num_atoms = uc.num_atoms();
    g.num_types = uc.num_atom_types();
    g.num_spins = ctx.num_spins();
    g.num_mag_dims = ctx.num_mag_dims();
    g.num_mag_comp = ctx.num_mag_comp();
    g.atom_type.resize(g.num_atoms);
    g.atom_positions.resize(3 * g.num_atoms);
    g.atom_basis_size.resize(g.num_atoms);
    g.atom_matrix_offset.assign(g.num_atoms + 1, 0);
    g.atom_packed_offset.assign(g.num_atoms + 1, 0);
    g.atom_type_nbf.resize(g.num_types);
    g.atom_type_nrad.resize(g.num_types);
    for (size_t iat = 0; iat < g.num_types; iat++) {
        auto const& type = uc.atom_type(static_cast<int>(iat));
        g.atom_type_nbf[iat] = type.mt_basis_size();
        g.atom_type_nrad[iat] = type.mt_radial_basis_size();
    }
    for (size_t ia = 0; ia < g.num_atoms; ia++) {
        auto const& atom = uc.atom(static_cast<int>(ia));
        g.atom_type[ia] = atom.type_id();
        auto pos = atom.position();
        g.atom_positions[3 * ia + 0] = pos[0];
        g.atom_positions[3 * ia + 1] = pos[1];
        g.atom_positions[3 * ia + 2] = pos[2];
        int nbf = atom.mt_basis_size();
        g.atom_basis_size[ia] = nbf;
        g.atom_matrix_offset[ia + 1] = g.atom_matrix_offset[ia] + nbf * nbf;
        g.atom_packed_offset[ia + 1] = g.atom_packed_offset[ia] + nbf * (nbf + 1) / 2;
    }
    g.total_matrix = static_cast<size_t>(g.atom_matrix_offset.back());
    g.total_packed = static_cast<size_t>(g.atom_packed_offset.back());
    return g;
}

void
write_common_meta(RecordWriter& w, Options const& opt, Simulation_context const& ctx)
{
    w.meta("program", "SIRIUS");
    w.meta("version", sirius::git_hash());
    w.meta("release", std::to_string(sirius::major_version()) + "." + std::to_string(sirius::minor_version()) + "." +
                              std::to_string(sirius::revision()));
    w.meta("driver", "tenro-sirius-reference 1");
    w.meta("command", opt.command.empty() ? "unknown" : opt.command);
    w.meta("machine", opt.machine.empty() ? host_name() : opt.machine);
    w.meta("input", opt.input);
    w.meta("calculation", opt.calculation);
    w.meta("units", "bohr, hartree, radians");
    w.meta("spin_convention",
           "SIRIUS density/potential components: [charge] for unpolarized, [charge,magnetization_z] for collinear; "
           "occupation matrices are packed with idx=j*(j+1)/2+i for i<=j and components [charge] or [charge,mag_z]");
    w.meta("xc_functionals", join_strings(ctx.cfg().parameters().xc_functionals()));
    w.meta("reference_scope",
           "SIRIUS component values and one complete SCF step; on-site GGA is not stored as a reference and "
           "the complete D of PAW is compared for LDA only");
    for (auto const& item : opt.datasets) {
        w.meta("dataset." + item.first, item.second);
    }
}

void
write_common_input(RecordWriter& w, Simulation_context const& ctx, Geometry const& g)
{
    auto const& uc = ctx.unit_cell();
    auto const& cfg = ctx.cfg();
    auto const& par = cfg.parameters();
    w.integer("num_atoms", static_cast<long long>(g.num_atoms));
    w.integer("num_atom_types", static_cast<long long>(g.num_types));
    w.integer("num_spins", static_cast<long long>(g.num_spins));
    w.integer("num_mag_dims", static_cast<long long>(g.num_mag_dims));
    w.integer("num_mag_comp", static_cast<long long>(g.num_mag_comp));
    w.integer("num_bands", ctx.num_bands());
    w.integer("use_symmetry", ctx.use_symmetry() ? 1 : 0);
    w.integer("use_ibz", par.use_ibz() ? 1 : 0);
    w.scalar("pw_cutoff", ctx.pw_cutoff());
    w.scalar("gk_cutoff", ctx.gk_cutoff());
    w.scalar("aw_cutoff", ctx.aw_cutoff());
    w.scalar("smearing_width", ctx.smearing_width());
    w.scalar("pseudo_grid_cutoff", cfg.settings().pseudo_grid_cutoff());
    w.scalar("omega", uc.omega());
    w.scalar("density_tol", par.density_tol());
    w.scalar("energy_tol", par.energy_tol());
    w.integer("num_dft_iter", par.num_dft_iter());
    w.meta("iterative_solver_type", cfg.iterative_solver().type());
    w.integer("iterative_solver_num_steps", cfg.iterative_solver().num_steps());
    w.scalar("iterative_solver_energy_tolerance", cfg.iterative_solver().energy_tolerance());
    w.scalar("iterative_solver_min_tolerance", cfg.iterative_solver().min_tolerance());
    w.meta("mixer_type", cfg.mixer().type());
    w.scalar("mixer_beta", cfg.mixer().beta());
    w.integer("mixer_max_history", cfg.mixer().max_history());

    auto lv = uc.lattice_vectors();
    std::vector<double> lv_flat(9);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            lv_flat[3 * i + j] = lv(i, j);
        }
    }
    w.array_f64("lattice_vectors", {3, 3}, lv_flat);

    auto kgrid = par.ngridk();
    auto kshift = par.shiftk();
    w.array_i64("kgrid", {3}, {kgrid[0], kgrid[1], kgrid[2]});
    w.array_i64("kshift", {3}, {kshift[0], kshift[1], kshift[2]});
    w.array_i64("fft_grid", {3},
                {ctx.spfft<double>().dim_x(), ctx.spfft<double>().dim_y(), ctx.spfft<double>().dim_z()});
    w.array_i64("fft_coarse_grid", {3},
                {ctx.spfft_coarse<double>().dim_x(), ctx.spfft_coarse<double>().dim_y(),
                 ctx.spfft_coarse<double>().dim_z()});

    w.array_i64("atom_type_of_atom", {g.num_atoms}, g.atom_type);
    w.array_f64("atom_positions_fractional", {g.num_atoms, 3}, g.atom_positions);
    w.array_i64("atom_basis_size", {g.num_atoms}, g.atom_basis_size);
    w.array_i64("atom_matrix_offset", {g.num_atoms + 1}, g.atom_matrix_offset);
    w.array_i64("atom_packed_offset", {g.num_atoms + 1}, g.atom_packed_offset);
    w.array_i64("atom_type_nbf", {g.num_types}, g.atom_type_nbf);
    w.array_i64("atom_type_nrad", {g.num_types}, g.atom_type_nrad);

    for (size_t iat = 0; iat < g.num_types; iat++) {
        auto const& type = uc.atom_type(static_cast<int>(iat));
        std::string prefix = "atom_type." + std::to_string(iat);
        w.meta(prefix + ".label", type.label());
        w.meta(prefix + ".element", type.symbol());
        w.meta(prefix + ".file", type.file_name());
        w.integer(prefix + ".paw", type.is_paw() ? 1 : 0);
        w.integer(prefix + ".augment", type.augment() ? 1 : 0);
        w.integer(prefix + ".spin_orbit", type.spin_orbit_coupling() ? 1 : 0);
        w.integer(prefix + ".num_mt_points", type.num_mt_points());
        w.scalar(prefix + ".mt_radius", type.mt_radius());
        w.scalar(prefix + ".z_valence", static_cast<double>(type.zn()));
        int nbf = type.mt_basis_size();
        std::vector<long long> ls(nbf), ms(nbf), rfs(nbf);
        for (int xi = 0; xi < nbf; xi++) {
            auto const& d = type.indexb(xi);
            ls[xi] = d.am.l();
            ms[xi] = d.m;
            rfs[xi] = d.idxrf.get();
        }
        w.array_i64(prefix + "_indexb_l", {static_cast<size_t>(nbf)}, ls);
        w.array_i64(prefix + "_indexb_m", {static_cast<size_t>(nbf)}, ms);
        w.array_i64(prefix + "_indexb_idxrf", {static_cast<size_t>(nbf)}, rfs);
    }

}

void
write_kpoints_and_gvec(RecordWriter& w, Simulation_context const& ctx, K_point_set const& kset)
{
    int nk = kset.num_kpoints();
    std::vector<double> kp(3 * nk), kw(nk);
    for (int ik = 0; ik < nk; ik++) {
        auto kpv = kset.get<double>(ik)->vk();
        for (int x = 0; x < 3; x++) {
            kp[3 * ik + x] = kpv[x];
        }
        kw[ik] = kset.get<double>(ik)->weight();
    }
    w.integer("num_kpoints", nk);
    w.array_f64("kpoints_fractional", {static_cast<size_t>(nk), 3}, kp);
    w.array_f64("kpoint_weights", {static_cast<size_t>(nk)}, kw);

    auto const& gvec = ctx.gvec();
    int ng = gvec.num_gvec();
    std::vector<long long> miller(3 * ng);
    std::vector<double> cart(3 * ng);
    for (int ig = 0; ig < ng; ig++) {
        auto G = gvec.gvec(gvec_index_t::global(ig));
        auto Gc = gvec.gvec_cart(gvec_index_t::global(ig));
        for (int x = 0; x < 3; x++) {
            miller[3 * ig + x] = G[x];
            cart[3 * ig + x] = Gc[x];
        }
    }
    w.integer("num_gvec", ng);
    w.array_i64("gvec_miller", {static_cast<size_t>(ng), 3}, miller);
    w.array_f64("gvec_cartesian", {static_cast<size_t>(ng), 3}, cart);
}

std::vector<std::complex<double>>
density_g(Simulation_context const& ctx, Density const& density)
{
    int ng = ctx.gvec().num_gvec();
    size_t ncomp = ctx.num_mag_comp();
    std::vector<std::complex<double>> out(static_cast<size_t>(ng) * ncomp);
    for (size_t c = 0; c < ncomp; c++) {
        auto const& f = density.component(static_cast<int>(c)).rg();
        for (int ig = 0; ig < ng; ig++) {
            out[c * ng + ig] = f.f_pw_local(ig);
        }
    }
    return out;
}

std::vector<double>
packed_occupations(Simulation_context const& ctx, Density const& density, Geometry const& g)
{
    size_t ncomp = ctx.num_mag_comp();
    std::vector<double> out(g.total_packed * ncomp, 0.0);
    for (size_t ia = 0; ia < g.num_atoms; ia++) {
        auto dm = density.density_matrix_aux(atom_index_t::global(static_cast<int>(ia)));
        size_t off = static_cast<size_t>(g.atom_packed_offset[ia]);
        for (size_t p = 0; p < dm.size(0); p++) {
            for (size_t c = 0; c < ncomp; c++) {
                out[(off + p) * ncomp + c] = dm(p, c);
            }
        }
    }
    return out;
}

int
paw_index(Unit_cell const& uc, int ia)
{
    for (int i = 0; i < uc.num_paw_atoms(); i++) {
        if (uc.paw_atom_index(paw_atom_index_t::global(i)) == ia) {
            return i;
        }
    }
    return -1;
}

void
extract_d(Simulation_context const& ctx, Potential const& potential, D_operator<double> const& d_op, Geometry const& g,
          std::vector<double>& d_complete, std::vector<double>& d_onsite, std::vector<double>& d_augmentation)
{
    size_t ncomp = ctx.num_mag_comp();
    size_t nspins = ctx.num_spins();
    d_complete.assign(g.total_matrix * nspins, 0.0);
    d_onsite.assign(g.total_matrix * ncomp, 0.0);
    d_augmentation.assign(g.total_matrix * ncomp, 0.0);
    auto const& uc = ctx.unit_cell();
    for (size_t ia = 0; ia < g.num_atoms; ia++) {
        int nbf = static_cast<int>(g.atom_basis_size[ia]);
        size_t off = static_cast<size_t>(g.atom_matrix_offset[ia]);
        int ipaw = paw_index(uc, static_cast<int>(ia));
        for (int xi1 = 0; xi1 < nbf; xi1++) {
            for (int xi2 = 0; xi2 < nbf; xi2++) {
                size_t elem = off + static_cast<size_t>(xi1 * nbf + xi2);
                for (size_t s = 0; s < nspins; s++) {
                    d_complete[elem * nspins + s] =
                            d_op.value<double>(xi1, xi2, static_cast<int>(s), static_cast<int>(ia));
                }
                for (size_t c = 0; c < ncomp; c++) {
                    double total = potential.d_mtrx_[ia](xi1, xi2, static_cast<int>(c));
                    double onsite = ipaw >= 0 ? potential.d_mtrx_paw_[ipaw](xi1, xi2, static_cast<int>(c)) : 0.0;
                    d_onsite[elem * ncomp + c] = onsite;
                    d_augmentation[elem * ncomp + c] = total - onsite;
                }
            }
        }
    }
}

std::vector<double>
d_ion_type(Atom_type const& type)
{
    int nr = type.num_beta_radial_functions();
    std::vector<double> out(static_cast<size_t>(nr * nr), 0.0);
    auto const& d = type.d_mtrx_ion();
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nr; j++) {
            out[static_cast<size_t>(i * nr + j)] = d(i, j);
        }
    }
    return out;
}

std::vector<double>
q_matrix(Simulation_context const& ctx, int iat)
{
    auto const& type = ctx.unit_cell().atom_type(iat);
    int nbf = type.mt_basis_size();
    std::vector<double> out(static_cast<size_t>(nbf * nbf), 0.0);
    if (!type.augment()) {
        return out;
    }
    auto const& op = ctx.augmentation_op(iat);
    for (int xi1 = 0; xi1 < nbf; xi1++) {
        for (int xi2 = 0; xi2 < nbf; xi2++) {
            out[static_cast<size_t>(xi1 * nbf + xi2)] = op.q_mtrx(xi1, xi2);
        }
    }
    return out;
}

void
write_q_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
               K_point_set const& kset)
{
    w.begin("augmentation-q");
    write_common_meta(w, opt, ctx);
    w.meta("q_note", "Q(G) includes 1/omega; q_mtrx is the augmentation integral Q(0)=omega*Q(G=0); pair order i<=j packed j*(j+1)/2+i");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);
    int ng = ctx.gvec().num_gvec();
    for (size_t iat = 0; iat < g.num_types; iat++) {
        auto const& type = ctx.unit_cell().atom_type(static_cast<int>(iat));
        int nbf = type.mt_basis_size();
        int nqlm = nbf * (nbf + 1) / 2;
        std::string prefix = "aug_type_" + std::to_string(iat);
        w.integer("aug_type_" + std::to_string(iat) + "_nbf", nbf);
        w.integer("aug_type_" + std::to_string(iat) + "_nqlm", nqlm);
        std::vector<long long> pi(nqlm), pj(nqlm);
        for (int xi2 = 0; xi2 < nbf; xi2++) {
            for (int xi1 = 0; xi1 <= xi2; xi1++) {
                int idx = xi2 * (xi2 + 1) / 2 + xi1;
                pi[idx] = xi1;
                pj[idx] = xi2;
            }
        }
        w.array_i64(prefix + "_pair_i", {static_cast<size_t>(nqlm)}, pi);
        w.array_i64(prefix + "_pair_j", {static_cast<size_t>(nqlm)}, pj);
        w.array_f64(prefix + "_q_mtrx", {static_cast<size_t>(nbf), static_cast<size_t>(nbf)}, q_matrix(ctx, static_cast<int>(iat)));
        std::vector<std::complex<double>> qpw(static_cast<size_t>(nqlm) * ng, {0.0, 0.0});
        if (type.augment()) {
            auto const& op = ctx.augmentation_op(static_cast<int>(iat));
            for (int idx = 0; idx < nqlm; idx++) {
                for (int ig = 0; ig < ng; ig++) {
                    qpw[static_cast<size_t>(idx) * ng + ig] =
                            {op.q_pw(idx, 2 * ig), op.q_pw(idx, 2 * ig + 1)};
                }
            }
        }
        w.array_c128(prefix + "_q_pw", {static_cast<size_t>(nqlm), static_cast<size_t>(ng)}, qpw);
    }
    w.end();
}

void
write_vloc_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
                  K_point_set const& kset)
{
    w.begin("vloc");
    write_common_meta(w, opt, ctx);
    w.meta("vloc_note",
           "vloc_zero is the radial bracket V_loc(0) without 4*pi/omega; vloc_value_nonzero are SIRIUS radial "
           "spline values at nonzero q knots (q=i/(nq-1)*qmax, i=1..nq-1), without 4*pi/omega; the integral is "
           "cut at pseudo_grid_cutoff (vloc_last_index/vloc_last_r give the last radial point used)");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);
    double qcut = ctx.cfg().settings().pseudo_grid_cutoff();
    auto const* vloc = ctx.ri().vloc_.get();
    if (!vloc) {
        throw std::runtime_error("SIRIUS vloc radial integrals are not initialized");
    }
    int nq = vloc->nq();
    double qmax = vloc->qmax();
    for (size_t iat = 0; iat < g.num_types; iat++) {
        auto const& type = ctx.unit_cell().atom_type(static_cast<int>(iat));
        std::string prefix = "vloc_type_" + std::to_string(iat);
        int npoints = type.num_mt_points();
        int np = npoints;
        int np1 = type.radial_grid().index_of(qcut);
        if (np1 != -1) {
            np = np1;
        }
        if (np < 2) {
            throw std::runtime_error("radial grid too short for V_loc");
        }
        int last = np - 1;
        w.integer(prefix + "_last_index", last);
        w.scalar(prefix + "_last_r", type.radial_grid(last));
        w.integer(prefix + "_nq", nq);
        w.scalar(prefix + "_qmax", qmax);
        std::vector<double> r(np), vr(np);
        auto const& rp = type.local_potential();
        for (int ir = 0; ir < np; ir++) {
            r[ir] = type.radial_grid(ir);
            vr[ir] = rp[ir];
        }
        w.array_f64(prefix + "_r", {static_cast<size_t>(np)}, r);
        w.array_f64(prefix + "_vr", {static_cast<size_t>(np)}, vr);
        // Extract the transform values stored in SIRIUS' radial-integral
        // spline: values_(iat)(0) is SIRIUS' special V_loc(0) bracket and
        // values_(iat)(iq) for iq>0 is the stored short-range integral at the
        // SIRIUS q knot.  The regular transform at a nonzero knot is the book
        // formula values/q - z_valence*exp(-q^2/4)/q^2.  No integration loop
        // is repeated; the radial extent metadata above still uses SIRIUS'
        // cutoff index selection to describe the input grid.
        auto const& vloc_values = vloc->values_(static_cast<int>(iat));
        double zn = static_cast<double>(type.zn());
        w.scalar(prefix + "_zero", vloc_values(0));
        std::vector<double> qs, vals;
        qs.reserve(nq - 1);
        vals.reserve(nq - 1);
        for (int iq = 1; iq < nq; iq++) {
            double q = vloc->grid_q_[iq];
            double integral = vloc_values(iq);
            qs.push_back(q);
            vals.push_back(integral / q - zn * std::exp(-q * q / 4.0) / (q * q));
        }
        w.array_f64(prefix + "_q_nonzero", {qs.size()}, qs);
        w.array_f64(prefix + "_value_nonzero", {vals.size()}, vals);
    }
    w.end();
}

void
write_potential_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
                       K_point_set const& kset, Density& density, Potential& potential)
{
    w.begin("potential");
    write_common_meta(w, opt, ctx);
    w.meta("potential_note",
           "arrays are on the dense FFT grid with shape [nx,ny,nz] in row-major order index=(x*ny+y)*nz+z; valence/core densities are per spin "
           "(up,dn); v_eff_up=v_eff_charge+v_eff_mag_z, v_eff_dn=v_eff_charge-v_eff_mag_z; V_eff=V_loc+V_H+V_xc");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);

    auto& fft = ctx.spfft<double>();
    size_t npts = fft.dim_x() * fft.dim_y() * fft.dim_z();
    size_t nx = fft.dim_x(), ny = fft.dim_y(), nz = fft.dim_z();

    // Make the real-space arrays consistent with the Fourier coefficients.
    for (int c = 0; c < ctx.num_mag_dims() + 1; c++) {
        density.component(c).rg().fft_transform(1);
    }
    density.rho_pseudo_core().fft_transform(1);
    for (int c = 0; c < ctx.num_mag_dims() + 1; c++) {
        potential.component(c).rg().fft_transform(1);
    }
    potential.local_potential().fft_transform(1);
    potential.hartree_potential().rg().fft_transform(1);
    // xc_potential_ and xc_energy_density_ have valid real-space values but
    // unpopulated Fourier buffers; do not transform them from G space.

    std::vector<double> rho(npts), mag(npts, 0.0), core(npts);
    for (size_t ir = 0; ir < npts; ir++) {
        rho[ir] = density.rho().rg().value(static_cast<int>(ir));
        if (ctx.num_mag_dims() > 0) {
            mag[ir] = density.mag(0).rg().value(static_cast<int>(ir));
        }
        core[ir] = density.rho_pseudo_core().value(static_cast<int>(ir));
    }
    std::vector<double> up(npts), dn(npts), cup(npts), cdn(npts), rho_tot(npts);
    for (size_t ir = 0; ir < npts; ir++) {
        up[ir] = 0.5 * (rho[ir] + mag[ir]);
        dn[ir] = 0.5 * (rho[ir] - mag[ir]);
        cup[ir] = 0.5 * core[ir];
        cdn[ir] = 0.5 * core[ir];
        rho_tot[ir] = rho[ir] + core[ir];
    }
    std::vector<double> vloc(npts), vha(npts), vxc(npts), bxc(npts, 0.0), veff(npts), veff_mag(npts, 0.0);
    std::vector<double> veff_up(npts), veff_dn(npts), exc(npts);
    for (size_t ir = 0; ir < npts; ir++) {
        vloc[ir] = potential.local_potential().value(static_cast<int>(ir));
        vha[ir] = potential.hartree_potential().rg().value(static_cast<int>(ir));
        vxc[ir] = potential.xc_potential().rg().value(static_cast<int>(ir));
        if (ctx.num_mag_dims() > 0) {
            bxc[ir] = potential.effective_magnetic_field(0).rg().value(static_cast<int>(ir));
        }
        veff[ir] = potential.effective_potential().rg().value(static_cast<int>(ir));
        if (ctx.num_mag_dims() > 0) {
            veff_mag[ir] = potential.effective_magnetic_field(0).rg().value(static_cast<int>(ir));
        }
        veff_up[ir] = veff[ir] + veff_mag[ir];
        veff_dn[ir] = veff[ir] - veff_mag[ir];
        exc[ir] = potential.xc_energy_density().rg().value(static_cast<int>(ir));
    }
    auto row_major = [&](std::vector<double> const& src) {
        std::vector<double> out(npts);
        for (size_t iz = 0; iz < nz; iz++) {
            for (size_t iy = 0; iy < ny; iy++) {
                for (size_t ix = 0; ix < nx; ix++) {
                    size_t sirius_index = ix + nx * (iy + ny * iz);
                    size_t row_major_index = (ix * ny + iy) * nz + iz;
                    out[row_major_index] = src[sirius_index];
                }
            }
        }
        return out;
    };
    std::vector<size_t> dims{nx, ny, nz};
    auto write_grid = [&](std::string const& name, std::vector<double> const& values) {
        w.array_f64(name, dims, row_major(values));
    };
    write_grid("density_valence_charge", rho);
    write_grid("density_valence_mag_z", mag);
    write_grid("density_valence_up", up);
    write_grid("density_valence_dn", dn);
    write_grid("density_core_total", core);
    write_grid("density_core_up", cup);
    write_grid("density_core_dn", cdn);
    write_grid("rho_xc_total", rho_tot);
    write_grid("v_local", vloc);
    write_grid("v_hartree", vha);
    write_grid("v_xc_charge", vxc);
    write_grid("b_xc_z", bxc);
    write_grid("v_eff_charge", veff);
    write_grid("v_eff_mag_z", veff_mag);
    write_grid("v_eff_up", veff_up);
    write_grid("v_eff_dn", veff_dn);
    write_grid("xc_energy_density", exc);
    w.end();
}

void
write_projectors_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
                        K_point_set const& kset)
{
    w.begin("projectors");
    write_common_meta(w, opt, ctx);
    w.meta("projector_note",
           "<G+k|beta> includes the atom phase e^{-i(G+k).R_a}; rows are G+k vectors, columns are beta functions "
           "ordered by atom (atom_basis_size) and atom_type indexb arrays");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);
    int total_beta = 0;
    for (auto nbf : g.atom_basis_size) {
        total_beta += static_cast<int>(nbf);
    }
    w.integer("num_beta_total", total_beta);
    int nk = kset.num_kpoints();
    for (int ik = 0; ik < nk; ik++) {
        auto* kp = kset.get<double>(ik);
        auto const& gkvec = kp->gkvec();
        int ngk = kp->num_gkvec();
        int ngkloc = kp->num_gkvec_loc();
        if (ngk != ngkloc) {
            throw std::runtime_error("projector driver requires a single MPI rank");
        }
        std::string prefix = "projector_" + std::to_string(ik);
        w.integer(prefix + "_num_gkvec", ngk);
        std::vector<long long> miller(3 * ngk);
        std::vector<double> cart(3 * ngk);
        for (int ig = 0; ig < ngk; ig++) {
            auto G = gkvec.gvec(gvec_index_t::global(ig));
            auto Gc = gkvec.gkvec_cart(gvec_index_t::global(ig));
            for (int x = 0; x < 3; x++) {
                miller[3 * ig + x] = G[x];
                cart[3 * ig + x] = Gc[x];
            }
        }
        w.array_i64(prefix + "_gkvec_miller", {static_cast<size_t>(ngk), 3}, miller);
        w.array_f64(prefix + "_gkvec_cartesian", {static_cast<size_t>(ngk), 3}, cart);

        std::vector<std::complex<double>> values(static_cast<size_t>(ngk) * total_beta, {0.0, 0.0});
        if (total_beta > 0) {
            auto& bp = kp->beta_projectors();
            auto gen = bp.make_generator();
            auto coeffs = gen.prepare();
            for (int ichunk = 0; ichunk < gen.num_chunks(); ichunk++) {
                gen.generate(coeffs, ichunk);
                int offset = coeffs.beta_chunk_->offset_;
                int nb = coeffs.beta_chunk_->num_beta_;
                for (int ig = 0; ig < ngk; ig++) {
                    for (int ib = 0; ib < nb; ib++) {
                        values[static_cast<size_t>(ig) * total_beta + (offset + ib)] =
                                coeffs.pw_coeffs_a_(ig, ib);
                    }
                }
            }
        }
        w.array_c128(prefix + "_values",
                     {static_cast<size_t>(ngk), static_cast<size_t>(total_beta)}, values);
    }
    w.end();
}

void
write_onsite_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
                    K_point_set const& kset, Density const& density, Potential const& potential,
                    std::vector<double> const& occupation, std::vector<double> const& d_onsite)
{
    w.begin("onsite");
    write_common_meta(w, opt, ctx);
    w.meta("onsite_note",
           "occupation_input is the packed SIRIUS density_matrix_aux (components charge and magnetization_z); "
           "d_onsite is the PAW on-site part of D alone (SIRIUS d_mtrx_paw_) in the same charge/magnetization "
           "component convention; paw_core_xc_energy is the XC energy of the frozen core outside the augmentation "
           "radius included in paw_xc_energy");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);
    auto const& uc = ctx.unit_cell();
    int npaw = uc.num_paw_atoms();
    w.integer("num_paw_atoms", npaw);
    std::vector<long long> paw_atoms(npaw);
    for (int i = 0; i < npaw; i++) {
        paw_atoms[i] = uc.paw_atom_index(paw_atom_index_t::global(i)).get();
    }
    w.array_i64("paw_atom_index", {static_cast<size_t>(npaw)}, paw_atoms);
    w.array_f64("occupation_input", {g.total_packed, g.num_mag_comp}, occupation);
    w.array_f64("d_onsite", {g.total_matrix, g.num_mag_comp}, d_onsite);

    double paw_total = potential.PAW_total_energy(density);
    double paw_hartree = potential.paw_hartree_total_energy_;
    double paw_xc = potential.PAW_xc_total_energy(density);
    double paw_one = potential.PAW_one_elec_energy(density);
    // Frozen-core XC term included in SIRIUS' PAW_xc_total_energy: the same
    // expression as SIRIUS potential/paw_potential.cpp (commit 035af6f),
    // evaluated through SIRIUS' Spheric_function::inner rather than a copied
    // radial integration loop.
    double paw_core_xc = 0.0;
    if (npaw > 0 && potential.paw_ae_exc_ && potential.paw_ps_exc_) {
        double inv_y00 = 1.0 / y00;
        for (int i = 0; i < npaw; i++) {
            int ia = uc.paw_atom_index(paw_atom_index_t::global(i)).get();
            auto const& type = uc.atom(ia).type();
            auto const& ps_core = type.ps_core_charge_density();
            auto const& ae_core = type.paw_ae_core_charge_density();
            if (ps_core.empty() || ae_core.empty()) {
                continue;
            }
            Spheric_function<function_domain_t::spectral, double> core_ae(1, type.radial_grid());
            Spheric_function<function_domain_t::spectral, double> core_ps(1, type.radial_grid());
            core_ae.zero();
            core_ps.zero();
            for (int ir = 0; ir < type.num_mt_points(); ir++) {
                core_ae(0, ir) = inv_y00 * ae_core[ir];
                core_ps(0, ir) = inv_y00 * ps_core[ir];
            }
            paw_core_xc += sirius::inner((*potential.paw_ae_exc_)[ia], core_ae) -
                           sirius::inner((*potential.paw_ps_exc_)[ia], core_ps);
        }
    }
    w.scalar("paw_total_energy", paw_total);
    w.scalar("paw_hartree_energy", paw_hartree);
    w.scalar("paw_xc_energy", paw_xc);
    w.scalar("paw_core_xc_energy", paw_core_xc);
    w.scalar("paw_one_electron_energy", paw_one);
    w.end();
}

void
write_d_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
               K_point_set const& kset, Density const& density, std::vector<double> const& occupation,
               std::vector<double> const& d_complete, std::vector<double> const& d_onsite,
               std::vector<double> const& d_augmentation)
{
    w.begin("d-operator");
    write_common_meta(w, opt, ctx);
    w.meta("d_note",
           "d_complete is the full SIRIUS D_operator (ionic + augmentation integral + PAW on-site, spin combined); "
           "d_augmentation is potential d_mtrx minus the PAW on-site part (the augmentation integral <V|Q>); "
           "d_onsite is d_mtrx_paw alone; q is the augmentation integral Q(0)");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);
    w.array_c128("density_input", {g.num_mag_comp, static_cast<size_t>(ctx.gvec().num_gvec())},
                 density_g(ctx, density));
    w.array_f64("occupation_input", {g.total_packed, g.num_mag_comp}, occupation);
    w.array_f64("d_complete", {g.total_matrix, g.num_spins}, d_complete);
    w.array_f64("d_onsite", {g.total_matrix, g.num_mag_comp}, d_onsite);
    w.array_f64("d_augmentation", {g.total_matrix, g.num_mag_comp}, d_augmentation);
    for (size_t iat = 0; iat < g.num_types; iat++) {
        auto const& type = ctx.unit_cell().atom_type(static_cast<int>(iat));
        int nr = type.num_beta_radial_functions();
        w.array_f64("d_ion_type_" + std::to_string(iat) + "_matrix",
                    {static_cast<size_t>(nr), static_cast<size_t>(nr)}, d_ion_type(type));
        int nbf = type.mt_basis_size();
        w.array_f64("q_type_" + std::to_string(iat) + "_matrix",
                    {static_cast<size_t>(nbf), static_cast<size_t>(nbf)}, q_matrix(ctx, static_cast<int>(iat)));
    }
    w.end();
}

void
write_energy_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
                    K_point_set const& kset, Density const& density, Potential const& potential,
                    std::vector<double> const& occupation, double scf_correction, double kin_smooth_pw)
{
    w.begin("energy-terms");
    write_common_meta(w, opt, ctx);
    w.meta("energy_note",
           "vha is SIRIUS energy_vha = integral(rho*V_H) = 2*E_H; kin is SIRIUS energy_dict['kin'] (contains the "
           "nonlocal ionic part); kin_smooth_pw is 0.5*sum f*|G+k|^2*|c|^2 from the wavefunction coefficients; "
           "the wavefunction coefficients and eigenvalues/occupations are stored for replay");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);

    auto dict = sirius::energy_dict(ctx, kset, density, potential, scf_correction);
    auto const& e = dict["energy"];
    w.scalar("total", e["total"].get<double>());
    w.scalar("free", e["free"].get<double>());
    w.scalar("vha", e["vha"].get<double>());
    w.scalar("e_hartree", 0.5 * e["vha"].get<double>());
    w.scalar("vxc", e["vxc"].get<double>());
    w.scalar("exc", e["exc"].get<double>());
    w.scalar("bxc", e["bxc"].get<double>());
    w.scalar("veff", e["veff"].get<double>());
    w.scalar("eval_sum", e["eval_sum"].get<double>());
    w.scalar("kin", e["kin"].get<double>());
    w.scalar("kin_smooth_pw", kin_smooth_pw);
    w.scalar("ewald", e["ewald"].get<double>());
    w.scalar("vloc", e["vloc"].get<double>());
    w.scalar("scf_correction", e["scf_correction"].get<double>());
    w.scalar("entropy_sum", e["entropy_sum"].get<double>());
    w.scalar("efermi", dict["efermi"].get<double>());
    w.scalar("band_gap", dict["band_gap"].get<double>());
    w.scalar("PAW_total_energy", potential.PAW_total_energy(density));
    w.scalar("PAW_one_elec", potential.PAW_one_elec_energy(density));
    w.array_c128("density_input", {g.num_mag_comp, static_cast<size_t>(ctx.gvec().num_gvec())},
                 density_g(ctx, density));
    w.array_f64("occupation_input", {g.total_packed, g.num_mag_comp}, occupation);

    int nk = kset.num_kpoints();
    int nb = ctx.num_bands();
    int ns = ctx.num_spins();
    std::vector<double> eig(static_cast<size_t>(nk) * ns * nb), occ(static_cast<size_t>(nk) * ns * nb);
    for (int ik = 0; ik < nk; ik++) {
        auto* kp = kset.get<double>(ik);
        for (int s = 0; s < ns; s++) {
            for (int j = 0; j < nb; j++) {
                size_t idx = (static_cast<size_t>(ik) * ns + s) * nb + j;
                eig[idx] = kp->band_energy(j, s);
                occ[idx] = kp->band_occupancy(j, s);
            }
        }
    }
    w.array_f64("band_energies", {static_cast<size_t>(nk), static_cast<size_t>(ns), static_cast<size_t>(nb)}, eig);
    w.array_f64("band_occupancies", {static_cast<size_t>(nk), static_cast<size_t>(ns), static_cast<size_t>(nb)},
                occ);

    for (int ik = 0; ik < nk; ik++) {
        auto* kp = kset.get<double>(ik);
        auto const& gkvec = kp->gkvec();
        int ngk = kp->num_gkvec();
        if (ngk != kp->num_gkvec_loc()) {
            throw std::runtime_error("energy driver requires a single MPI rank");
        }
        std::string prefix = "wf_" + std::to_string(ik);
        std::vector<long long> miller(3 * ngk);
        std::vector<double> cart(3 * ngk);
        for (int ig = 0; ig < ngk; ig++) {
            auto G = gkvec.gvec(gvec_index_t::global(ig));
            auto Gc = gkvec.gkvec_cart(gvec_index_t::global(ig));
            for (int x = 0; x < 3; x++) {
                miller[3 * ig + x] = G[x];
                cart[3 * ig + x] = Gc[x];
            }
        }
        w.array_i64(prefix + "_gkvec_miller", {static_cast<size_t>(ngk), 3}, miller);
        w.array_f64(prefix + "_gkvec_cartesian", {static_cast<size_t>(ngk), 3}, cart);
        auto const& wf = kp->spinor_wave_functions();
        std::vector<std::complex<double>> coeffs(static_cast<size_t>(ngk) * ns * nb, {0.0, 0.0});
        for (int ig = 0; ig < ngk; ig++) {
            for (int s = 0; s < ns; s++) {
                for (int j = 0; j < nb; j++) {
                    size_t idx = (static_cast<size_t>(ig) * ns + s) * nb + j;
                    coeffs[idx] = wf.pw_coeffs(ig, wf::spin_index(s), wf::band_index(j));
                }
            }
        }
        w.array_c128(prefix + "_coeffs",
                     {static_cast<size_t>(ngk), static_cast<size_t>(ns), static_cast<size_t>(nb)}, coeffs);
    }
    w.end();
}

void
write_scf_step_record(RecordWriter& w, Options const& opt, Simulation_context const& ctx, Geometry const& g,
                      K_point_set const& kset, std::vector<std::complex<double>> const& input_density_g,
                      std::vector<std::complex<double>> const& output_density_g,
                      std::vector<double> const& occ_input, std::vector<double> const& occ_output,
                      std::vector<double> const& d_complete, std::vector<double> const& d_onsite,
                      std::vector<double> const& d_augmentation, double step_tol, double scf_correction,
                      long long scf_iterations)
{
    w.begin("scf-step");
    write_common_meta(w, opt, ctx);
    w.meta("step_note",
           "one complete SIRIUS SCF step: input density and packed occupation matrices of the same iteration, "
           "settings, complete D and its augmentation/on-site parts, eigenvalues and occupations, and the output "
           "density and occupation matrices generated from the resulting wavefunctions before mixing");
    write_common_input(w, ctx, g);
    write_kpoints_and_gvec(w, ctx, kset);
    w.scalar("step_iter_solver_tolerance", step_tol);
    w.scalar("scf_correction", scf_correction);
    w.integer("scf_iterations", scf_iterations);
    w.array_c128("density_input", {g.num_mag_comp, static_cast<size_t>(ctx.gvec().num_gvec())},
                 input_density_g);
    w.array_c128("density_output", {g.num_mag_comp, static_cast<size_t>(ctx.gvec().num_gvec())},
                 output_density_g);
    w.array_f64("occupation_input", {g.total_packed, g.num_mag_comp}, occ_input);
    w.array_f64("occupation_output", {g.total_packed, g.num_mag_comp}, occ_output);
    w.array_f64("d_complete", {g.total_matrix, g.num_spins}, d_complete);
    w.array_f64("d_onsite", {g.total_matrix, g.num_mag_comp}, d_onsite);
    w.array_f64("d_augmentation", {g.total_matrix, g.num_mag_comp}, d_augmentation);
    for (size_t iat = 0; iat < g.num_types; iat++) {
        auto const& type = ctx.unit_cell().atom_type(static_cast<int>(iat));
        int nbf = type.mt_basis_size();
        w.array_f64("q_type_" + std::to_string(iat) + "_matrix",
                    {static_cast<size_t>(nbf), static_cast<size_t>(nbf)}, q_matrix(ctx, static_cast<int>(iat)));
    }
    int nk = kset.num_kpoints();
    int nb = ctx.num_bands();
    int ns = ctx.num_spins();
    std::vector<double> eig(static_cast<size_t>(nk) * ns * nb), occ(static_cast<size_t>(nk) * ns * nb);
    for (int ik = 0; ik < nk; ik++) {
        auto* kp = kset.get<double>(ik);
        for (int s = 0; s < ns; s++) {
            for (int j = 0; j < nb; j++) {
                size_t idx = (static_cast<size_t>(ik) * ns + s) * nb + j;
                eig[idx] = kp->band_energy(j, s);
                occ[idx] = kp->band_occupancy(j, s);
            }
        }
    }
    w.array_f64("band_energies", {static_cast<size_t>(nk), static_cast<size_t>(ns), static_cast<size_t>(nb)}, eig);
    w.array_f64("band_occupancies", {static_cast<size_t>(nk), static_cast<size_t>(ns), static_cast<size_t>(nb)},
                occ);
    w.scalar("efermi", kset.energy_fermi());
    w.array_f64("energy_fermi", {2}, {kset.energy_fermi_fixed_mag(0), kset.energy_fermi_fixed_mag(1)});
    w.end();
}

struct TimingStats
{
    double median_ms{0.0};
    double min_ms{0.0};
    double max_ms{0.0};
};

TimingStats
summarize_ms(std::vector<double> samples)
{
    if (samples.empty()) {
        throw std::runtime_error("no timing samples collected");
    }
    std::sort(samples.begin(), samples.end());
    TimingStats st;
    st.min_ms = samples.front();
    st.max_ms = samples.back();
    size_t n = samples.size();
    if (n % 2 == 0) {
        st.median_ms = 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    } else {
        st.median_ms = samples[n / 2];
    }
    return st;
}

template <typename F>
void
time_hs_block(Simulation_context const& ctx, Hamiltonian_k<double> const& Hk, wf::band_range br,
              wf::Wave_functions<double> const& phi, wf::Wave_functions<double>& hphi,
              wf::Wave_functions<double>& sphi, int warmup, int iters,
              std::vector<double>& h_ms, std::vector<double>& s_ms, std::vector<double>& hs_ms)
{
    bool nc_mag = (ctx.num_mag_dims() == 3);
    int num_spinors = (ctx.num_mag_dims() == 1) ? 2 : 1;

    auto apply_h = [&]() {
        for (int ispn_step = 0; ispn_step < num_spinors; ispn_step++) {
            auto sr = nc_mag ? wf::spin_range(0, 2) : wf::spin_range(ispn_step);
            Hk.template apply_h_s<F>(sr, br, phi, &hphi, nullptr);
        }
    };
    auto apply_s = [&]() {
        for (int ispn_step = 0; ispn_step < num_spinors; ispn_step++) {
            auto sr = nc_mag ? wf::spin_range(0, 2) : wf::spin_range(ispn_step);
            Hk.template apply_h_s<F>(sr, br, phi, nullptr, &sphi);
        }
    };
    auto apply_hs = [&]() {
        for (int ispn_step = 0; ispn_step < num_spinors; ispn_step++) {
            auto sr = nc_mag ? wf::spin_range(0, 2) : wf::spin_range(ispn_step);
            Hk.template apply_h_s<F>(sr, br, phi, &hphi, &sphi);
        }
    };

    for (int i = 0; i < warmup; i++) {
        apply_h();
        apply_s();
        apply_hs();
    }

    h_ms.clear();
    s_ms.clear();
    hs_ms.clear();
    h_ms.reserve(static_cast<size_t>(iters));
    s_ms.reserve(static_cast<size_t>(iters));
    hs_ms.reserve(static_cast<size_t>(iters));

    for (int i = 0; i < iters; i++) {
        auto t0 = std::chrono::steady_clock::now();
        apply_h();
        auto t1 = std::chrono::steady_clock::now();
        h_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        auto t2 = std::chrono::steady_clock::now();
        apply_s();
        auto t3 = std::chrono::steady_clock::now();
        s_ms.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());

        auto t4 = std::chrono::steady_clock::now();
        apply_hs();
        auto t5 = std::chrono::steady_clock::now();
        hs_ms.push_back(std::chrono::duration<double, std::milli>(t5 - t4).count());
    }
}

void
run_time_hs(Options const& opt, Simulation_context& ctx)
{
    if (ctx.full_potential()) {
        throw std::runtime_error("time-hs mode requires a pseudopotential calculation");
    }
    if (ctx.comm().size() != 1 || ctx.comm_k().size() != 1 || ctx.comm_band().size() != 1) {
        throw std::runtime_error("time-hs mode requires one MPI rank and one k group");
    }

    auto const& par = ctx.cfg().parameters();
    bool reduce_kp = ctx.use_symmetry() && par.use_ibz();
    K_point_set kset(ctx, par.ngridk(), par.shiftk(), reduce_kp);
    if (opt.kpoint >= kset.num_kpoints()) {
        throw std::runtime_error("kpoint index out of range");
    }
    auto* kp = kset.get<double>(opt.kpoint);
    int ngk = kp->num_gkvec();
    if (ngk != kp->num_gkvec_loc()) {
        throw std::runtime_error("time-hs mode requires a single MPI rank");
    }
    int nb = ctx.num_bands();
    if (nb < 1) {
        throw std::runtime_error("time-hs mode requires at least one band");
    }

    // Build initial density, effective potential (including GGA/PBE XC and PAW
    // on-site/augmentation D) and k-point Hamiltonian outside the timed loop.
    Density density(ctx);
    density.initial_density();
    Potential potential(ctx);
    potential.generate(density, ctx.use_symmetry(), true);
    Hamiltonian0<double> H0(potential);
    auto Hk = H0(*kp);

    auto num_md = wf::num_mag_dims(ctx.num_mag_dims() == 3 ? 3 : 0);
    wf::Wave_functions<double> phi(kp->gkvec_sptr(), num_md, wf::num_bands(nb), ctx.host_memory_t());
    wf::Wave_functions<double> hphi(kp->gkvec_sptr(), num_md, wf::num_bands(nb), ctx.host_memory_t());
    wf::Wave_functions<double> sphi(kp->gkvec_sptr(), num_md, wf::num_bands(nb), ctx.host_memory_t());

    // Deterministic LCG matching crates/tenro-planewave/examples/time_h_large.rs.
    auto lcg = [](uint64_t& seed) -> double {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        double bits = static_cast<double>(seed >> 11) / static_cast<double>(1ULL << 53);
        return bits * 2.0 - 1.0;
    };
    uint64_t rng = 0x5eed1234ULL;
    int num_sc = phi.num_sc().get();
    for (int ispn = 0; ispn < num_sc; ispn++) {
        for (int ib = 0; ib < nb; ib++) {
            for (int ig = 0; ig < ngk; ig++) {
                double re = lcg(rng);
                double im = (ctx.gamma_point() && ig == 0) ? 0.0 : lcg(rng);
                phi.pw_coeffs(ig, wf::spin_index(ispn), wf::band_index(ib)) = std::complex<double>(re, im);
            }
        }
    }

    std::vector<double> h_ms;
    std::vector<double> s_ms;
    std::vector<double> hs_ms;
    {
        auto mem = ctx.processing_unit_memory_t();
        auto mg_phi = phi.memory_guard(mem, wf::copy_to::device);
        auto mg_hphi = hphi.memory_guard(mem, wf::copy_to::host);
        auto mg_sphi = sphi.memory_guard(mem, wf::copy_to::host);
        wf::band_range br(0, nb);
        if (ctx.gamma_point() && !ctx.so_correction()) {
            time_hs_block<double>(ctx, Hk, br, phi, hphi, sphi, opt.warmup, opt.iters, h_ms, s_ms, hs_ms);
        } else {
            time_hs_block<std::complex<double>>(ctx, Hk, br, phi, hphi, sphi, opt.warmup, opt.iters, h_ms, s_ms,
                                                hs_ms);
        }
    }

    auto check_finite_and_band0_norm = [&](wf::Wave_functions<double> const& wf_out, char const* label) {
        double norm2 = 0.0;
        for (int ispn = 0; ispn < wf_out.num_sc().get(); ispn++) {
            for (int ib = 0; ib < nb; ib++) {
                for (int ig = 0; ig < ngk; ig++) {
                    auto v = wf_out.pw_coeffs(ig, wf::spin_index(ispn), wf::band_index(ib));
                    if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) {
                        throw std::runtime_error(std::string(label) + " contains non-finite value");
                    }
                    if (ib == 0) {
                        norm2 += std::norm(v);
                    }
                }
            }
        }
        return std::sqrt(norm2);
    };
    double h_band0_norm = check_finite_and_band0_norm(hphi, "hphi");
    double s_band0_norm = check_finite_and_band0_norm(sphi, "sphi");

    TimingStats h_stats = summarize_ms(h_ms);
    TimingStats s_stats = summarize_ms(s_ms);
    TimingStats hs_stats = summarize_ms(hs_ms);

    auto const& uc = ctx.unit_cell();
    auto const& fft_dense = ctx.spfft<double>();
    auto const& fft_coarse = ctx.spfft_coarse<double>();
    auto vk = kp->vk();

    std::ostringstream out;
    out << "program SIRIUS\n";
    out << "sirius_git_hash " << sirius::git_hash() << "\n";
    out << "sirius_release " << sirius::major_version() << "." << sirius::minor_version() << "."
        << sirius::revision() << "\n";
    out << "driver tenro-sirius-reference 1\n";
    out << "mode time-hs\n";
    out << "input " << opt.input << "\n";
    out << "host " << (opt.machine.empty() ? host_name() : opt.machine) << "\n";
    out << "xc_functionals " << join_strings(par.xc_functionals()) << "\n";
    out << "atoms " << uc.num_atoms() << "\n";
    out << std::fixed << std::setprecision(6);
    out << "volume_bohr3 " << uc.omega() << "\n";
    out << "plane_waves " << ngk << "\n";
    out << "bands " << nb << "\n";
    out << "num_spins " << ctx.num_spins() << "\n";
    out << "gamma_point " << (ctx.gamma_point() ? 1 : 0) << "\n";
    out << "kpoint_index " << opt.kpoint << "\n";
    out << "kpoint_fractional " << vk[0] << " " << vk[1] << " " << vk[2] << "\n";
    out << "fft_dims " << fft_dense.dim_x() << " " << fft_dense.dim_y() << " " << fft_dense.dim_z() << "\n";
    out << "fft_coarse_dims " << fft_coarse.dim_x() << " " << fft_coarse.dim_y() << " " << fft_coarse.dim_z()
        << "\n";
    out << "ranks " << mpi::Communicator::world().size() << "\n";
    out << "k_groups " << ctx.comm_k().size() << "\n";
    out << "threads " << omp_get_max_threads() << "\n";
    out << "warmup " << opt.warmup << "\n";
    out << "iters " << opt.iters << "\n";
    out << "timed_scope H=apply_h_s(H_only) S=apply_h_s(S_only) HS=apply_h_s(H_and_S) excluding_setup\n";
    out << "h_median_ms " << h_stats.median_ms << "\n";
    out << "h_min_ms " << h_stats.min_ms << "\n";
    out << "h_max_ms " << h_stats.max_ms << "\n";
    out << "s_median_ms " << s_stats.median_ms << "\n";
    out << "s_min_ms " << s_stats.min_ms << "\n";
    out << "s_max_ms " << s_stats.max_ms << "\n";
    out << "hs_median_ms " << hs_stats.median_ms << "\n";
    out << "hs_min_ms " << hs_stats.min_ms << "\n";
    out << "hs_max_ms " << hs_stats.max_ms << "\n";
    out << std::scientific << std::setprecision(12);
    out << "h_band0_norm " << h_band0_norm << "\n";
    out << "s_band0_norm " << s_band0_norm << "\n";

    std::string text = out.str();
    std::cout << text << std::flush;
    if (!opt.output.empty()) {
        std::ofstream os(opt.output);
        if (!os) {
            throw std::runtime_error("cannot open output file " + opt.output);
        }
        os << text;
        os.flush();
        if (!os) {
            throw std::runtime_error("failed writing output file " + opt.output);
        }
    }
}

} // namespace

int
main(int argc, char** argv)
{
    std::feclearexcept(FE_ALL_EXCEPT);
    Options opt;
    try {
        opt = parse_options(argc, argv);
    } catch (std::exception const& e) {
        std::cerr << "tenro-sirius-reference: " << e.what() << "\n";
        return 2;
    }

    bool exception_thrown = false;
    try {
        sirius::initialize(1);
        if (mpi::Communicator::world().size() != 1) {
            throw std::runtime_error("tenro-sirius-reference is written for one MPI rank");
        }
        {
        auto json = preprocess_input(opt.input);
        Simulation_context ctx(json);
        if (opt.mode == "time-hs") {
            ctx.verbosity(0);
            ctx.initialize();
            run_time_hs(opt, ctx);
        } else {
        auto& cfg = ctx.cfg();
        cfg.parameters().density_tol(opt.density_tol);
        cfg.parameters().energy_tol(opt.energy_tol);
        cfg.parameters().num_dft_iter(opt.max_iter);
        cfg.iterative_solver().energy_tolerance(opt.iter_tol);
        cfg.iterative_solver().min_tolerance(1e-13);
        ctx.initialize();
        for (auto const& xc : cfg.parameters().xc_functionals()) {
            if (xc.find("GGA") != std::string::npos) {
                throw std::runtime_error(
                        "GGA reference records are not supported: on-site GGA is not a stored reference and "
                        "the complete D of PAW is compared for LDA only");
            }
        }

        auto& par = cfg.parameters();
        bool reduce_kp = ctx.use_symmetry() && par.use_ibz();
        K_point_set kset(ctx, par.ngridk(), par.shiftk(), reduce_kp);
        DFT_ground_state dft(kset);
        dft.initial_state();
        auto scf = dft.find(par.density_tol(), par.energy_tol(), cfg.iterative_solver().energy_tolerance(),
                            par.num_dft_iter(), false);
        if (!scf["converged"].get<bool>()) {
            throw std::runtime_error("SIRIUS SCF did not converge within the iteration limit");
        }
        long long scf_iterations = scf["num_scf_iterations"].get<long long>();

        Geometry g = build_geometry(ctx);
        auto& density = dft.density();
        auto& potential = dft.potential();

        // State at the start of the recorded step: input density and packed
        // occupation matrices come from the same mixed state, and potential was
        // generated from it by the last SIRIUS SCF iteration.
        auto input_density_g = density_g(ctx, density);
        auto occ_input = packed_occupations(ctx, density, g);

        auto lapw_basis = potential.create_lapw_basis();
        Hamiltonian0<double> H0(potential, lapw_basis);
        std::vector<double> d_complete, d_onsite, d_augmentation;
        extract_d(ctx, potential, H0.D(), g, d_complete, d_onsite, d_augmentation);

        double step_tol = opt.step_tol;
        auto diag = ::sirius::diagonalize<double, double>(H0, kset, step_tol, cfg.iterative_solver().num_steps());
        if (!diag.converged) {
            throw std::runtime_error("recorded SCF step: iterative diagonalization did not converge");
        }
        kset.find_band_occupancies<double>();
        kset.sync_band<double, sync_band_t::energy>();
        kset.sync_band<double, sync_band_t::occupancy>();

        // Component values from the same input state.
        double kin_smooth = dft.energy_kin_sum_pw();
        double scf_correction = dft.scf_correction_energy();

        RecordWriter w(opt.output);
        if (opt.mode == "all" || opt.mode == "components") {
            write_projectors_record(w, opt, ctx, g, kset);
            write_q_record(w, opt, ctx, g, kset);
            write_d_record(w, opt, ctx, g, kset, density, occ_input, d_complete, d_onsite, d_augmentation);
            write_onsite_record(w, opt, ctx, g, kset, density, potential, occ_input, d_onsite);
            write_energy_record(w, opt, ctx, g, kset, density, potential, occ_input, scf_correction, kin_smooth);
            write_vloc_record(w, opt, ctx, g, kset);
            write_potential_record(w, opt, ctx, g, kset, density, potential);
        }
        if (opt.mode == "all" || opt.mode == "scf-step") {
            // Generate output density and occupation matrices from the
            // diagonalized wavefunctions and occupations (no mixing).
            density.generate<double>(kset, lapw_basis.get(), ctx.use_symmetry(), true, true);
            auto occ_output = packed_occupations(ctx, density, g);
            auto output_density_g = density_g(ctx, density);
            write_scf_step_record(w, opt, ctx, g, kset, input_density_g, output_density_g, occ_input, occ_output,
                                  d_complete, d_onsite, d_augmentation, step_tol, scf_correction,
                                  scf_iterations);
        }
        w.close();
        }
        }
        sirius::finalize(true, false);
    } catch (std::exception const& e) {
        std::cerr << "tenro-sirius-reference: " << e.what() << "\n";
        exception_thrown = true;
    } catch (...) {
        std::cerr << "tenro-sirius-reference: unknown exception\n";
        exception_thrown = true;
    }
    if (exception_thrown) {
        return 1;
    }
    return 0;
}
