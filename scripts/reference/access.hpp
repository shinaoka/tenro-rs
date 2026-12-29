// Access to the SIRIUS internals needed by the reference driver.
//
// The driver is compiled against the unmodified SIRIUS install.  Some of the
// component values (the PAW on-site part of D, the on-site core XC energy and
// the stored radial V_loc spline) live in non-public members of SIRIUS
// classes at commit 035af6f, which have no public accessor.  Include the
// dependencies with normal access first, then relax access only for the two
// headers whose stored values are read; class layout and ABI are unchanged.
#pragma once

#include "unit_cell/unit_cell.hpp"
#include "core/sf/sbessel.hpp"
#include "core/splindex.hpp"
#include "core/rte/rte.hpp"
#include "core/env/env.hpp"
#include "core/ostream_tools.hpp"
#define protected public
#include "radial/radial_integrals.hpp"
#undef protected

#include "density/density.hpp"
#include "function3d/lapw_xc_fields.hpp"
#include "hubbard/hubbard.hpp"
#include "unit_cell/basis_functions_index.hpp"
#include "unit_cell/radial_functions_index.hpp"
#include "potential/xc_functional.hpp"
#include "potential/dftd3_correction.hpp"
#include "potential/dftd4_correction.hpp"
#define private public
#include "potential/potential.hpp"
#undef private
