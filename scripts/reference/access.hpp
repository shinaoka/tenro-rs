// Access to the SIRIUS internals needed by the reference driver.
//
// The driver is compiled against the unmodified SIRIUS install.  Some of the
// component values (the PAW on-site part of D and the on-site core XC energy)
// live in private members of sirius::Potential, which has no public accessor
// at commit 035af6f.  Include the dependencies with normal access first, then
// relax access only for potential.hpp; the class layout and ABI are unchanged.
#pragma once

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
