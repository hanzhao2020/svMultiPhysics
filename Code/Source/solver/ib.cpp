// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "ib.h"

#include "all_fun.h"
#include "lhsa.h"
#include "mat_fun.h"
#include "nn.h"
#include "utils.h"

#include "fluid/fluid.h"
#include "solid/mat_models.h"
#include "solid/sv_struct.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ib {

constexpr int IFEM_GRAPH_ELEMENT_RING_LAYERS = 0;

/// @brief Most corner nodes on a solid element facet (quadrilateral faces).
constexpr int IB_MAX_FACET_NODES = 4;

namespace {

/// @brief Check whether a mesh has any element in the given domain.
bool mesh_has_domain(const mshType& mesh, const int domain_id) {
  for (int e = 0; e < mesh.nEl; e++) {
    if (mesh.eId.size() != 0 && utils::btest(mesh.eId(e), domain_id)) {
      return true;
    }
  }
  return false;
}


int local_to_global_node(const ComMod& com_mod, const int local_node)
{
  if (local_node >= 0 && local_node < com_mod.ltg.size()) {
    return com_mod.ltg(local_node);
  }
  return local_node;
}


/// @brief Maps global node ids to local nodes and sparse-matrix columns.
///
/// Built once per sparse-graph build or assembly so lookups are O(1) instead
/// of a scan over all local nodes. Global nodes that this rank holds no row
/// for become column-only ghosts (columns tnNo, tnNo+1, ...), which FSILS
/// imports from their owners.
class MatrixColumns
{
  public:
    explicit MatrixColumns(ComMod& com_mod) : com_mod_(com_mod)
    {
      local_.reserve(com_mod.ltg.size());
      for (int a = 0; a < com_mod.ltg.size(); a++) {
        local_.emplace(com_mod.ltg(a), a);
      }
      for (int a = 0; a < com_mod.ifemColumnGlobalNodes.size(); a++) {
        remote_.emplace(com_mod.ifemColumnGlobalNodes(a), a);
      }
    }

    /// @brief Local node of a global node, or -1 if this rank does not hold it.
    int local_node(const int global_node) const
    {
      const auto it = local_.find(global_node);
      return it == local_.end() ? -1 : it->second;
    }

    /// @brief Matrix column of a global node, registering a column-only ghost
    /// if this rank holds no row for it.
    int column(const int global_node)
    {
      const int local = local_node(global_node);
      if (local >= 0) {
        return local;
      }

      const auto it = remote_.find(global_node);
      if (it != remote_.end()) {
        return com_mod_.tnNo + it->second;
      }

      const int remote_index = com_mod_.ifemColumnGlobalNodes.size();
      com_mod_.ifemColumnGlobalNodes.grow(1);
      com_mod_.ifemColumnGlobalNodes(remote_index) = global_node;
      remote_.emplace(global_node, remote_index);
      return com_mod_.tnNo + remote_index;
    }

  private:
    ComMod& com_mod_;
    std::unordered_map<int,int> local_;
    std::unordered_map<int,int> remote_;
};


int local_to_global_element(const ComMod& com_mod, const mshType& mesh, const int elem)
{
  const int rank = com_mod.cm.idcm();
  if (rank >= 0 && rank + 1 < mesh.eDist.size()) {
    return mesh.eDist(rank) + elem;
  }
  return elem;
}


void set_fluid_trace_nodes(const ComMod& com_mod, const mshType& mesh, const int elem,
    const Vector<double>& N, ifemCouplingType& trace)
{
  const int eNoN = mesh.eNoN;
  trace.fluidElem = elem;
  trace.fluidElemGlobal = local_to_global_element(com_mod, mesh, elem);
  trace.fluidElemOwnerRank = com_mod.cm.idcm();
  trace.fluidNodes.resize(eNoN);
  trace.fluidLocalNodes.resize(eNoN);
  trace.fluidGlobalNodes.resize(eNoN);
  trace.N.resize(eNoN);

  for (int a = 0; a < eNoN; a++) {
    const int local_node = mesh.IEN(a,elem);
    trace.fluidNodes(a) = local_node;
    trace.fluidLocalNodes(a) = local_node;
    trace.fluidGlobalNodes(a) = local_to_global_node(com_mod, local_node);
    trace.N(a) = N(a);
  }
}


void clear_fluid_trace_nodes(ifemCouplingType& trace)
{
  trace.fluidMesh = -1;
  trace.fluidElem = -1;
  trace.fluidElemGlobal = -1;
  trace.fluidElemOwnerRank = -1;
  trace.fluidNodes.clear();
  trace.fluidLocalNodes.clear();
  trace.fluidGlobalNodes.clear();
  trace.N.clear();
}


// First-order FE interpolation must not extrapolate into a neighboring cell.
// get_nnx's general 1e-4 acceptance margin is too wide here: cached traces on
// different ranks can otherwise represent different interpolation operators.
bool first_order_fluid_element(const mshType& mesh)
{
  using namespace consts;
  return mesh.eType == ElementType::TRI3 || mesh.eType == ElementType::QUD4 ||
      mesh.eType == ElementType::TET4 || mesh.eType == ElementType::HEX8;
}

bool evaluate_fluid_trace(const ComMod& com_mod, const mshType& mesh, const int e,
    const Vector<double>& x, Vector<double>& N)
{
  const int nsd = com_mod.nsd;
  const int eNoN = mesh.eNoN;
  const bool first_order = first_order_fluid_element(mesh);
  // A nodal bounding box is conservative for these first-order elements.
  // Reject distant cells without a failed inverse map and an exception.
  if (first_order) {
    for (int i = 0; i < nsd; i++) {
      double lo = std::numeric_limits<double>::max();
      double hi = std::numeric_limits<double>::lowest();
      for (int a = 0; a < eNoN; a++) {
        const double value = com_mod.x(i,mesh.IEN(a,e));
        lo = std::min(lo, value);
        hi = std::max(hi, value);
      }
      const double eps = 64.0 * std::numeric_limits<double>::epsilon() *
          std::max(1.0, std::max(std::abs(lo), std::abs(hi)));
      if (x(i) < lo - eps || x(i) > hi + eps) {
        return false;
      }
    }
  }
  Array<double> xl(nsd,eNoN);
  for (int a = 0; a < eNoN; a++) {
    for (int i = 0; i < nsd; i++) {
      xl(i,a) = com_mod.x(i,mesh.IEN(a,e));
    }
  }
  Vector<double> xi(nsd);
  xi = 0.0;
  if (mesh.xi.ncols() != 0) {
    for (int g = 0; g < mesh.xi.ncols(); g++) {
      for (int i = 0; i < nsd; i++) {
        xi(i) += mesh.xi(i,g) / static_cast<double>(mesh.xi.ncols());
      }
    }
  }
  Array<double> Nx(nsd,eNoN);
  N.resize(eNoN);
  try {
    nn::get_nnx(nsd, mesh.eType, eNoN, xl, mesh.xib, mesh.Nb, x, xi, N, Nx);
  } catch (const std::exception&) {
    return false;
  }
  if (first_order) {
    for (int a = 0; a < eNoN; a++) {
      if (N(a) < -1.0e-12 || N(a) > 1.0 + 1.0e-12) {
        return false;
      }
    }
  }
  return true;
}

/// @brief Bounding box of a fluid element, padded so that every point the
/// element can accept lies inside it.
///
/// First-order elements are padded like evaluate_fluid_trace's own box test.
/// Higher-order elements are padded by 10% of their size since curved edges
/// can lie outside the box of their nodes.
void padded_element_box(const ComMod& com_mod, const mshType& mesh, const int e,
    std::array<double,3>& lo, std::array<double,3>& hi)
{
  const int nsd = com_mod.nsd;
  lo.fill(0.0);
  hi.fill(0.0);
  double extent = 0.0;
  for (int i = 0; i < nsd; i++) {
    lo[i] = std::numeric_limits<double>::max();
    hi[i] = std::numeric_limits<double>::lowest();
    for (int a = 0; a < mesh.eNoN; a++) {
      const double value = com_mod.x(i,mesh.IEN(a,e));
      lo[i] = std::min(lo[i], value);
      hi[i] = std::max(hi[i], value);
    }
    extent = std::max(extent, hi[i] - lo[i]);
  }

  const double relative_pad = first_order_fluid_element(mesh) ? 1.0e-8 : 0.1;
  for (int i = 0; i < nsd; i++) {
    const double eps = 64.0 * std::numeric_limits<double>::epsilon() *
        std::max(1.0, std::max(std::abs(lo[i]), std::abs(hi[i])));
    const double pad = 2.0 * eps + relative_pad * extent;
    lo[i] -= pad;
    hi[i] += pad;
  }
}


/// @brief Cell of the fluid element grid in direction i that holds coordinate x.
int fluid_grid_cell(const ibElementGridType& grid, const double x, const int i)
{
  const int c = static_cast<int>(std::floor((x - grid.lo[i]) / grid.cell));
  return std::min(std::max(c, 0), grid.dims[i] - 1);
}


/// @brief Bin this rank's elements of the background fluid domain on a uniform grid.
///
/// The fluid mesh does not move, so the grid is built once.
void build_fluid_element_grid(ComMod& com_mod, const int fluid_domain)
{
  auto& grid = com_mod.ib.fluidGrid;
  if (grid.built && grid.fluidDomain == fluid_domain) {
    return;
  }

  const int nsd = com_mod.nsd;
  grid = ibElementGridType();
  grid.fluidDomain = fluid_domain;
  grid.built = true;

  std::vector<std::pair<int,int>> elements;
  std::vector<std::array<double,3>> box_lo, box_hi;
  std::array<double,3> lo, hi;
  lo.fill(std::numeric_limits<double>::max());
  hi.fill(std::numeric_limits<double>::lowest());
  double mean_extent = 0.0;

  for (int iM = 0; iM < com_mod.nMsh; iM++) {
    const auto& mesh = com_mod.msh[iM];
    for (int e = 0; e < mesh.nEl; e++) {
      if (mesh.eId.size() == 0 || !utils::btest(mesh.eId(e), fluid_domain)) {
        continue;
      }
      std::array<double,3> elo, ehi;
      padded_element_box(com_mod, mesh, e, elo, ehi);
      double extent = 0.0;
      for (int i = 0; i < nsd; i++) {
        lo[i] = std::min(lo[i], elo[i]);
        hi[i] = std::max(hi[i], ehi[i]);
        extent = std::max(extent, ehi[i] - elo[i]);
      }
      mean_extent += extent;
      elements.emplace_back(iM, e);
      box_lo.push_back(elo);
      box_hi.push_back(ehi);
    }
  }

  const int n_elements = static_cast<int>(elements.size());
  if (n_elements == 0) {
    grid.start.assign(2, 0);
    return;
  }

  // Cells about the size of an element, with at most a few cells per element.
  mean_extent /= static_cast<double>(n_elements);
  double cell = mean_extent;
  double n_cells = 1.0;
  for (int i = 0; i < nsd; i++) {
    n_cells *= std::max(1.0, std::ceil((hi[i] - lo[i]) / cell));
  }
  const double max_cells = 4.0 * n_elements + 64.0;
  if (n_cells > max_cells) {
    cell *= std::pow(n_cells / max_cells, 1.0 / nsd);
  }

  grid.lo = lo;
  grid.cell = cell;
  int total_cells = 1;
  for (int i = 0; i < nsd; i++) {
    grid.dims[i] = std::max(1, static_cast<int>(std::ceil((hi[i] - lo[i]) / cell)));
    total_cells *= grid.dims[i];
  }

  auto for_each_cell = [&](const int k, auto&& visit) {
    std::array<int,3> c0{0, 0, 0}, c1{0, 0, 0};
    for (int i = 0; i < nsd; i++) {
      c0[i] = fluid_grid_cell(grid, box_lo[k][i], i);
      c1[i] = fluid_grid_cell(grid, box_hi[k][i], i);
    }
    for (int iz = c0[2]; iz <= c1[2]; iz++) {
      for (int iy = c0[1]; iy <= c1[1]; iy++) {
        for (int ix = c0[0]; ix <= c1[0]; ix++) {
          visit((iz * grid.dims[1] + iy) * grid.dims[0] + ix);
        }
      }
    }
  };

  grid.start.assign(total_cells + 1, 0);
  for (int k = 0; k < n_elements; k++) {
    for_each_cell(k, [&](const int c) { grid.start[c + 1]++; });
  }
  for (int c = 0; c < total_cells; c++) {
    grid.start[c + 1] += grid.start[c];
  }
  grid.elems.resize(grid.start[total_cells]);
  std::vector<int> fill(grid.start.begin(), grid.start.end() - 1);
  for (int k = 0; k < n_elements; k++) {
    for_each_cell(k, [&](const int c) { grid.elems[fill[c]++] = elements[k]; });
  }
}


/// @brief Fluid elements of this rank whose padded bounding box may hold x.
///
/// Returns nullptr when the grid has not been built, so the caller searches all elements.
const std::pair<int,int>* fluid_grid_candidates(const ComMod& com_mod, const int fluid_domain,
    const Vector<double>& x, int& count)
{
  const auto& grid = com_mod.ib.fluidGrid;
  count = 0;
  if (!grid.built || grid.fluidDomain != fluid_domain) {
    return nullptr;
  }
  if (grid.elems.empty()) {
    return grid.elems.data();
  }

  const int nsd = com_mod.nsd;
  std::array<int,3> c{0, 0, 0};
  for (int i = 0; i < nsd; i++) {
    const double upper = grid.lo[i] + grid.cell * grid.dims[i];
    if (x(i) < grid.lo[i] || x(i) > upper) {
      return grid.elems.data();
    }
    c[i] = fluid_grid_cell(grid, x(i), i);
  }
  const int cell = (c[2] * grid.dims[1] + c[1]) * grid.dims[0] + c[0];
  count = grid.start[cell + 1] - grid.start[cell];
  return grid.elems.data() + grid.start[cell];
}

/// @brief Mark the immersed-node velocity components set by Dirichlet conditions.
///
/// The constraint of Eq. 9 of Black et al. (2026) holds only at solid nodes off
/// Dirichlet boundaries. Those nodes keep the motion set_bc_dir prescribes
/// instead of the interpolated fluid motion, and their Lagrange multiplier is
/// not spread to the fluid.
void build_solid_dirichlet_mask(ComMod& com_mod)
{
  auto& ib_data = com_mod.ib;
  if (ib_data.dirMaskBuilt) {
    return;
  }
  ib_data.dirMaskBuilt = true;
  ib_data.dirMask.clear();

  const eqType* immersed_eq = nullptr;
  for (const auto& eq : com_mod.eq) {
    if (eq.immersed_method) {
      immersed_eq = &eq;
      break;
    }
  }
  if (immersed_eq == nullptr || ib_data.tnNo == 0) {
    return;
  }

  std::unordered_map<int,int> node_to_ib;
  for (int a = 0; a < ib_data.tnNo; a++) {
    node_to_ib.emplace(ib_data.gN(a), a);
  }

  const int nsd = com_mod.nsd;
  Array<int> mask(nsd, ib_data.tnNo);
  mask = 0;
  bool any = false;

  for (const auto& bc : immersed_eq->bc) {
    if (!utils::btest(bc.bType, consts::iBC_Dir) || bc.weakDir) {
      continue;
    }

    std::vector<bool> components(nsd, false);
    bool any_direction = false;
    for (int i = 0; i < nsd; i++) {
      components[i] = bc.eDrn.size() > i && bc.eDrn(i) != 0;
      any_direction = any_direction || components[i];
    }
    if (!any_direction) {
      std::fill(components.begin(), components.end(), true);
    }

    const auto& face = com_mod.msh[bc.iM].fa[bc.iFa];
    for (int a = 0; a < face.nNo; a++) {
      const auto it = node_to_ib.find(face.gN(a));
      if (it == node_to_ib.end()) {
        continue;
      }
      for (int i = 0; i < nsd; i++) {
        if (components[i]) {
          mask(i,it->second) = 1;
          any = true;
        }
      }
    }
  }

  if (any) {
    ib_data.dirMask = mask;
  }
}


/// @brief Whether velocity component i of immersed node a is prescribed.
bool solid_dirichlet(const ibType& ib_data, const int i, const int a)
{
  return ib_data.dirMask.size() != 0 && ib_data.dirMask(i,a) != 0;
}


/// @brief Drop the rows and columns of prescribed components from a solid element's
/// residual and tangent before they are spread to the fluid.
void remove_solid_dirichlet_dofs(const ComMod& com_mod, const Vector<int>& ib_nodes,
    Array<double>& lR, Array3<double>& lK)
{
  const auto& ib_data = com_mod.ib;
  if (ib_data.dirMask.size() == 0) {
    return;
  }

  const int nsd = com_mod.nsd;
  const int dof = com_mod.dof;
  const int eNoN = ib_nodes.size();
  for (int a = 0; a < eNoN; a++) {
    for (int i = 0; i < nsd; i++) {
      const bool row_fixed = solid_dirichlet(ib_data, i, ib_nodes(a));
      if (row_fixed) {
        lR(i,a) = 0.0;
      }
      for (int b = 0; b < eNoN; b++) {
        for (int k = 0; k < nsd; k++) {
          if (row_fixed || solid_dirichlet(ib_data, k, ib_nodes(b))) {
            lK(i*dof + k,a,b) = 0.0;
          }
        }
      }
    }
  }
}

std::vector<int> fluid_trace_key(const ifemCouplingType& trace)
{
  std::vector<int> key(trace.fluidGlobalNodes.begin(), trace.fluidGlobalNodes.end());
  std::sort(key.begin(), key.end());
  key.insert(key.begin(), trace.fluidMesh);
  return key;
}

/// @brief Locate a point without retaining an extrapolating cached trace.
bool locate_background_fluid_trace(const ComMod& com_mod, const Vector<double>& x,
    const int fluid_domain, ifemCouplingType& trace)
{
  // An interior point has a unique host cell. Boundary points are searched
  // again so the choice does not depend on cache history or element ordering.
  if (trace.fluidElemOwnerRank == com_mod.cm.idcm() &&
      trace.fluidMesh >= 0 && trace.fluidMesh < com_mod.nMsh) {
    const auto& mesh = com_mod.msh[trace.fluidMesh];
    const int e = trace.fluidElem;
    Vector<double> N;
    if (first_order_fluid_element(mesh) && e >= 0 && e < mesh.nEl &&
        mesh.eId.size() != 0 && utils::btest(mesh.eId(e), fluid_domain) &&
        evaluate_fluid_trace(com_mod, mesh, e, x, N)) {
      bool interior = true;
      for (int a = 0; a < N.size(); a++) {
        interior = interior && N(a) > 1.0e-12;
      }
      if (interior) {
        set_fluid_trace_nodes(com_mod, mesh, e, N, trace);
        return true;
      }
    }
  }
  bool found = false;
  std::vector<int> best_key;
  auto try_element = [&](const int iM, const int e) {
    const auto& mesh = com_mod.msh[iM];
    if (mesh.eId.size() == 0 || !utils::btest(mesh.eId(e), fluid_domain)) {
      return;
    }
    Vector<double> N;
    if (!evaluate_fluid_trace(com_mod, mesh, e, x, N)) {
      return;
    }
    ifemCouplingType candidate;
    candidate.fluidMesh = iM;
    set_fluid_trace_nodes(com_mod, mesh, e, N, candidate);
    const auto key = fluid_trace_key(candidate);
    if (!found || key < best_key) {
      candidate.ibNode = trace.ibNode;
      candidate.ibGlobalNode = trace.ibGlobalNode;
      trace = std::move(candidate);
      best_key = key;
      found = true;
    }
  };

  // Every element that can accept x is in x's grid cell, and the smallest key
  // wins, so the result is the same as searching all elements.
  int n_candidates = 0;
  const auto* candidates = fluid_grid_candidates(com_mod, fluid_domain, x, n_candidates);
  if (candidates != nullptr) {
    for (int k = 0; k < n_candidates; k++) {
      try_element(candidates[k].first, candidates[k].second);
    }
    return found;
  }

  for (int iM = 0; iM < com_mod.nMsh; iM++) {
    for (int e = 0; e < com_mod.msh[iM].nEl; e++) {
      try_element(iM, e);
    }
  }
  return found;
}


/// @brief Send one buffer to each rank and receive one buffer from each rank.
///
/// send[r] goes to rank r; the result's entry r is what rank r sent here.
template <typename T>
std::vector<std::vector<T>> exchange_with_ranks(const ComMod& com_mod,
    const std::vector<std::vector<T>>& send, MPI_Datatype type)
{
  const int nTasks = com_mod.cm.np();
  std::vector<int> send_counts(nTasks), recv_counts(nTasks);
  std::vector<int> send_displs(nTasks, 0), recv_displs(nTasks, 0);
  std::vector<T> send_buffer;
  for (int r = 0; r < nTasks; r++) {
    send_counts[r] = static_cast<int>(send[r].size());
    send_displs[r] = static_cast<int>(send_buffer.size());
    send_buffer.insert(send_buffer.end(), send[r].begin(), send[r].end());
  }

  MPI_Alltoall(send_counts.data(), 1, cm_mod::mpint, recv_counts.data(), 1, cm_mod::mpint,
      com_mod.cm.com());

  int total = 0;
  for (int r = 0; r < nTasks; r++) {
    recv_displs[r] = total;
    total += recv_counts[r];
  }
  std::vector<T> recv_buffer(total);
  MPI_Alltoallv(send_buffer.data(), send_counts.data(), send_displs.data(), type,
      recv_buffer.data(), recv_counts.data(), recv_displs.data(), type, com_mod.cm.com());

  std::vector<std::vector<T>> received(nTasks);
  for (int r = 0; r < nTasks; r++) {
    received[r].assign(recv_buffer.begin() + recv_displs[r],
        recv_buffer.begin() + recv_displs[r] + recv_counts[r]);
  }
  return received;
}


/// @brief Number of ints in the IFEM element record that starts at meta[pos].
///
/// A record is (fluid owner, eNoN) followed, for each element node, by
/// (global immersed node, selected fluid rank, support size, support nodes).
/// n_shape_values is set to the total support size.
int ifem_record_length(const std::vector<int>& meta, const int pos, int& n_shape_values)
{
  const int eNoN = meta[pos + 1];
  int length = 2;
  n_shape_values = 0;
  for (int a = 0; a < eNoN; a++) {
    const int n_support = meta[pos + length + 2];
    length += 3 + n_support;
    n_shape_values += n_support;
  }
  return length;
}


/// @brief Send IFEM element records to their fluid owner ranks.
///
/// Each record in meta starts with its fluid owner rank; values_per_record
/// gives the number of doubles that go with it (0 for none). The records a
/// rank receives are returned in sending-rank order, the order an all-gather
/// would give after dropping records for other ranks.
void send_ifem_records_to_owners(const ComMod& com_mod, const std::vector<int>& meta,
    const std::vector<double>& values,
    const std::function<int(int eNoN, int n_shape_values)>& values_per_record,
    std::vector<int>& received_meta, std::vector<double>& received_values)
{
  const int nTasks = com_mod.cm.np();
  std::vector<std::vector<int>> send_meta(nTasks);
  std::vector<std::vector<double>> send_values(nTasks);
  int pos = 0;
  int value_pos = 0;
  while (pos < static_cast<int>(meta.size())) {
    int n_shape_values = 0;
    const int length = ifem_record_length(meta, pos, n_shape_values);
    const int n_values = values_per_record(meta[pos + 1], n_shape_values);
    const int owner = meta[pos];
    send_meta[owner].insert(send_meta[owner].end(), meta.begin() + pos, meta.begin() + pos + length);
    send_values[owner].insert(send_values[owner].end(), values.begin() + value_pos,
        values.begin() + value_pos + n_values);
    pos += length;
    value_pos += n_values;
  }

  const auto by_source_meta = exchange_with_ranks(com_mod, send_meta, cm_mod::mpint);
  const auto by_source_values = exchange_with_ranks(com_mod, send_values, cm_mod::mpreal);
  received_meta.clear();
  received_values.clear();
  for (int r = 0; r < nTasks; r++) {
    received_meta.insert(received_meta.end(), by_source_meta[r].begin(), by_source_meta[r].end());
    received_values.insert(received_values.end(), by_source_values[r].begin(),
        by_source_values[r].end());
  }
}


/// @brief Corner-node facets of a solid element, as local node indices in element order.
const std::vector<std::vector<int>>& element_surface_facets(const consts::ElementType type)
{
  using consts::ElementType;
  static const std::vector<std::vector<int>> tri{{0,1}, {1,2}, {2,0}};
  static const std::vector<std::vector<int>> quad{{0,1}, {1,2}, {2,3}, {3,0}};
  static const std::vector<std::vector<int>> tet{{0,1,2}, {0,1,3}, {1,2,3}, {0,2,3}};
  static const std::vector<std::vector<int>> hex{{0,1,2,3}, {4,5,6,7}, {0,1,5,4},
      {1,2,6,5}, {2,3,7,6}, {3,0,4,7}};
  static const std::vector<std::vector<int>> wedge{{0,1,2}, {3,4,5}, {0,1,4,3},
      {1,2,5,4}, {2,0,3,5}};

  switch (type) {
    case ElementType::TRI3:
    case ElementType::TRI6:
      return tri;
    case ElementType::QUD4:
    case ElementType::QUD8:
    case ElementType::QUD9:
      return quad;
    case ElementType::TET4:
    case ElementType::TET10:
      return tet;
    case ElementType::HEX8:
    case ElementType::HEX20:
    case ElementType::HEX27:
      return hex;
    case ElementType::WDG:
      return wedge;
    default:
      throw std::runtime_error("[ib] VMS_stabilization_s does not support immersed solid element type " +
          std::to_string(static_cast<int>(type)) + ".");
  }
}


/// @brief Find the facets of the immersed solid's surface that this rank's elements own.
///
/// A facet is on the surface when exactly one solid element of the whole
/// (partitioned) mesh has it. Facets on partition boundaries belong to one
/// element on each of two ranks, so the facets that appear once locally are
/// counted at a home rank and dropped when two ranks have them.
void find_solid_surface_facets(ComMod& com_mod, const int solid_domain)
{
  using FacetKey = std::array<int,IB_MAX_FACET_NODES>;
  auto& ib_data = com_mod.ib;
  const int nsd = com_mod.nsd;
  const int cEq = com_mod.cEq;
  const auto& eq = com_mod.eq[cEq];

  struct LocalFacet {
    FacetKey nodes;
    int count;
  };
  std::map<FacetKey,LocalFacet> local_facets;

  for (const auto& ib_mesh : ib_data.msh) {
    if (!mesh_has_domain(ib_mesh, solid_domain)) {
      continue;
    }
    if (consts::element_dimension.at(ib_mesh.eType) != nsd) {
      throw std::runtime_error("[ib] VMS_stabilization_s requires immersed solid elements with the "
          "same dimension as the fluid.");
    }

    const auto& facets = element_surface_facets(ib_mesh.eType);
    for (int e = 0; e < ib_mesh.nEl; e++) {
      const int iDmn = all_fun::domain(com_mod, ib_mesh, cEq, e);
      if (eq.dmn[iDmn].phys != consts::EquationType::phys_struct) {
        continue;
      }

      for (const auto& facet : facets) {
        FacetKey key, nodes;
        key.fill(-1);
        nodes.fill(-1);
        const int n = static_cast<int>(facet.size());
        for (int k = 0; k < n; k++) {
          nodes[k] = ib_mesh.IEN(facet[k], e);
          key[k] = local_to_global_node(com_mod, ib_data.gN(nodes[k]));
        }
        std::sort(key.begin(), key.begin() + n);

        auto inserted = local_facets.emplace(key, LocalFacet{nodes, 1});
        if (!inserted.second) {
          inserted.first->second.count++;
        }
      }
    }
  }

  // A facet seen once here is on the surface unless another rank sees it too.
  // Count each such facet at a home rank picked from its smallest node.
  std::set<FacetKey> shared;
  if (!com_mod.cm.seq()) {
    const int nTasks = com_mod.cm.np();
    std::vector<std::vector<int>> to_home(nTasks);
    for (const auto& entry : local_facets) {
      if (entry.second.count == 1) {
        auto& buffer = to_home[entry.first[0] % nTasks];
        buffer.insert(buffer.end(), entry.first.begin(), entry.first.end());
      }
    }
    const auto at_home = exchange_with_ranks(com_mod, to_home, cm_mod::mpint);

    std::map<FacetKey,int> count;
    for (const auto& from_rank : at_home) {
      for (size_t f = 0; f + IB_MAX_FACET_NODES <= from_rank.size(); f += IB_MAX_FACET_NODES) {
        FacetKey key;
        std::copy(from_rank.begin() + f, from_rank.begin() + f + IB_MAX_FACET_NODES, key.begin());
        count[key]++;
      }
    }

    // Send back the keys that more than one rank sent.
    std::vector<std::vector<int>> replies(nTasks);
    for (int r = 0; r < nTasks; r++) {
      for (size_t f = 0; f + IB_MAX_FACET_NODES <= at_home[r].size(); f += IB_MAX_FACET_NODES) {
        FacetKey key;
        std::copy(at_home[r].begin() + f, at_home[r].begin() + f + IB_MAX_FACET_NODES, key.begin());
        if (count.at(key) != 1) {
          replies[r].insert(replies[r].end(), key.begin(), key.end());
        }
      }
    }
    for (const auto& from_rank : exchange_with_ranks(com_mod, replies, cm_mod::mpint)) {
      for (size_t f = 0; f + IB_MAX_FACET_NODES <= from_rank.size(); f += IB_MAX_FACET_NODES) {
        FacetKey key;
        std::copy(from_rank.begin() + f, from_rank.begin() + f + IB_MAX_FACET_NODES, key.begin());
        shared.insert(key);
      }
    }
  }

  ib_data.vmsSurfaceFacets.clear();
  for (const auto& entry : local_facets) {
    if (entry.second.count != 1) {
      continue;
    }
    if (shared.count(entry.first) != 0) {
      continue;
    }
    const auto& nodes = entry.second.nodes;
    ib_data.vmsSurfaceFacets.insert(ib_data.vmsSurfaceFacets.end(), nodes.begin(), nodes.end());
  }
  ib_data.vmsSurfaceFacetsFound = true;
}


/// @brief Average size of the fluid elements around each local node.
///
/// The size of an element is the largest side of its bounding box. Sums and
/// counts are added over ranks so a node shared by ranks gets the same value
/// on each of them.
void compute_fluid_node_sizes(ComMod& com_mod)
{
  const int nsd = com_mod.nsd;
  const int tnNo = com_mod.tnNo;
  const int cEq = com_mod.cEq;
  const auto& eq = com_mod.eq[cEq];
  Vector<double> size_sum(tnNo), count(tnNo);
  size_sum = 0.0;
  count = 0.0;

  for (const auto& mesh : com_mod.msh) {
    for (int e = 0; e < mesh.nEl; e++) {
      const int iDmn = all_fun::domain(com_mod, mesh, cEq, e);
      if (eq.dmn[iDmn].phys != consts::EquationType::phys_fluid) {
        continue;
      }

      double size = 0.0;
      for (int i = 0; i < nsd; i++) {
        double lo = std::numeric_limits<double>::max();
        double hi = std::numeric_limits<double>::lowest();
        for (int a = 0; a < mesh.eNoN; a++) {
          const double xi = com_mod.x(i,mesh.IEN(a,e));
          lo = std::min(lo, xi);
          hi = std::max(hi, xi);
        }
        size = std::max(size, hi - lo);
      }

      for (int a = 0; a < mesh.eNoN; a++) {
        const int Ac = mesh.IEN(a,e);
        size_sum(Ac) += size;
        count(Ac) += 1.0;
      }
    }
  }

  all_fun::commu(com_mod, size_sum);
  all_fun::commu(com_mod, count);

  auto& node_size = com_mod.ib.vmsH;
  node_size.resize(tnNo);
  for (int a = 0; a < tnNo; a++) {
    node_size(a) = count(a) > 0.0 ? size_sum(a) / count(a) : 0.0;
  }
}


/// @brief A segment (2 vertices) or triangle (3 vertices) of the solid surface, in 3D coordinates.
struct SurfaceSimplex {
  int n = 0;
  std::array<std::array<double,3>,3> v{};
};


std::array<double,3> sub3(const std::array<double,3>& a, const std::array<double,3>& b)
{
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}


double dot3(const std::array<double,3>& a, const std::array<double,3>& b)
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}


/// @brief Squared distance from p to a segment or triangle.
///
/// The triangle case is the closest-point test of Ericson, Real-Time Collision
/// Detection (2005), Sec. 5.1.5.
double squared_distance(const std::array<double,3>& p, const SurfaceSimplex& s)
{
  const auto& a = s.v[0];
  const auto& b = s.v[1];
  const auto ab = sub3(b, a);
  const auto ap = sub3(p, a);

  auto dist2_to = [&p](const std::array<double,3>& q) {
    const auto d = sub3(p, q);
    return dot3(d, d);
  };
  auto along = [&a](const std::array<double,3>& d, const double t) {
    return std::array<double,3>{a[0] + t*d[0], a[1] + t*d[1], a[2] + t*d[2]};
  };

  if (s.n == 2) {
    const double len2 = dot3(ab, ab);
    const double t = len2 > 0.0 ? std::clamp(dot3(ap, ab) / len2, 0.0, 1.0) : 0.0;
    return dist2_to(along(ab, t));
  }

  const auto& c = s.v[2];
  const auto ac = sub3(c, a);
  const double d1 = dot3(ab, ap);
  const double d2 = dot3(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) {
    return dist2_to(a);
  }

  const auto bp = sub3(p, b);
  const double d3 = dot3(ab, bp);
  const double d4 = dot3(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) {
    return dist2_to(b);
  }

  const double vc = d1*d4 - d3*d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    return dist2_to(along(ab, d1 / (d1 - d3)));
  }

  const auto cp = sub3(p, c);
  const double d5 = dot3(ab, cp);
  const double d6 = dot3(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) {
    return dist2_to(c);
  }

  const double vb = d5*d2 - d1*d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    return dist2_to(along(ac, d2 / (d2 - d6)));
  }

  const double va = d3*d6 - d5*d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return dist2_to({b[0] + w*(c[0] - b[0]), b[1] + w*(c[1] - b[1]), b[2] + w*(c[2] - b[2])});
  }

  const double denom = 1.0 / (va + vb + vc);
  const double v = vb * denom;
  const double w = vc * denom;
  return dist2_to({a[0] + ab[0]*v + ac[0]*w, a[1] + ab[1]*v + ac[1]*w, a[2] + ab[2]*v + ac[2]*w});
}


/// @brief Gather the current solid surface near this rank as segments (2D) or triangles (3D).
///
/// search_radius is the largest distance from a local fluid node at which the
/// surface matters. Each rank shares the box around its fluid nodes grown by
/// that radius, and a facet goes only to the ranks whose box it touches.
std::vector<SurfaceSimplex> gather_solid_surface(const ComMod& com_mod,
    const Vector<double>& search_radius)
{
  const auto& ib_data = com_mod.ib;
  const int nsd = com_mod.nsd;
  const int stride = IB_MAX_FACET_NODES * 3;
  const auto& facets = ib_data.vmsSurfaceFacets;

  // Each facet is sent as IB_MAX_FACET_NODES points; a padded vertex is NaN.
  std::vector<double> local;
  local.reserve(facets.size() * 3);
  for (size_t k = 0; k < facets.size(); k++) {
    const int a = facets[k];
    for (int i = 0; i < 3; i++) {
      if (a < 0) {
        local.push_back(std::numeric_limits<double>::quiet_NaN());
      } else {
        local.push_back(i < nsd ? ib_data.x(i,a) + ib_data.Ubk(i,a) : 0.0);
      }
    }
  }

  std::vector<double> all;
  if (com_mod.cm.seq()) {
    all = std::move(local);
  } else {
    const int nTasks = com_mod.cm.np();
    std::array<double,6> box;
    for (int i = 0; i < 3; i++) {
      box[i] = std::numeric_limits<double>::max();
      box[3 + i] = std::numeric_limits<double>::lowest();
    }
    for (int a = 0; a < com_mod.tnNo; a++) {
      const double radius = search_radius(a);
      if (radius <= 0.0) {
        continue;
      }
      for (int i = 0; i < 3; i++) {
        const double xi = i < nsd ? com_mod.x(i,a) : 0.0;
        box[i] = std::min(box[i], xi - radius);
        box[3 + i] = std::max(box[3 + i], xi + radius);
      }
    }
    std::vector<double> boxes(6*nTasks);
    MPI_Allgather(box.data(), 6, cm_mod::mpreal, boxes.data(), 6, cm_mod::mpreal,
        com_mod.cm.com());

    std::vector<std::vector<double>> send(nTasks);
    for (size_t f = 0; f + stride <= local.size(); f += stride) {
      std::array<double,3> lo, hi;
      lo.fill(std::numeric_limits<double>::max());
      hi.fill(std::numeric_limits<double>::lowest());
      for (int k = 0; k < IB_MAX_FACET_NODES && !std::isnan(local[f + 3*k]); k++) {
        for (int i = 0; i < 3; i++) {
          lo[i] = std::min(lo[i], local[f + 3*k + i]);
          hi[i] = std::max(hi[i], local[f + 3*k + i]);
        }
      }
      for (int r = 0; r < nTasks; r++) {
        bool touches = true;
        for (int i = 0; i < 3 && touches; i++) {
          touches = hi[i] >= boxes[6*r + i] && lo[i] <= boxes[6*r + 3 + i];
        }
        if (touches) {
          send[r].insert(send[r].end(), local.begin() + f, local.begin() + f + stride);
        }
      }
    }
    for (const auto& from_rank : exchange_with_ranks(com_mod, send, cm_mod::mpreal)) {
      all.insert(all.end(), from_rank.begin(), from_rank.end());
    }
  }

  std::vector<SurfaceSimplex> simplices;
  for (size_t f = 0; f + stride <= all.size(); f += stride) {
    std::array<std::array<double,3>,IB_MAX_FACET_NODES> v;
    int n = 0;
    for (int k = 0; k < IB_MAX_FACET_NODES; k++) {
      if (std::isnan(all[f + 3*k])) {
        break;
      }
      for (int i = 0; i < 3; i++) {
        v[k][i] = all[f + 3*k + i];
      }
      n++;
    }

    // Split facets into triangles that share the first vertex.
    if (n == 2) {
      SurfaceSimplex s;
      s.n = 2;
      s.v[0] = v[0];
      s.v[1] = v[1];
      simplices.push_back(s);
    } else {
      for (int k = 1; k + 1 < n; k++) {
        SurfaceSimplex s;
        s.n = 3;
        s.v[0] = v[0];
        s.v[1] = v[k];
        s.v[2] = v[k+1];
        simplices.push_back(s);
      }
    }
  }

  return simplices;
}


/// @brief Set the nodal VMS stabilization factor s on the fluid nodes.
///
/// Following Sec. 2.1 of Black et al. (2026), s is VMS_stabilization_s at the
/// fluid nodes within VMS_stabilization_width element sizes of the current
/// solid surface and 1 elsewhere. The fluid assembly interpolates it with the
/// pressure basis, which gives a smooth transition over one element.
void update_vms_stabilization_field(ComMod& com_mod, const int solid_domain)
{
  auto& ib_data = com_mod.ib;
  const auto& eq = com_mod.eq[com_mod.cEq];
  const double s_value = eq.immersed_vms_stabilization_s;
  const double width = eq.immersed_vms_stabilization_width;
  if (s_value <= 1.0 || width <= 0.0) {
    ib_data.vmsS.clear();
    return;
  }

  if (!ib_data.vmsSurfaceFacetsFound) {
    find_solid_surface_facets(com_mod, solid_domain);
  }
  if (ib_data.vmsH.size() != com_mod.tnNo) {
    compute_fluid_node_sizes(com_mod);
  }

  const int nsd = com_mod.nsd;
  const int tnNo = com_mod.tnNo;
  Vector<double> search_radius(tnNo);
  for (int a = 0; a < tnNo; a++) {
    search_radius(a) = width * ib_data.vmsH(a);
  }
  const std::vector<SurfaceSimplex> surface = gather_solid_surface(com_mod, search_radius);
  ib_data.vmsS.resize(tnNo);
  ib_data.vmsS = 1.0;
  if (surface.empty()) {
    return;
  }

  double max_radius = 0.0;
  for (int a = 0; a < tnNo; a++) {
    max_radius = std::max(max_radius, width * ib_data.vmsH(a));
  }
  if (max_radius <= 0.0) {
    return;
  }

  // Bin the surface on a uniform grid with cells at least as large as the
  // search radius and the average simplex.
  std::array<double,3> lo, hi;
  lo.fill(std::numeric_limits<double>::max());
  hi.fill(std::numeric_limits<double>::lowest());
  double mean_extent = 0.0;
  for (const auto& s : surface) {
    double extent = 0.0;
    for (int i = 0; i < 3; i++) {
      double slo = s.v[0][i], shi = s.v[0][i];
      for (int k = 1; k < s.n; k++) {
        slo = std::min(slo, s.v[k][i]);
        shi = std::max(shi, s.v[k][i]);
      }
      lo[i] = std::min(lo[i], slo);
      hi[i] = std::max(hi[i], shi);
      extent = std::max(extent, shi - slo);
    }
    mean_extent += extent;
  }
  mean_extent /= static_cast<double>(surface.size());
  const double cell = std::max(max_radius, mean_extent);

  std::array<double,3> origin;
  for (int i = 0; i < 3; i++) {
    origin[i] = lo[i] - cell;
  }
  constexpr long long GRID_RANGE = 1 << 20;
  auto cell_index = [&](const double x, const int i) {
    return static_cast<long long>(std::floor((x - origin[i]) / cell));
  };
  auto cell_key = [](const long long ix, const long long iy, const long long iz) {
    return (ix * GRID_RANGE + iy) * GRID_RANGE + iz;
  };
  for (int i = 0; i < 3; i++) {
    if (cell_index(hi[i] + cell, i) >= GRID_RANGE) {
      throw std::runtime_error("[ib] The immersed solid surface is too large for the "
          "VMS_stabilization_s search grid.");
    }
  }

  std::unordered_map<long long,std::vector<int>> grid;
  for (int f = 0; f < static_cast<int>(surface.size()); f++) {
    const auto& s = surface[f];
    std::array<long long,3> c0, c1;
    for (int i = 0; i < 3; i++) {
      double slo = s.v[0][i], shi = s.v[0][i];
      for (int k = 1; k < s.n; k++) {
        slo = std::min(slo, s.v[k][i]);
        shi = std::max(shi, s.v[k][i]);
      }
      c0[i] = cell_index(slo, i);
      c1[i] = cell_index(shi, i);
    }
    for (long long ix = c0[0]; ix <= c1[0]; ix++) {
      for (long long iy = c0[1]; iy <= c1[1]; iy++) {
        for (long long iz = c0[2]; iz <= c1[2]; iz++) {
          grid[cell_key(ix, iy, iz)].push_back(f);
        }
      }
    }
  }

  for (int a = 0; a < tnNo; a++) {
    const double radius = width * ib_data.vmsH(a);
    if (radius <= 0.0) {
      continue;
    }

    std::array<double,3> p{0.0, 0.0, 0.0};
    bool outside = false;
    for (int i = 0; i < nsd; i++) {
      p[i] = com_mod.x(i,a);
      outside = outside || p[i] < lo[i] - radius || p[i] > hi[i] + radius;
    }
    if (outside) {
      continue;
    }

    std::array<long long,3> c0, c1;
    for (int i = 0; i < 3; i++) {
      c0[i] = cell_index(p[i] - radius, i);
      c1[i] = cell_index(p[i] + radius, i);
    }

    const double radius2 = radius * radius;
    bool near = false;
    for (long long ix = c0[0]; ix <= c1[0] && !near; ix++) {
      for (long long iy = c0[1]; iy <= c1[1] && !near; iy++) {
        for (long long iz = c0[2]; iz <= c1[2] && !near; iz++) {
          const auto it = grid.find(cell_key(ix, iy, iz));
          if (it == grid.end()) {
            continue;
          }
          for (const int f : it->second) {
            if (squared_distance(p, surface[f]) <= radius2) {
              near = true;
              break;
            }
          }
        }
      }
    }

    if (near) {
      ib_data.vmsS(a) = s_value;
    }
  }
}


/// @brief Locate the immersed nodes that are not in this rank's fluid elements on other ranks.
///
/// Each node is sent only to the ranks whose fluid elements' bounding box holds
/// it, and each answer goes back only to the rank that asked. The asking rank
/// takes the answer from the lowest rank that found the node and tells that rank,
/// which keeps the trace as a remote row.
void resolve_missed_coupling_rows_parallel(ComMod& com_mod, const int fluid_domain)
{
  auto& ib_data = com_mod.ib;
  const int rank = com_mod.cm.idcm();
  const int nTasks = com_mod.cm.np();
  const int nsd = com_mod.nsd;
  ib_data.ifemRemoteCoupling.clear();

  // Bounding box of each rank's fluid elements (empty boxes have lo > hi).
  const auto& grid = ib_data.fluidGrid;
  const bool has_elements = grid.built && grid.fluidDomain == fluid_domain && !grid.elems.empty();
  std::vector<double> local_box(2*nsd);
  for (int i = 0; i < nsd; i++) {
    local_box[i] = has_elements ? grid.lo[i] : std::numeric_limits<double>::max();
    local_box[nsd + i] = has_elements ? grid.lo[i] + grid.cell * grid.dims[i] :
        std::numeric_limits<double>::lowest();
  }
  std::vector<double> boxes(2*nsd*nTasks);
  MPI_Allgather(local_box.data(), 2*nsd, cm_mod::mpreal, boxes.data(), 2*nsd, cm_mod::mpreal,
      com_mod.cm.com());

  // Queries: (immersed node, global immersed node) and the node's position.
  std::vector<std::vector<int>> query_meta(nTasks);
  std::vector<std::vector<double>> query_x(nTasks);
  for (int a = 0; a < ib_data.tnNo; a++) {
    const auto& row = ib_data.ifemCoupling[a];
    if (row.fluidElemOwnerRank >= 0) {
      continue;
    }

    std::vector<double> x(nsd);
    for (int i = 0; i < nsd; i++) {
      x[i] = ib_data.x(i,a) + ib_data.Ubk(i,a);
    }
    for (int r = 0; r < nTasks; r++) {
      if (r == rank) {
        continue;
      }
      bool inside = true;
      for (int i = 0; i < nsd; i++) {
        inside = inside && x[i] >= boxes[2*nsd*r + i] && x[i] <= boxes[2*nsd*r + nsd + i];
      }
      if (!inside) {
        continue;
      }
      query_meta[r].push_back(a);
      query_meta[r].push_back(row.ibGlobalNode);
      query_x[r].insert(query_x[r].end(), x.begin(), x.end());
    }
  }

  const auto received_meta = exchange_with_ranks(com_mod, query_meta, cm_mod::mpint);
  const auto received_x = exchange_with_ranks(com_mod, query_x, cm_mod::mpreal);

  // Answers, and the traces found here until the asking rank picks one.
  std::map<std::pair<int,int>, ifemCouplingType> found;
  std::vector<std::vector<int>> answer_meta(nTasks);
  std::vector<std::vector<double>> answer_N(nTasks);
  for (int src = 0; src < nTasks; src++) {
    const int n_queries = static_cast<int>(received_meta[src].size()) / 2;
    for (int q = 0; q < n_queries; q++) {
      const int ib_node = received_meta[src][2*q];
      const int ib_global_node = received_meta[src][2*q + 1];
      Vector<double> x(nsd);
      for (int i = 0; i < nsd; i++) {
        x(i) = received_x[src][nsd*q + i];
      }

      ifemCouplingType trace;
      if (!locate_background_fluid_trace(com_mod, x, fluid_domain, trace)) {
        continue;
      }

      const int n_nodes = trace.fluidGlobalNodes.size();
      auto& meta = answer_meta[src];
      meta.push_back(ib_node);
      meta.push_back(trace.fluidMesh);
      meta.push_back(trace.fluidElem);
      meta.push_back(trace.fluidElemGlobal);
      meta.push_back(trace.fluidElemOwnerRank);
      meta.push_back(n_nodes);
      for (int a = 0; a < n_nodes; a++) {
        meta.push_back(trace.fluidLocalNodes(a));
      }
      for (int a = 0; a < n_nodes; a++) {
        meta.push_back(trace.fluidGlobalNodes(a));
        answer_N[src].push_back(trace.N(a));
      }

      trace.ibNode = ib_node;
      trace.ibGlobalNode = ib_global_node;
      found[{src, ib_node}] = std::move(trace);
    }
  }

  const auto answers_meta = exchange_with_ranks(com_mod, answer_meta, cm_mod::mpint);
  const auto answers_N = exchange_with_ranks(com_mod, answer_N, cm_mod::mpreal);

  // Take the answer from the lowest rank that found each node.
  std::vector<std::vector<int>> selected(nTasks);
  for (int src = 0; src < nTasks; src++) {
    const auto& meta = answers_meta[src];
    int meta_pos = 0;
    int n_pos = 0;
    while (meta_pos < static_cast<int>(meta.size())) {
      const int ib_node = meta[meta_pos++];
      const int fluid_mesh = meta[meta_pos++];
      const int fluid_elem = meta[meta_pos++];
      const int fluid_elem_global = meta[meta_pos++];
      const int fluid_elem_owner = meta[meta_pos++];
      const int n_nodes = meta[meta_pos++];
      const int local_pos = meta_pos;
      const int global_pos = meta_pos + n_nodes;
      meta_pos += 2*n_nodes;

      auto& row = ib_data.ifemCoupling[ib_node];
      if (row.fluidElemOwnerRank >= 0) {
        n_pos += n_nodes;
        continue;
      }

      row.fluidMesh = fluid_mesh;
      row.fluidElem = fluid_elem;
      row.fluidElemGlobal = fluid_elem_global;
      row.fluidElemOwnerRank = fluid_elem_owner;
      row.fluidNodes.resize(n_nodes);
      row.fluidLocalNodes.resize(n_nodes);
      row.fluidGlobalNodes.resize(n_nodes);
      row.N.resize(n_nodes);
      for (int a = 0; a < n_nodes; a++) {
        row.fluidNodes(a) = meta[local_pos + a];
        row.fluidLocalNodes(a) = meta[local_pos + a];
        row.fluidGlobalNodes(a) = meta[global_pos + a];
        row.N(a) = answers_N[src][n_pos + a];
      }
      n_pos += n_nodes;
      selected[src].push_back(ib_node);
    }
  }

  // Keep the traces the asking ranks picked.
  const auto picked = exchange_with_ranks(com_mod, selected, cm_mod::mpint);
  for (int src = 0; src < nTasks; src++) {
    for (const int ib_node : picked[src]) {
      const auto it = found.find({src, ib_node});
      if (it == found.end()) {
        throw std::runtime_error("[ib] Rank " + std::to_string(src) +
            " picked an IFEM trace that rank " + std::to_string(rank) + " did not send.");
      }
      if (it->second.fluidElemOwnerRank == rank) {
        it->second.solidRank = src;
        ib_data.ifemRemoteCoupling.push_back(std::move(it->second));
      }
    }
  }
}


std::vector<int> collect_fluid_graph_nodes(ComMod& com_mod, const int fluid_domain,
    const ifemCouplingType& row, std::vector<std::vector<std::vector<int>>>& fluid_mesh_neighbors,
    std::vector<int>& fluid_mesh_neighbors_built)
{
  const int fluid_mesh_id = row.fluidMesh;
  const auto& fluid_mesh = com_mod.msh[fluid_mesh_id];
  std::vector<int> graph_nodes;

  if (fluid_mesh_neighbors_built[fluid_mesh_id] == 0) {
    std::vector<std::vector<int>> node_to_elements(com_mod.tnNo);
    fluid_mesh_neighbors[fluid_mesh_id].resize(fluid_mesh.nEl);

    for (int e = 0; e < fluid_mesh.nEl; e++) {
      if (fluid_mesh.eId.size() == 0 || !utils::btest(fluid_mesh.eId(e), fluid_domain)) {
        continue;
      }
      for (int a = 0; a < fluid_mesh.eNoN; a++) {
        node_to_elements[fluid_mesh.IEN(a,e)].push_back(e);
      }
    }

    for (int e = 0; e < fluid_mesh.nEl; e++) {
      if (fluid_mesh.eId.size() == 0 || !utils::btest(fluid_mesh.eId(e), fluid_domain)) {
        continue;
      }
      for (int a = 0; a < fluid_mesh.eNoN; a++) {
        const int fluid_node = fluid_mesh.IEN(a,e);
        for (const int neighbor : node_to_elements[fluid_node]) {
          if (neighbor != e &&
              std::find(fluid_mesh_neighbors[fluid_mesh_id][e].begin(),
                  fluid_mesh_neighbors[fluid_mesh_id][e].end(), neighbor) ==
                  fluid_mesh_neighbors[fluid_mesh_id][e].end()) {
            fluid_mesh_neighbors[fluid_mesh_id][e].push_back(neighbor);
          }
        }
      }
    }

    fluid_mesh_neighbors_built[fluid_mesh_id] = 1;
  }

  std::vector<int> frontier{row.fluidElem};
  std::vector<int> visited(fluid_mesh.nEl, 0);
  visited[row.fluidElem] = 1;

  for (int layer = 0; layer <= IFEM_GRAPH_ELEMENT_RING_LAYERS && !frontier.empty(); layer++) {
    std::vector<int> next_frontier;

    for (const int e : frontier) {
      for (int a = 0; a < fluid_mesh.eNoN; a++) {
        const int fluid_node = fluid_mesh.IEN(a,e);
        if (std::find(graph_nodes.begin(), graph_nodes.end(), fluid_node) == graph_nodes.end()) {
          graph_nodes.push_back(fluid_node);
        }
      }

      if (layer == IFEM_GRAPH_ELEMENT_RING_LAYERS) {
        continue;
      }

      for (const int neighbor : fluid_mesh_neighbors[fluid_mesh_id][e]) {
        if (visited[neighbor] == 0) {
          visited[neighbor] = 1;
          next_frontier.push_back(neighbor);
        }
      }
    }

    frontier = std::move(next_frontier);
  }

  return graph_nodes;
}


void add_ifem_graph_entries(ComMod& com_mod, const std::vector<std::vector<int>>& supports,
    const std::vector<int>& owned_rows, int& mnnzeic, Array<int>& uInd)
{
  // The supports of an element's nodes overlap, so add each (row, column)
  // pair once, with columns in increasing order.
  std::vector<int> rows, columns;
  for (int a = 0; a < supports.size(); a++) {
    if (owned_rows[a] != 0) {
      rows.insert(rows.end(), supports[a].begin(), supports[a].end());
    }
    columns.insert(columns.end(), supports[a].begin(), supports[a].end());
  }
  if (rows.empty()) {
    return;
  }
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  std::sort(columns.begin(), columns.end());
  columns.erase(std::unique(columns.begin(), columns.end()), columns.end());

  for (const int fluid_A : rows) {
    for (const int fluid_B : columns) {
      lhsa_ns::add_col(com_mod.tnNo, fluid_A, fluid_B, mnnzeic, uInd);
    }
  }
}


void add_ifem_graph_entries(ComMod& com_mod, const std::vector<std::vector<int>>& supports,
    int& mnnzeic, Array<int>& uInd)
{
  std::vector<int> owned_rows(supports.size(), 1);
  add_ifem_graph_entries(com_mod, supports, owned_rows, mnnzeic, uInd);
}


std::vector<int> map_support_to_matrix_columns(MatrixColumns& columns,
    const std::vector<int>& global_support)
{
  std::vector<int> support;
  support.reserve(global_support.size());

  for (const int global_node : global_support) {
    support.push_back(columns.column(global_node));
  }

  return support;
}


std::vector<int> unique_fluid_owners(const std::vector<const ifemCouplingType*>& rows)
{
  std::vector<int> owners;
  for (const auto* row : rows) {
    if (std::find(owners.begin(), owners.end(), row->fluidElemOwnerRank) == owners.end()) {
      owners.push_back(row->fluidElemOwnerRank);
    }
  }
  return owners;
}


void add_remote_ifem_graph_entries(ComMod& com_mod, MatrixColumns& columns,
    const int solid_domain,
    const std::unordered_map<int, std::vector<int>>& remote_graph_nodes,
    int& mnnzeic, Array<int>& uInd)
{
  auto& ib_data = com_mod.ib;
  const int rank = com_mod.cm.idcm();
  std::vector<int> local_records;

  for (const auto& ib_mesh : ib_data.msh) {
    if (!mesh_has_domain(ib_mesh, solid_domain)) {
      continue;
    }

    for (int e = 0; e < ib_mesh.nEl; e++) {
      std::vector<const ifemCouplingType*> rows;
      rows.reserve(ib_mesh.eNoN);

      for (int a = 0; a < ib_mesh.eNoN; a++) {
        const int ib_node = ib_mesh.IEN(a,e);
        rows.push_back(&ib_data.ifemCoupling[ib_node]);
      }

      for (const int fluid_owner : unique_fluid_owners(rows)) {
        if (fluid_owner < 0 || fluid_owner == rank) {
          continue;
        }

        local_records.push_back(fluid_owner);
        local_records.push_back(ib_mesh.eNoN);
        for (const auto* row : rows) {
          local_records.push_back(row->ibGlobalNode);
          local_records.push_back(row->fluidElemOwnerRank);
          local_records.push_back(row->fluidGlobalNodes.size());
          for (int n = 0; n < row->fluidGlobalNodes.size(); n++) {
            local_records.push_back(row->fluidGlobalNodes(n));
          }
        }
      }
    }
  }

  // Each record goes only to the fluid rank that owns it.
  std::vector<int> records;
  std::vector<double> no_values;
  send_ifem_records_to_owners(com_mod, local_records, {},
      [](int, int) { return 0; }, records, no_values);

  int pos = 0;
  while (pos < records.size()) {
    const int fluid_owner = records[pos++];
    const int eNoN = records[pos++];
    std::vector<int> ib_global_nodes(eNoN);
    std::vector<int> row_owners(eNoN);
    std::vector<std::vector<int>> global_supports(eNoN);
    for (int a = 0; a < eNoN; a++) {
      ib_global_nodes[a] = records[pos++];
      row_owners[a] = records[pos++];
      const int n_support = records[pos++];
      global_supports[a].resize(n_support);
      for (int n = 0; n < n_support; n++) {
        global_supports[a][n] = records[pos++];
      }
    }

    if (fluid_owner != rank) {
      continue;
    }

    std::vector<std::vector<int>> supports;
    std::vector<int> owned_rows(eNoN, 0);
    supports.reserve(eNoN);
    for (int a = 0; a < eNoN; a++) {
      // Only rows whose trace the sending solid rank selected on this rank are
      // owned here. Another solid copy of the same node may have selected this
      // rank too, but that does not make this rank the owner for this element.
      if (row_owners[a] == rank) {
        const auto it = remote_graph_nodes.find(ib_global_nodes[a]);
        if (it == remote_graph_nodes.end()) {
          throw std::runtime_error("[ib::add_remote_ifem_graph_entries] Missing remote IFEM "
              "trace for immersed node " + std::to_string(ib_global_nodes[a]) + ".");
        }
        owned_rows[a] = 1;
        supports.push_back(it->second);
        continue;
      }

      supports.push_back(map_support_to_matrix_columns(columns, global_supports[a]));
    }

    add_ifem_graph_entries(com_mod, supports, owned_rows, mnnzeic, uInd);
  }
}


/// @brief For each local fluid node, the other ranks that hold it.
///
/// Built once: each rank sends its global node numbers to a home rank (the
/// number modulo the rank count), and each home rank sends back who else sent
/// the same numbers.
const std::vector<std::vector<int>>& fluid_node_sharers(ComMod& com_mod)
{
  auto& ib_data = com_mod.ib;
  if (ib_data.fluidNodeSharersBuilt &&
      ib_data.fluidNodeSharers.size() == static_cast<std::size_t>(com_mod.tnNo)) {
    return ib_data.fluidNodeSharers;
  }

  const int nTasks = com_mod.cm.np();
  const int tnNo = com_mod.tnNo;
  std::vector<std::vector<int>> to_home(nTasks);
  for (int a = 0; a < tnNo; a++) {
    const int global = com_mod.ltg(a);
    to_home[global % nTasks].push_back(global);
  }
  const auto at_home = exchange_with_ranks(com_mod, to_home, cm_mod::mpint);

  std::unordered_map<int,std::vector<int>> holders;
  for (int r = 0; r < nTasks; r++) {
    for (const int global : at_home[r]) {
      holders[global].push_back(r);
    }
  }

  // Reply with, for each number received from r, the count and the other holders.
  std::vector<std::vector<int>> replies(nTasks);
  for (int r = 0; r < nTasks; r++) {
    for (const int global : at_home[r]) {
      const auto& h = holders.at(global);
      replies[r].push_back(static_cast<int>(h.size()) - 1);
      for (const int other : h) {
        if (other != r) {
          replies[r].push_back(other);
        }
      }
    }
  }
  const auto answers = exchange_with_ranks(com_mod, replies, cm_mod::mpint);

  ib_data.fluidNodeSharers.assign(tnNo, {});
  std::vector<int> pos(nTasks, 0);
  for (int a = 0; a < tnNo; a++) {
    const int home = com_mod.ltg(a) % nTasks;
    const auto& answer = answers[home];
    const int n = answer[pos[home]++];
    ib_data.fluidNodeSharers[a].assign(answer.begin() + pos[home], answer.begin() + pos[home] + n);
    pos[home] += n;
  }
  ib_data.fluidNodeSharersBuilt = true;
  return ib_data.fluidNodeSharers;
}


/// @brief Number of ints in the exact-graph record that starts at records[pos].
///
/// A record is eNoN followed, for each element node, by (fluid element owner
/// rank, support size, support nodes).
int exact_record_length(const std::vector<int>& records, const int pos)
{
  const int eNoN = records[pos];
  int length = 1;
  for (int a = 0; a < eNoN; a++) {
    length += 2 + records[pos + length + 1];
  }
  return length;
}


void add_exact_ifem_graph_entries(ComMod& com_mod, MatrixColumns& columns,
    const int solid_domain, int& mnnzeic, Array<int>& uInd)
{
  auto& ib_data = com_mod.ib;
  std::vector<int> local_records;

  for (const auto& ib_mesh : ib_data.msh) {
    if (!mesh_has_domain(ib_mesh, solid_domain)) {
      continue;
    }

    for (int e = 0; e < ib_mesh.nEl; e++) {
      local_records.push_back(ib_mesh.eNoN);
      for (int a = 0; a < ib_mesh.eNoN; a++) {
        const auto& row = ib_data.ifemCoupling[ib_mesh.IEN(a,e)];
        local_records.push_back(row.fluidElemOwnerRank);
        local_records.push_back(row.fluidGlobalNodes.size());
        for (int n = 0; n < row.fluidGlobalNodes.size(); n++) {
          local_records.push_back(row.fluidGlobalNodes(n));
        }
      }
    }
  }

  // Each rank adds the rows it holds, so a record goes to every rank holding a
  // node of its supports. A support lies in one fluid element, so that
  // element's owner holds it and knows its other holders: send each record to
  // the owners first, and let them pass it on.
  const int nTasks = com_mod.cm.np();
  const int rank = com_mod.cm.idcm();
  const auto& sharers = fluid_node_sharers(com_mod);
  std::vector<std::vector<int>> to_owners(nTasks);
  int pos = 0;
  int record_id = 0;
  while (pos < static_cast<int>(local_records.size())) {
    const int length = exact_record_length(local_records, pos);
    std::vector<int> owners;
    for (int k = pos + 1, a = 0; a < local_records[pos]; a++) {
      const int owner = local_records[k];
      if (local_records[k + 1] > 0 && std::find(owners.begin(), owners.end(), owner) == owners.end()) {
        owners.push_back(owner);
      }
      k += 2 + local_records[k + 1];
    }
    for (const int owner : owners) {
      to_owners[owner].push_back(rank);
      to_owners[owner].push_back(record_id);
      to_owners[owner].insert(to_owners[owner].end(), local_records.begin() + pos,
          local_records.begin() + pos + length);
    }
    pos += length;
    record_id++;
  }
  const auto at_owners = exchange_with_ranks(com_mod, to_owners, cm_mod::mpint);

  std::vector<std::vector<int>> to_holders(nTasks);
  for (const auto& from_rank : at_owners) {
    int p = 0;
    while (p < static_cast<int>(from_rank.size())) {
      const int length = 2 + exact_record_length(from_rank, p + 2);
      std::vector<int> holders{rank};
      for (int k = p + 3, a = 0; a < from_rank[p + 2]; a++) {
        const int owner = from_rank[k];
        const int n_support = from_rank[k + 1];
        if (owner == rank) {
          for (int n = 0; n < n_support; n++) {
            const int local = columns.local_node(from_rank[k + 2 + n]);
            if (local < 0) {
              throw std::runtime_error("[ib::add_exact_ifem_graph_entries] Fluid element owner "
                  "does not hold support node " + std::to_string(from_rank[k + 2 + n]) + ".");
            }
            for (const int r : sharers[local]) {
              if (std::find(holders.begin(), holders.end(), r) == holders.end()) {
                holders.push_back(r);
              }
            }
          }
        }
        k += 2 + n_support;
      }
      for (const int r : holders) {
        to_holders[r].insert(to_holders[r].end(), from_rank.begin() + p, from_rank.begin() + p + length);
      }
      p += length;
    }
  }
  const auto at_holders = exchange_with_ranks(com_mod, to_holders, cm_mod::mpint);

  // A record can arrive from several owners; keep one copy. Adding them in
  // (sending rank, element) order registers column-only ghosts in the order an
  // all-gather would.
  std::map<std::pair<int,int>,std::vector<int>> received;
  for (const auto& from_rank : at_holders) {
    int p = 0;
    while (p < static_cast<int>(from_rank.size())) {
      const int length = 2 + exact_record_length(from_rank, p + 2);
      received.emplace(std::make_pair(from_rank[p], from_rank[p + 1]),
          std::vector<int>(from_rank.begin() + p + 2, from_rank.begin() + p + length));
      p += length;
    }
  }

  for (const auto& entry : received) {
    const auto& records = entry.second;
    pos = 0;
    const int eNoN = records[pos++];
    std::vector<std::vector<int>> global_supports(eNoN);
    for (int a = 0; a < eNoN; a++) {
      pos++;
      const int n_support = records[pos++];
      global_supports[a].resize(n_support);
      for (int n = 0; n < n_support; n++) {
        global_supports[a][n] = records[pos++];
      }
    }

    for (const auto& global_support_a : global_supports) {
      for (const int global_a : global_support_a) {
        const int local_a = columns.local_node(global_a);
        if (local_a < 0) {
          continue;
        }

        for (const auto& global_support_b : global_supports) {
          for (const int global_b : global_support_b) {
            const int column_b = columns.column(global_b);
            lhsa_ns::add_col(com_mod.tnNo, local_a, column_b, mnnzeic, uInd);
          }
        }
      }
    }
  }
}


// Apply only the trace selected by the receiving solid copy. A node on a
// partition boundary can have several valid point-location responses.
void project_remote_fluid_field_to_solid(ComMod& com_mod, const Array<double>& field,
    Array<double>& projected)
{
  auto& ib_data = com_mod.ib;
  const int nsd = com_mod.nsd;
  // Send each remote row's value only to the rank that asked for that row.
  const int nTasks = com_mod.cm.np();
  std::vector<std::vector<int>> send_meta(nTasks);
  std::vector<std::vector<double>> send_values(nTasks);
  for (const auto& row : ib_data.ifemRemoteCoupling) {
    if (row.solidRank < 0 || row.solidRank >= nTasks) {
      throw std::runtime_error("[ib] Remote IFEM trace for immersed node " +
          std::to_string(row.ibGlobalNode) + " has no requesting rank.");
    }
    auto& local_meta = send_meta[row.solidRank];
    local_meta.push_back(row.ibGlobalNode);
    local_meta.push_back(row.fluidMesh);
    local_meta.push_back(row.fluidElemOwnerRank);
    local_meta.push_back(row.fluidElemGlobal);
    for (int i = 0; i < nsd; i++) {
      double value = 0.0;
      for (int a = 0; a < row.fluidNodes.size(); a++) {
        value += row.N(a) * field(i,row.fluidNodes(a));
      }
      send_values[row.solidRank].push_back(value);
    }
  }
  std::vector<int> meta;
  std::vector<double> values;
  const auto by_source_meta = exchange_with_ranks(com_mod, send_meta, cm_mod::mpint);
  const auto by_source_values = exchange_with_ranks(com_mod, send_values, cm_mod::mpreal);
  for (int r = 0; r < nTasks; r++) {
    meta.insert(meta.end(), by_source_meta[r].begin(), by_source_meta[r].end());
    values.insert(values.end(), by_source_values[r].begin(), by_source_values[r].end());
  }
  std::unordered_map<int, int> local_ib_nodes;
  for (int a = 0; a < ib_data.tnNo; a++) {
    local_ib_nodes[ib_data.ifemCoupling[a].ibGlobalNode] = a;
  }
  std::vector<int> received(ib_data.tnNo, 0);
  for (int r = 0; r < meta.size() / 4; r++) {
    const auto it = local_ib_nodes.find(meta[4*r]);
    if (it == local_ib_nodes.end()) {
      continue;
    }
    const auto& row = ib_data.ifemCoupling[it->second];
    if (row.fluidElemOwnerRank == com_mod.cm.idcm() ||
        row.fluidMesh != meta[4*r + 1] ||
        row.fluidElemOwnerRank != meta[4*r + 2] ||
        row.fluidElemGlobal != meta[4*r + 3]) {
      continue;
    }
    for (int i = 0; i < nsd; i++) {
      projected(i,it->second) = values[nsd*r + i];
    }
    received[it->second] = 1;
  }
  for (const auto& row : ib_data.ifemCoupling) {
    if (row.fluidElemOwnerRank >= 0 && row.fluidElemOwnerRank != com_mod.cm.idcm() &&
        received[row.ibNode] == 0) {
      throw std::runtime_error("[ib] Missing remote projection for selected IFEM trace at node " +
          std::to_string(row.ibGlobalNode) + ".");
    }
  }
}

void project_remote_fluid_state_to_solid(ComMod& com_mod, const Array<double>& Ag,
    const Array<double>& Yg)
{
  project_remote_fluid_field_to_solid(com_mod, Ag, com_mod.ib.Auk);
  project_remote_fluid_field_to_solid(com_mod, Yg, com_mod.ib.Yb);
}


int find_sparse_matrix_entry(const ComMod& com_mod, const int row_node, const int col_node)
{
  int left = com_mod.rowPtr(row_node);
  int right = com_mod.rowPtr(row_node + 1) - 1;

  while (left <= right) {
    const int candidate = (left + right) / 2;
    if (com_mod.colPtr(candidate) == col_node) {
      return candidate;
    }
    if (com_mod.colPtr(candidate) < col_node) {
      left = candidate + 1;
    } else {
      right = candidate - 1;
    }
  }

  return -1;
}


void add_ifem_spread_to_fluid(ComMod& com_mod, const std::vector<const ifemCouplingType*>& rows,
    const std::vector<int>& owned_rows, const Array<double>& lR, const Array3<double>& lK)
{
  const int nsd = com_mod.nsd;
  const int dof = com_mod.dof;
  const int eNoN = static_cast<int>(rows.size());

  for (int a = 0; a < eNoN; a++) {
    if (owned_rows[a] == 0) {
      continue;
    }

    const auto& row_a = *rows[a];

    for (int A = 0; A < row_a.fluidNodes.size(); A++) {
      const int fluid_A = row_a.fluidNodes(A);
      const double NA = row_a.N(A);

      for (int i = 0; i < nsd; i++) {
        com_mod.R(i,fluid_A) += NA * lR(i,a);
      }

      for (int b = 0; b < eNoN; b++) {
        const auto& row_b = *rows[b];

        for (int B = 0; B < row_b.fluidNodes.size(); B++) {
          const int fluid_B = row_b.fluidNodes(B);
          const double NB = row_b.N(B);
          const int matrix_ptr = find_sparse_matrix_entry(com_mod, fluid_A, fluid_B);

          if (matrix_ptr < 0) {
            throw std::runtime_error("[ib::construct_immersed_fsi] Missing sparse matrix entry "
                "for IFEM projected tangent: row=" + std::to_string(fluid_A) +
                ", column=" + std::to_string(fluid_B) +
                ", local_nodes=" + std::to_string(com_mod.tnNo) +
                ", remote_columns=" +
                std::to_string(com_mod.ifemColumnGlobalNodes.size()) + ".");
          }

          for (int j = 0; j < nsd; j++) {
            for (int i = 0; i < nsd; i++) {
              com_mod.Val(i + j*dof,matrix_ptr) += NA * lK(i + j*dof,a,b) * NB;
            }
          }
        }
      }
    }
  }
}


void add_ifem_spread_to_fluid(ComMod& com_mod, const std::vector<const ifemCouplingType*>& rows,
    const Array<double>& lR, const Array3<double>& lK)
{
  std::vector<int> owned_rows(rows.size(), 1);
  add_ifem_spread_to_fluid(com_mod, rows, owned_rows, lR, lK);
}


ifemCouplingType make_column_row_on_rank(MatrixColumns& columns, const ifemCouplingType& row)
{
  ifemCouplingType local_row = row;
  local_row.fluidNodes.resize(row.fluidGlobalNodes.size());
  local_row.fluidLocalNodes.resize(row.fluidGlobalNodes.size());
  for (int a = 0; a < row.fluidGlobalNodes.size(); a++) {
    const int column = columns.column(row.fluidGlobalNodes(a));
    local_row.fluidNodes(a) = column;
    local_row.fluidLocalNodes(a) = column;
  }

  return local_row;
}


void add_remote_ifem_spread_to_fluid(ComMod& com_mod, MatrixColumns& columns,
    const std::vector<int>& local_meta, const std::vector<double>& local_values)
{
  auto& ib_data = com_mod.ib;
  const int rank = com_mod.cm.idcm();
  const int nsd = com_mod.nsd;
  const int dof = com_mod.dof;

  std::unordered_map<int, const ifemCouplingType*> remote_rows;
  for (const auto& row : ib_data.ifemRemoteCoupling) {
    remote_rows[row.ibGlobalNode] = &row;
  }

  // Each element's residual and tangent go only to the fluid rank that owns them.
  std::vector<int> meta;
  std::vector<double> values;
  send_ifem_records_to_owners(com_mod, local_meta, local_values,
      [nsd](int eNoN, int n_shape_values) {
        return n_shape_values + nsd*eNoN + nsd*nsd*eNoN*eNoN;
      }, meta, values);

  int meta_pos = 0;
  int value_pos = 0;
  while (meta_pos < meta.size()) {
    const int fluid_owner = meta[meta_pos++];
    const int eNoN = meta[meta_pos++];
    std::vector<int> ib_global_nodes(eNoN);
    std::vector<int> row_owners(eNoN);
    std::vector<std::vector<int>> global_supports(eNoN);
    int n_shape_values = 0;
    for (int a = 0; a < eNoN; a++) {
      ib_global_nodes[a] = meta[meta_pos++];
      row_owners[a] = meta[meta_pos++];
      const int n_support = meta[meta_pos++];
      n_shape_values += n_support;
      global_supports[a].resize(n_support);
      for (int n = 0; n < n_support; n++) {
        global_supports[a][n] = meta[meta_pos++];
      }
    }

    const int n_values = n_shape_values + nsd*eNoN + nsd*nsd*eNoN*eNoN;
    if (fluid_owner != rank) {
      value_pos += n_values;
      continue;
    }

    std::vector<std::vector<double>> shape_values(eNoN);
    for (int a = 0; a < eNoN; a++) {
      shape_values[a].resize(global_supports[a].size());
      for (int n = 0; n < global_supports[a].size(); n++) {
        shape_values[a][n] = values[value_pos++];
      }
    }

    std::vector<ifemCouplingType> column_rows(eNoN);
    std::vector<const ifemCouplingType*> rows(eNoN, nullptr);
    std::vector<int> owned_rows(eNoN, 0);
    for (int a = 0; a < eNoN; a++) {
      const int ib_global_node = ib_global_nodes[a];
      // Add a row's contribution here only if the sending solid rank selected
      // this rank's trace for it; otherwise the rank it did select adds it.
      // Keying on the node alone would let a trace found for another solid
      // copy of the node make two ranks add the same contribution.
      if (row_owners[a] == rank) {
        const auto it = remote_rows.find(ib_global_node);
        if (it == remote_rows.end()) {
          throw std::runtime_error("[ib::add_remote_ifem_spread_to_fluid] Missing remote IFEM "
              "trace for immersed node " + std::to_string(ib_global_node) + ".");
        }
        owned_rows[a] = 1;
        rows[a] = it->second;
        continue;
      }

      auto& row = column_rows[a];
      row.ibGlobalNode = ib_global_node;
      row.fluidNodes.resize(global_supports[a].size());
      row.fluidLocalNodes.resize(global_supports[a].size());
      row.fluidGlobalNodes.resize(global_supports[a].size());
      row.N.resize(global_supports[a].size());
      for (int n = 0; n < global_supports[a].size(); n++) {
        const int column = columns.column(global_supports[a][n]);
        row.fluidNodes(n) = column;
        row.fluidLocalNodes(n) = column;
        row.fluidGlobalNodes(n) = global_supports[a][n];
        row.N(n) = shape_values[a][n];
      }
      rows[a] = &row;
    }

    Array<double> lR(nsd,eNoN);
    Array3<double> lK(dof*dof,eNoN,eNoN);
    lR = 0.0;
    lK = 0.0;

    for (int a = 0; a < eNoN; a++) {
      for (int i = 0; i < nsd; i++) {
        lR(i,a) = values[value_pos++];
      }
    }
    for (int b = 0; b < eNoN; b++) {
      for (int a = 0; a < eNoN; a++) {
        for (int j = 0; j < nsd; j++) {
          for (int i = 0; i < nsd; i++) {
            lK(i + j*dof,a,b) = values[value_pos++];
          }
        }
      }
    }

    add_ifem_spread_to_fluid(com_mod, rows, owned_rows, lR, lK);
  }
}


/// @brief Fluid properties of the background domain that the immersed solid
/// weak form subtracts for the artificial fluid in the overlap.
struct ArtificialFluid
{
  const dmnType* domain = nullptr;
  double density = 0.0;
};

ArtificialFluid find_artificial_fluid(const eqType& eq, const int fluid_domain)
{
  ArtificialFluid fluid;
  for (int iDmn = 0; iDmn < eq.nDmn; iDmn++) {
    const auto& dmn = eq.dmn[iDmn];
    if (dmn.Id == fluid_domain && dmn.phys == consts::EquationType::phys_fluid) {
      fluid.domain = &dmn;
      fluid.density = dmn.prop.at(consts::PhysicalPropertyType::fluid_density);
      return fluid;
    }
  }
  throw std::runtime_error("[ib::construct_immersed_fsi] No fluid domain with id " +
      std::to_string(fluid_domain) + " was found for the immersed method.");
}

/// @brief Subtract the work of the artificial fluid in the overlap from the
/// immersed solid residual and tangent at one quadrature point (Eq. 6 of
/// Black et al., Eng. Comput. 2026):
///
///   - int_{Omega_t} w . rho_f (a - f) dOmega
///   - int_{Omega_t} 2 mu_f eps(w) : eps(v) dOmega
///
/// struct_2d/3d have already added rho_s (a - f) and the solid stress, so
/// together the inertia uses rho_s - rho_f. The integrals are over the current
/// configuration: the reference weight w is scaled by J. The tangent is taken
/// with respect to the acceleration, like struct_2d/3d (am for the inertia,
/// af*gam*dt for the velocity); the dependence of J, the spatial gradients and
/// a non-Newtonian viscosity on the unknowns is left out of the tangent.
///
/// Nx holds the shape function gradients in the mesh configuration, and al, yl
/// and dl the nodal acceleration, velocity and displacement (rows 0..nsd-1).
void subtract_artificial_fluid(const ComMod& com_mod, const ArtificialFluid& fluid,
    const int eNoN, const double w, const Vector<double>& N, const Array<double>& Nx,
    const Array<double>& al, const Array<double>& yl, const Array<double>& dl,
    const Array<double>& bfl, Array<double>& lR, Array3<double>& lK)
{
  using namespace consts;

  const int nsd = com_mod.nsd;
  const int dof = com_mod.dof;
  const auto& eq = com_mod.eq[com_mod.cEq];
  const auto& solid = eq.dmn[com_mod.cDmn];
  const double dt = com_mod.dt;
  const double am = eq.am;
  const double afv = eq.af * eq.gam * dt;
  const double rho_f = fluid.density;

  // Deformation gradient from the mesh configuration, its determinant and
  // the spatial shape function gradients grad_x(N_a) = F^{-T} Grad(N_a)
  Eigen::MatrixXd F = Eigen::MatrixXd::Identity(nsd, nsd);
  for (int a = 0; a < eNoN; a++) {
    for (int i = 0; i < nsd; i++) {
      for (int j = 0; j < nsd; j++) {
        F(i,j) += dl(i,a) * Nx(j,a);
      }
    }
  }
  const double J = F.determinant();
  if (J <= 0.0) {
    throw std::runtime_error("[ib::construct_immersed_fsi] Non-positive Jacobian of the "
        "immersed solid deformation.");
  }
  const Eigen::MatrixXd FinvT = F.inverse().transpose();
  Eigen::MatrixXd gx(nsd, eNoN);
  for (int a = 0; a < eNoN; a++) {
    Eigen::VectorXd g(nsd);
    for (int i = 0; i < nsd; i++) {
      g(i) = Nx(i,a);
    }
    gx.col(a) = FinvT * g;
  }
  const double wJ = w * J;

  // Acceleration minus body force, with the same body force as struct_2d/3d:
  // nodal Bf interpolated, plus the solid domain's constant f_x, f_y, f_z
  const PhysicalPropertyType body_force[3] = {PhysicalPropertyType::f_x,
      PhysicalPropertyType::f_y, PhysicalPropertyType::f_z};
  Eigen::VectorXd ud = Eigen::VectorXd::Zero(nsd);
  for (int i = 0; i < nsd; i++) {
    for (int a = 0; a < eNoN; a++) {
      ud(i) += N(a) * (al(i,a) - bfl(i,a));
    }
    const auto it = solid.prop.find(body_force[i]);
    if (it != solid.prop.end()) {
      ud(i) -= it->second;
    }
  }

  // Spatial velocity gradient vx(i,j) = dv_i/dx_j and strain rate 2 eps
  Eigen::MatrixXd vx = Eigen::MatrixXd::Zero(nsd, nsd);
  for (int a = 0; a < eNoN; a++) {
    for (int i = 0; i < nsd; i++) {
      for (int j = 0; j < nsd; j++) {
        vx(i,j) += yl(i,a) * gx(j,a);
      }
    }
  }
  const Eigen::MatrixXd eps2 = vx + vx.transpose();

  // Viscosity from the fluid domain's model at the shear rate
  // gamma = sqrt(0.5 * (2 eps) : (2 eps)), as in the fluid assembly
  double gamma = std::sqrt(0.5 * eps2.cwiseProduct(eps2).sum());
  double mu = 0.0, mu_s = 0.0, mu_x = 0.0;
  fluid::get_viscosity(com_mod, *fluid.domain, gamma, mu, mu_s, mu_x);

  for (int a = 0; a < eNoN; a++) {
    for (int i = 0; i < nsd; i++) {
      double viscous = 0.0;
      for (int j = 0; j < nsd; j++) {
        viscous += eps2(i,j) * gx(j,a);
      }
      lR(i,a) -= wJ * (rho_f * N(a) * ud(i) + mu * viscous);
    }
  }

  for (int b = 0; b < eNoN; b++) {
    for (int a = 0; a < eNoN; a++) {
      const double mass = am * rho_f * N(a) * N(b);
      const double gagb = gx.col(a).dot(gx.col(b));
      for (int i = 0; i < nsd; i++) {
        for (int k = 0; k < nsd; k++) {
          // d(2 eps_ij)/dv_bk grad_j N_a = delta_ik grad N_a . grad N_b
          //                               + grad_k N_a grad_i N_b
          double value = afv * mu * gx(k,a) * gx(i,b);
          if (i == k) {
            value += mass + afv * mu * gagb;
          }
          lK(i*dof + k,a,b) -= wJ * value;
        }
      }
    }
  }
}


void project_remote_fluid_increment_to_solid(ComMod& com_mod, const Array<double>& fluid_increment)
{
  auto& ib_data = com_mod.ib;
  Array<double> projected(com_mod.nsd, ib_data.tnNo);
  projected = 0.0;
  project_remote_fluid_field_to_solid(com_mod, fluid_increment, projected);
  for (const auto& row : ib_data.ifemCoupling) {
    if (row.fluidElemOwnerRank == com_mod.cm.idcm()) {
      continue;
    }
    for (int i = 0; i < com_mod.nsd; i++) {
      com_mod.R(i,ib_data.gN(row.ibNode)) = projected(i,row.ibNode);
    }
  }
}

}


/// @brief Replace immersed solid rows in the reduced linear system with identity rows.
void apply_ifem_reduced_solid_rows(ComMod& com_mod)
{
  const auto& ib_data = com_mod.ib;
  const int dof = com_mod.dof;
  auto& R = com_mod.R;
  auto& Val = com_mod.Val;

  // Solid increments are not solved directly; they are recovered from the
  // background-fluid increment after the linear solve.
  for (int a = 0; a < ib_data.tnNo; a++) {
    const int row_node = ib_data.gN(a);

    for (int i = 0; i < dof; i++) {
      R(i,row_node) = 0.0;
    }

    bool found_diagonal = false;
    for (int ptr = com_mod.rowPtr(row_node); ptr < com_mod.rowPtr(row_node + 1); ptr++) {
      const bool diagonal = com_mod.colPtr(ptr) == row_node;
      found_diagonal = found_diagonal || diagonal;

      for (int j = 0; j < dof; j++) {
        for (int i = 0; i < dof; i++) {
          Val(i + j*dof,ptr) = 0.0;
        }
      }

      if (diagonal) {
        for (int i = 0; i < dof; i++) {
          Val(i + i*dof,ptr) = 1.0;
        }
      }
    }

    if (!found_diagonal) {
      throw std::runtime_error("[ib::apply_ifem_reduced_solid_rows] Missing diagonal sparse entry for immersed solid row " +
          std::to_string(row_node) + ".");
    }
  }
}


/// @brief Project the solved background-fluid increment to immersed solid nodes.
void project_fluid_increment_to_solid(ComMod& com_mod)
{
  auto& ib_data = com_mod.ib;
  const int nsd = com_mod.nsd;
  const int dof = com_mod.dof;
  const Array<double> fluid_increment = com_mod.R;

  for (int a = 0; a < ib_data.tnNo; a++) {
    const int solid_node = ib_data.gN(a);
    for (int i = 0; i < dof; i++) {
      com_mod.R(i,solid_node) = 0.0;
    }
  }

  for (const auto& row : ib_data.ifemCoupling) {
    if (row.fluidElemOwnerRank != com_mod.cm.idcm()) {
      continue;
    }

    const int solid_node = ib_data.gN(row.ibNode);

    for (int a = 0; a < row.fluidNodes.size(); a++) {
      const int fluid_node = row.fluidNodes(a);
      const double Na = row.N(a);
      for (int i = 0; i < nsd; i++) {
        com_mod.R(i,solid_node) += Na * fluid_increment(i,fluid_node);
      }
    }
  }

  if (!com_mod.cm.seq()) {
    project_remote_fluid_increment_to_solid(com_mod, fluid_increment);
  }

  // Prescribed components keep the motion set_bc_dir gave them.
  build_solid_dirichlet_mask(com_mod);
  for (int a = 0; a < ib_data.tnNo; a++) {
    for (int i = 0; i < nsd; i++) {
      if (solid_dirichlet(ib_data, i, a)) {
        com_mod.R(i,ib_data.gN(a)) = 0.0;
      }
    }
  }
}


/// @brief Build background-fluid interpolation rows for all immersed solid nodes.
void build_coupling_rows(ComMod& com_mod, const int fluid_domain, const std::string& caller)
{
  auto& ib_data = com_mod.ib;
  ib_data.ifemCoupling.resize(ib_data.tnNo);
  ib_data.ifemRemoteCoupling.clear();
  build_fluid_element_grid(com_mod, fluid_domain);

  int missed_nodes = 0;
  int first_missed_node = -1;

  for (int a = 0; a < ib_data.tnNo; a++) {
    auto& row = ib_data.ifemCoupling[a];
    row.ibNode = a;
    row.ibGlobalNode = local_to_global_node(com_mod, ib_data.gN(a));

    Vector<double> x(com_mod.nsd);
    for (int i = 0; i < com_mod.nsd; i++) {
      x(i) = ib_data.x(i,a) + ib_data.Ubk(i,a);
    }
    if (locate_background_fluid_trace(com_mod, x, fluid_domain, row)) {
      continue;
    }

    clear_fluid_trace_nodes(row);
    missed_nodes++;
    if (first_missed_node < 0) {
      first_missed_node = a;
    }
  }

  if (!com_mod.cm.seq()) {
    int global_missed_nodes = 0;
    MPI_Allreduce(&missed_nodes, &global_missed_nodes, 1, cm_mod::mpint, MPI_SUM, com_mod.cm.com());

    if (global_missed_nodes != 0) {
      resolve_missed_coupling_rows_parallel(com_mod, fluid_domain);
    }

    missed_nodes = 0;
    first_missed_node = -1;
    for (int a = 0; a < ib_data.tnNo; a++) {
      if (ib_data.ifemCoupling[a].fluidElemOwnerRank >= 0) {
        continue;
      }
      missed_nodes++;
      if (first_missed_node < 0) {
        first_missed_node = a;
      }
    }
  }

  if (missed_nodes != 0) {
    const int ib_node = first_missed_node;
    const auto& row = ib_data.ifemCoupling[ib_node];

    Vector<double> x(com_mod.nsd);
    for (int i = 0; i < com_mod.nsd; i++) {
      x(i) = ib_data.x(i,ib_node) + ib_data.Ubk(i,ib_node);
    }

    std::vector<double> fluid_min(com_mod.nsd, std::numeric_limits<double>::max());
    std::vector<double> fluid_max(com_mod.nsd, -std::numeric_limits<double>::max());
    int fluid_elements = 0;
    int nearest_mesh = -1;
    int nearest_elem = -1;
    double nearest_dist2 = std::numeric_limits<double>::max();
    std::vector<double> nearest_min(com_mod.nsd, 0.0);
    std::vector<double> nearest_max(com_mod.nsd, 0.0);
    int bbox_hits = 0;
    constexpr double bbox_tol = 1.0e-8;

    for (int iM = 0; iM < com_mod.nMsh; iM++) {
      const auto& mesh = com_mod.msh[iM];

      for (int e = 0; e < mesh.nEl; e++) {
        if (mesh.eId.size() == 0 || !utils::btest(mesh.eId(e), fluid_domain)) {
          continue;
        }

        fluid_elements++;
        std::vector<double> elem_min(com_mod.nsd, std::numeric_limits<double>::max());
        std::vector<double> elem_max(com_mod.nsd, -std::numeric_limits<double>::max());

        for (int a = 0; a < mesh.eNoN; a++) {
          const int Ac = mesh.IEN(a,e);
          for (int i = 0; i < com_mod.nsd; i++) {
            const double xi = com_mod.x(i,Ac);
            elem_min[i] = std::min(elem_min[i], xi);
            elem_max[i] = std::max(elem_max[i], xi);
            fluid_min[i] = std::min(fluid_min[i], xi);
            fluid_max[i] = std::max(fluid_max[i], xi);
          }
        }

        bool inside_bbox = true;
        double dist2 = 0.0;
        for (int i = 0; i < com_mod.nsd; i++) {
          if (x(i) < elem_min[i] - bbox_tol || x(i) > elem_max[i] + bbox_tol) {
            inside_bbox = false;
          }

          double di = 0.0;
          if (x(i) < elem_min[i]) {
            di = elem_min[i] - x(i);
          } else if (x(i) > elem_max[i]) {
            di = x(i) - elem_max[i];
          }
          dist2 += di * di;
        }

        if (inside_bbox) {
          bbox_hits++;
        }

        if (dist2 < nearest_dist2) {
          nearest_dist2 = dist2;
          nearest_mesh = iM;
          nearest_elem = e;
          nearest_min = elem_min;
          nearest_max = elem_max;
        }
      }
    }

    std::ostringstream msg;
    msg << "[ib::" << caller << "] Could not locate " << missed_nodes
        << " immersed nodes in the background fluid mesh.\n"
        << "  First missed IB node: " << ib_node << "\n"
        << "  Original global node id: " << ib_data.gN(ib_node) << "\n"
        << "  Current position x = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << x(i) << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << ")\n  Reference position X = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << ib_data.x(i,ib_node) << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << ")\n  Displacement U = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << ib_data.Ubk(i,ib_node) << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << ")\n  Previous fluid mesh/element = (" << row.fluidMesh << ", "
        << row.fluidElem << ")\n"
        << "  Fluid domain id = " << fluid_domain << "\n"
        << "  Fluid domain element count scanned = " << fluid_elements << "\n"
        << "  Fluid domain bounds min = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << fluid_min[i] << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << "), max = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << fluid_max[i] << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << ")\n  Number of fluid element bounding boxes containing x = "
        << bbox_hits << "\n"
        << "  Nearest fluid mesh/element by bounding box = (" << nearest_mesh
        << ", " << nearest_elem << ")\n"
        << "  Nearest element bbox min = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << nearest_min[i] << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << "), max = (";
    for (int i = 0; i < com_mod.nsd; i++) {
      msg << nearest_max[i] << (i + 1 == com_mod.nsd ? "" : ", ");
    }
    msg << ")\n  Squared distance to nearest bbox = " << nearest_dist2 << "\n"
        << "  Interpretation: bbox_hits > 0 usually means nn::get_nnx rejected"
        << " the point by natural-coordinate/shape-function tolerance; "
        << "bbox_hits == 0 means the current point is outside all fluid element"
        << " bounding boxes.";

    throw std::runtime_error(msg.str());
  }
}

/// @brief Interpolate the nodal VMS stabilization factor s at a quadrature point.
///
/// @param nodes Local node of each element node; the first N.size() are the pressure nodes.
/// @param N Pressure basis functions at the quadrature point.
double interpolate_vms_stabilization_s(const ComMod& com_mod, const Vector<int>& nodes,
    const Vector<double>& N)
{
  const auto& s = com_mod.ib.vmsS;
  if (!com_mod.ibFlag || s.size() == 0) {
    return 1.0;
  }

  double s_q = 0.0;
  for (int a = 0; a < N.size(); a++) {
    s_q += N(a) * s(nodes(a));
  }
  return s_q;
}


/// @brief Build the immersed-solid mesh view from the configured solid domain.
void initialize_immersed_meshes(ComMod& com_mod) {
  int solid_domain = -1;
  for (const auto& eq : com_mod.eq) {
    if (eq.immersed_method) {
      solid_domain = eq.immersed_solid_domain;
      break;
    }
  }

  if (solid_domain < 0) {
    return;
  }

  const int nsd = com_mod.nsd;
  auto& ib_data = com_mod.ib;
  ib_data.nMsh = 0;
  ib_data.tnNo = 0;
  ib_data.msh.clear();
  ib_data.vmsS.clear();
  ib_data.vmsH.clear();
  ib_data.vmsSurfaceFacets.clear();
  ib_data.vmsSurfaceFacetsFound = false;
  ib_data.fluidGrid = ibElementGridType();
  ib_data.dirMask.clear();
  ib_data.dirMaskBuilt = false;

  std::vector<int> immersed_mesh_indices;
  std::unordered_map<int,int> global_to_ib;
  std::vector<int> ib_global_nodes;

  for (int iM = 0; iM < com_mod.nMsh; iM++) {
    const auto& mesh = com_mod.msh[iM];
    if (!mesh_has_domain(mesh, solid_domain)) {
      continue;
    }

    immersed_mesh_indices.push_back(iM);
    for (int a = 0; a < mesh.nNo; a++) {
      const int Ac = mesh.gN(a);
      if (global_to_ib.find(Ac) == global_to_ib.end()) {
        const int ib_node = static_cast<int>(ib_global_nodes.size());
        global_to_ib[Ac] = ib_node;
        ib_global_nodes.push_back(Ac);
      }
    }
  }


  if (immersed_mesh_indices.empty()) {
    if (!com_mod.cm.seq()) {
      ib_data.dmnID.clear();
      ib_data.gN.clear();
      ib_data.x.clear();
      ib_data.Yb.clear();
      ib_data.Auo.clear();
      ib_data.Aun.clear();
      ib_data.Auk.clear();
      ib_data.Ubo.clear();
      ib_data.Ubn.clear();
      ib_data.Ubk.clear();
      ib_data.R.clear();
      ib_data.ifemCoupling.clear();
      return;
    }
    throw std::runtime_error("[ib::initialize_immersed_meshes] No mesh elements were found for immersed solid domain " +
        std::to_string(solid_domain) + ".");
  }

  ib_data.nMsh = static_cast<int>(immersed_mesh_indices.size());
  ib_data.tnNo = static_cast<int>(ib_global_nodes.size());
  ib_data.dmnID.resize(ib_data.nMsh);
  ib_data.gN.resize(ib_data.tnNo);
  ib_data.x.resize(nsd, ib_data.tnNo);

  for (int a = 0; a < ib_data.tnNo; a++) {
    const int Ac = ib_global_nodes[a];
    ib_data.gN(a) = Ac;
    for (int i = 0; i < nsd; i++) {
      ib_data.x(i,a) = com_mod.x(i,Ac);
    }
  }

  ib_data.msh.reserve(ib_data.nMsh);
  for (int local_mesh = 0; local_mesh < ib_data.nMsh; local_mesh++) {
    const int iM = immersed_mesh_indices[local_mesh];
    const auto& src = com_mod.msh[iM];
    mshType dst = src;
    dst.iGC.clear();
    dst.gN.resize(src.nNo);
    dst.gnNo = src.nNo;
    dst.gnEl = src.nEl;
    dst.nNo = src.nNo;

    for (int a = 0; a < src.nNo; a++) {
      dst.gN(a) = global_to_ib.at(src.gN(a));
    }

    dst.gIEN.clear();
    dst.gpN.clear();
    dst.otnIEN.clear();
    for (int e = 0; e < dst.IEN.ncols(); e++) {
      for (int a = 0; a < dst.IEN.nrows(); a++) {
        dst.IEN(a,e) = global_to_ib.at(dst.IEN(a,e));
      }
    }

    dst.lN.resize(ib_data.tnNo);
    dst.lN = -1;
    for (int a = 0; a < dst.gN.size(); a++) {
      dst.lN(dst.gN(a)) = a;
    }

    for (int iFa = 0; iFa < dst.nFa; iFa++) {
      auto& face = dst.fa[iFa];
      face.iM = local_mesh;
      for (int a = 0; a < face.gN.size(); a++) {
        face.gN(a) = global_to_ib.at(face.gN(a));
      }
      for (int e = 0; e < face.IEN.ncols(); e++) {
        for (int a = 0; a < face.IEN.nrows(); a++) {
          face.IEN(a,e) = global_to_ib.at(face.IEN(a,e));
        }
      }
      face.lN.resize(ib_data.tnNo);
      face.lN = -1;
      for (int a = 0; a < face.gN.size(); a++) {
        face.lN(face.gN(a)) = a;
      }
    }

    ib_data.dmnID(local_mesh) = solid_domain;
    ib_data.msh.push_back(std::move(dst));
  }

  ib_data.Yb.resize(nsd, ib_data.tnNo);
  ib_data.Auo.resize(nsd, ib_data.tnNo);
  ib_data.Aun.resize(nsd, ib_data.tnNo);
  ib_data.Auk.resize(nsd, ib_data.tnNo);
  ib_data.Ubo.resize(nsd, ib_data.tnNo);
  ib_data.Ubn.resize(nsd, ib_data.tnNo);
  ib_data.Ubk.resize(nsd, ib_data.tnNo);
  ib_data.R.resize(nsd, ib_data.tnNo);

  ib_data.Yb = 0.0;
  ib_data.Auo = 0.0;
  ib_data.Aun = 0.0;
  ib_data.Auk = 0.0;
  ib_data.Ubo = 0.0;
  ib_data.Ubn = 0.0;
  ib_data.Ubk = 0.0;
  ib_data.R = 0.0;
}


/// @brief Update IFEM interpolation rows and report whether the sparse graph changed.
bool build_ifem_coupling_operator(ComMod& com_mod, const SolutionStates& solutions) {
  auto& ib_data = com_mod.ib;
  int fluid_domain = -1;
  for (const auto& eq : com_mod.eq) {
    if (eq.immersed_method) {
      fluid_domain = eq.immersed_fluid_domain;
      break;
    }
  }
  const auto& displacement = solutions.intermediate.get_displacement();

  std::vector<int> old_fluid_mesh(ib_data.tnNo, -1);
  std::vector<int> old_fluid_elem(ib_data.tnNo, -1);
  std::vector<int> old_fluid_owner(ib_data.tnNo, -1);
  const bool previous_coupling_exists = ib_data.ifemCoupling.size() == static_cast<std::size_t>(ib_data.tnNo);
  if (previous_coupling_exists) {
    for (int a = 0; a < ib_data.tnNo; a++) {
      old_fluid_mesh[a] = ib_data.ifemCoupling[a].fluidMesh;
      old_fluid_elem[a] = ib_data.ifemCoupling[a].fluidElem;
      old_fluid_owner[a] = ib_data.ifemCoupling[a].fluidElemOwnerRank;
    }
  }

  for (int a = 0; a < ib_data.tnNo; a++) {
    const int Ac = ib_data.gN(a);
    for (int i = 0; i < com_mod.nsd; i++) {
      ib_data.Ubk(i,a) = displacement(i,Ac);
    }
  }

  build_coupling_rows(com_mod, fluid_domain, "build_ifem_coupling_operator");

  int local_graph_changed = previous_coupling_exists ? 0 : 1;
  if (previous_coupling_exists) {
    for (int a = 0; a < ib_data.tnNo; a++) {
      if (old_fluid_mesh[a] != ib_data.ifemCoupling[a].fluidMesh ||
          old_fluid_elem[a] != ib_data.ifemCoupling[a].fluidElem ||
          old_fluid_owner[a] != ib_data.ifemCoupling[a].fluidElemOwnerRank) {
        local_graph_changed = 1;
        break;
      }
    }
  }

  int graph_changed = local_graph_changed;
  if (!com_mod.cm.seq()) {
    // Rebuild everywhere when any rank observes a coupling stencil change.
    MPI_Allreduce(&local_graph_changed, &graph_changed, 1, cm_mod::mpint,
        MPI_MAX, com_mod.cm.com());
  }
  return graph_changed != 0;
}


/// @brief Add sparse graph entries required by the projected immersed-solid tangent.
void add_ifem_coupling_to_lhs_graph(ComMod& com_mod, int& mnnzeic, Array<int>& uInd)
{
  auto& ib_data = com_mod.ib;
  int fluid_domain = -1;
  int solid_domain = -1;
  for (const auto& eq : com_mod.eq) {
    if (eq.immersed_method) {
      fluid_domain = eq.immersed_fluid_domain;
      solid_domain = eq.immersed_solid_domain;
      break;
    }
  }
  if (!com_mod.cm.seq() || ib_data.ifemCoupling.size() != static_cast<std::size_t>(ib_data.tnNo)) {
    build_coupling_rows(com_mod, fluid_domain, "add_ifem_coupling_to_lhs_graph");
  }

  MatrixColumns columns(com_mod);
  std::vector<std::vector<std::vector<int>>> fluid_mesh_neighbors(com_mod.nMsh);
  std::vector<int> fluid_mesh_neighbors_built(com_mod.nMsh, 0);
  std::vector<std::vector<int>> graph_nodes(ib_data.tnNo);
  std::unordered_map<int, std::vector<int>> remote_graph_nodes;

  // The projected solid tangent couples nearby fluid interpolation supports, so
  // these graph entries must exist before element assembly writes matrix values.
  for (int ib_node = 0; ib_node < ib_data.tnNo; ib_node++) {
    const auto& row = ib_data.ifemCoupling[ib_node];
    if (row.fluidElemOwnerRank != com_mod.cm.idcm()) {
      continue;
    }

    graph_nodes[ib_node] = collect_fluid_graph_nodes(com_mod, fluid_domain, row,
        fluid_mesh_neighbors, fluid_mesh_neighbors_built);
  }

  for (const auto& row : ib_data.ifemRemoteCoupling) {
    remote_graph_nodes[row.ibGlobalNode] = collect_fluid_graph_nodes(com_mod, fluid_domain, row,
        fluid_mesh_neighbors, fluid_mesh_neighbors_built);
  }

  for (const auto& ib_mesh : ib_data.msh) {
    if (!mesh_has_domain(ib_mesh, solid_domain)) {
      continue;
    }

    for (int e = 0; e < ib_mesh.nEl; e++) {
      std::vector<const ifemCouplingType*> rows;
      rows.reserve(ib_mesh.eNoN);
      for (int a = 0; a < ib_mesh.eNoN; a++) {
        const int ib_a = ib_mesh.IEN(a,e);
        rows.push_back(&ib_data.ifemCoupling[ib_a]);
      }

      bool has_owned_row = false;
      for (const auto* row : rows) {
        if (row->fluidElemOwnerRank == com_mod.cm.idcm()) {
          has_owned_row = true;
          break;
        }
      }
      if (!has_owned_row) {
        continue;
      }

      std::vector<std::vector<int>> supports;
      std::vector<int> owned_rows(ib_mesh.eNoN, 0);
      supports.reserve(ib_mesh.eNoN);
      for (int a = 0; a < ib_mesh.eNoN; a++) {
        const int ib_a = ib_mesh.IEN(a,e);
        const auto& row = *rows[a];
        if (row.fluidElemOwnerRank == com_mod.cm.idcm()) {
          owned_rows[a] = 1;
          supports.push_back(graph_nodes[ib_a]);
        } else {
          supports.push_back(map_support_to_matrix_columns(columns,
              std::vector<int>(row.fluidGlobalNodes.begin(), row.fluidGlobalNodes.end())));
        }
      }
      add_ifem_graph_entries(com_mod, supports, owned_rows, mnnzeic, uInd);
    }
  }

  if (!com_mod.cm.seq()) {
    add_remote_ifem_graph_entries(com_mod, columns, solid_domain, remote_graph_nodes, mnnzeic, uInd);
    // Close locally owned rows over remote solid-element supports as well.
    add_exact_ifem_graph_entries(com_mod, columns, solid_domain, mnnzeic, uInd);
  }
}


/// @brief Interpolate background-fluid velocity to immersed solid nodes.
void project_fluid_velocity_to_solid(ComMod& com_mod, SolutionStates& solutions) {
  const int nsd = com_mod.nsd;
  auto& ib_data = com_mod.ib;
  auto& velocity = solutions.current.get_velocity();

  ib_data.Yb = 0.0;

  for (const auto& row : ib_data.ifemCoupling) {
    if (row.fluidElemOwnerRank != com_mod.cm.idcm()) {
      continue;
    }

    for (int a = 0; a < row.fluidNodes.size(); a++) {
      const int Ac = row.fluidNodes(a);
      const double Na = row.N(a);
      for (int i = 0; i < nsd; i++) {
        ib_data.Yb(i,row.ibNode) += Na * velocity(i,Ac);
      }
    }
  }
  if (!com_mod.cm.seq()) {
    project_remote_fluid_field_to_solid(com_mod, velocity, ib_data.Yb);
  }
  build_solid_dirichlet_mask(com_mod);
  for (int a = 0; a < ib_data.tnNo; a++) {
    for (int i = 0; i < nsd; i++) {
      if (!solid_dirichlet(ib_data, i, a)) {
        velocity(i,ib_data.gN(a)) = ib_data.Yb(i,a);
      }
    }
  }
}


/// @brief Assemble immersed FSI by projecting the solid residual/tangent into the fluid system.
void construct_immersed_fsi(ComMod& com_mod, CepMod& cep_mod, const mshType& lM, const SolutionStates& solutions)
{
  const auto& Ag = solutions.intermediate.get_acceleration();
  const auto& Yg = solutions.intermediate.get_velocity();
  const auto& Dg = solutions.intermediate.get_displacement();

  using namespace consts;

  int fluid_domain = -1;
  int solid_domain = -1;
  for (const auto& eq : com_mod.eq) {
    if (eq.immersed_method) {
      fluid_domain = eq.immersed_fluid_domain;
      solid_domain = eq.immersed_solid_domain;
      break;
    }
  }

  if (fluid_domain < 0 || solid_domain < 0) {
    throw std::runtime_error("[ib::construct_immersed_fsi] Immersed fluid/solid domains are not initialized.");
  }

  const int nsd = com_mod.nsd;
  const int tDof = com_mod.tDof;
  const int dof = com_mod.dof;
  const int cEq = com_mod.cEq;
  const auto& eq = com_mod.eq[cEq];
  auto& cDmn = com_mod.cDmn;
  const int nsymd = com_mod.nsymd;
  auto& pS0 = com_mod.pS0;
  auto& pSn = com_mod.pSn;
  auto& pSa = com_mod.pSa;
  const bool compute_prestress = com_mod.compute_prestress;
  auto& ib_data = com_mod.ib;

  for (int a = 0; a < ib_data.tnNo; a++) {
    const int Ac = ib_data.gN(a);
    for (int i = 0; i < nsd; i++) {
      ib_data.Ubk(i,a) = Dg(i,Ac);
    }
  }
  update_vms_stabilization_field(com_mod, solid_domain);

  int current_mesh = -1;
  for (int iM = 0; iM < com_mod.nMsh; iM++) {
    const auto& mesh = com_mod.msh[iM];
    if (&mesh == &lM || (mesh.dname == lM.dname && mesh.nEl == lM.nEl && mesh.nNo == lM.nNo)) {
      current_mesh = iM;
    }
  }

  if (mesh_has_domain(lM, fluid_domain)) {
    fluid::construct_fluid(com_mod, lM, solutions);
  }

  // Fluid assembly is done for each fluid mesh, but the immersed solid force
  // projection is global and every rank must enter its collectives at the same
  // mesh index.
  if (current_mesh != 0) {
    return;
  }

  ib_data.R = 0.0;
  ib_data.Auk = 0.0;
  ib_data.Yb = 0.0;

  for (const auto& row : ib_data.ifemCoupling) {
    if (row.fluidElemOwnerRank != com_mod.cm.idcm()) {
      continue;
    }

    for (int a = 0; a < row.fluidNodes.size(); a++) {
      const int Ac = row.fluidNodes(a);
      const double Na = row.N(a);
      for (int i = 0; i < nsd; i++) {
        ib_data.Auk(i,row.ibNode) += Na * Ag(i,Ac);
        ib_data.Yb(i,row.ibNode) += Na * Yg(i,Ac);
      }
    }
  }
  if (!com_mod.cm.seq()) {
    project_remote_fluid_state_to_solid(com_mod, Ag, Yg);
  }

  // Prescribed components use the solid node's own (Dirichlet) state.
  build_solid_dirichlet_mask(com_mod);
  for (int a = 0; a < ib_data.tnNo; a++) {
    for (int i = 0; i < nsd; i++) {
      if (solid_dirichlet(ib_data, i, a)) {
        ib_data.Auk(i,a) = Ag(i,ib_data.gN(a));
        ib_data.Yb(i,a) = Yg(i,ib_data.gN(a));
      }
    }
  }

  MatrixColumns columns(com_mod);
  const ArtificialFluid artificial_fluid = find_artificial_fluid(eq, fluid_domain);
  std::vector<int> remote_spread_meta;
  std::vector<double> remote_spread_values;

  for (const auto& ib_mesh : ib_data.msh) {
    if (!mesh_has_domain(ib_mesh, solid_domain)) {
      continue;
    }

    const int eNoN = ib_mesh.eNoN;
    const bool mesh_has_fibers = ib_mesh.fibers.has_fibers();
    const bool prestrained = ib_mesh.prestrain.has_prestrain();

    Vector<int> ptr(eNoN), solid_nodes(eNoN);
    Vector<double> pSl(nsymd), N(eNoN);
    ActiveStress::Evaluator active_stress_evaluator;
    Array<double> xl(nsd,eNoN), al(tDof,eNoN), yl(tDof,eNoN), dl(tDof,eNoN),
        bfl(nsd,eNoN), pS0l(nsymd,eNoN), Nx(nsd,eNoN), lR(dof,eNoN);
    Array3<double> lK(dof*dof,eNoN,eNoN);

    for (int e = 0; e < ib_mesh.nEl; e++) {
      cDmn = all_fun::domain(com_mod, ib_mesh, cEq, e);
      auto cPhys = eq.dmn[cDmn].phys;
      if (cPhys != EquationType::phys_struct) {
        continue;
      }

      const bool orthonormalize_fibers =
          mat_models::requires_orthonormal_fiber_basis(eq.dmn[cDmn].stM.isoType);
      pS0l = 0.0;

      for (int a = 0; a < eNoN; a++) {
        const int ib_Ac = ib_mesh.IEN(a,e);
        const int global_Ac = ib_data.gN(ib_Ac);
        ptr(a) = ib_Ac;
        solid_nodes(a) = global_Ac;

        for (int i = 0; i < nsd; i++) {
          xl(i,a) = ib_data.x(i,ib_Ac);
          bfl(i,a) = com_mod.Bf(i,global_Ac);
        }

        for (int i = 0; i < tDof; i++) {
          al(i,a) = 0.0;
          yl(i,a) = 0.0;
          dl(i,a) = 0.0;
        }
        for (int i = 0; i < nsd; i++) {
          al(i,a) = ib_data.Auk(i,ib_Ac);
          yl(i,a) = ib_data.Yb(i,ib_Ac);
          dl(i,a) = ib_data.Ubk(i,ib_Ac);
        }

        if (pS0.size() != 0) {
          pS0l.set_col(a, pS0.col(global_Ac));
        }

      }

      if (eq.dmn[cDmn].active_stress != nullptr) {
        active_stress_evaluator.update(*eq.dmn[cDmn].active_stress, solid_nodes);
      } else {
        active_stress_evaluator.clear();
      }

      lR = 0.0;
      lK = 0.0;

      double Jac{0.0};
      Array<double> ksix(nsd,nsd);
      Array<double> fiber_values = Fibers::zero_fibers(nsd);
      Eigen::MatrixXd F0 = Eigen::MatrixXd::Identity(nsd, nsd);

      for (int g = 0; g < ib_mesh.nG; g++) {
        if (mesh_has_fibers) {
          fiber_values = ib_mesh.fibers.get_quadrature_fibers(nsd, g, e, orthonormalize_fibers);
        }
        auto fibers = mat_fun::eigen_view_mutable(fiber_values);

        bool recompute_visc = (g == 0 || !ib_mesh.lShpF);
        if (recompute_visc) {
          auto Nx_g = ib_mesh.Nx.slice(g);
          nn::gnn(eNoN, nsd, nsd, Nx_g, xl, Nx, Jac, ksix);
          if (utils::is_zero(Jac)) {
            throw std::runtime_error("[ib::construct_immersed_fsi] Jacobian for immersed solid element " +
                std::to_string(e) + " is < 0.");
          }
        }

        if (prestrained) {
          const Eigen::MatrixXd F0_g = ib_mesh.prestrain.get(g, e);
          // A nonuniform F0 makes the pulled-back Nx nonuniform as well.
          recompute_visc = recompute_visc || F0_g != F0;
          F0 = F0_g;
        }

        const double w = ib_mesh.w(g) * Jac;
        N = ib_mesh.N.col(g);
        pSl = 0.0;

        if (nsd == 3) {
          struct_ns::struct_3d(com_mod, cep_mod, eNoN, w, N, Nx, al, yl, dl, bfl,
                               mat_fun::Matrix<3>(F0), fibers, pS0l, pSl,
                               active_stress_evaluator, lR, lK, recompute_visc);
        } else if (nsd == 2) {
          struct_ns::struct_2d(com_mod, cep_mod, eNoN, w, N, Nx, al, yl, dl, bfl,
                               mat_fun::Matrix<2>(F0), fibers, pS0l, pSl,
                               active_stress_evaluator, lR, lK, recompute_visc);
        }

        // The overlap also holds artificial fluid: use rho_s - rho_f and
        // subtract the fluid viscous stress (Eq. 6).
        subtract_artificial_fluid(com_mod, artificial_fluid, eNoN, w, N, Nx,
            al, yl, dl, bfl, lR, lK);

        if (compute_prestress) {
          for (int a = 0; a < eNoN; a++) {
            const int global_Ac = ib_data.gN(ptr(a));
            pSa(global_Ac) = pSa(global_Ac) + w*N(a);
            for (int i = 0; i < pSn.nrows(); i++) {
              pSn(i,global_Ac) = pSn(i,global_Ac) + w*N(a)*pSl(i);
            }
          }
        }
      }

      for (int a = 0; a < eNoN; a++) {
        const int ib_a = ptr(a);
        for (int i = 0; i < nsd; i++) {
          ib_data.R(i,ib_a) += lR(i,a);
        }
      }

      remove_solid_dirichlet_dofs(com_mod, ptr, lR, lK);

      std::vector<const ifemCouplingType*> rows;
      rows.reserve(eNoN);
      for (int a = 0; a < eNoN; a++) {
        const int ib_a = ptr(a);
        const auto& row = ib_data.ifemCoupling[ib_a];
        rows.push_back(&row);
      }

      for (const int fluid_owner : unique_fluid_owners(rows)) {
        if (fluid_owner == com_mod.cm.idcm()) {
          std::vector<ifemCouplingType> column_rows(eNoN);
          std::vector<const ifemCouplingType*> local_rows(eNoN, nullptr);
          std::vector<int> owned_rows(eNoN, 0);

          for (int a = 0; a < eNoN; a++) {
            if (rows[a]->fluidElemOwnerRank == fluid_owner) {
              owned_rows[a] = 1;
              local_rows[a] = rows[a];
            } else {
              column_rows[a] = make_column_row_on_rank(columns, *rows[a]);
              local_rows[a] = &column_rows[a];
            }
          }

          // Spread solid residual/tangent with the IFEM operator: C^T R_s and
          // C^T K_s C.
          add_ifem_spread_to_fluid(com_mod, local_rows, owned_rows, lR, lK);
          continue;
        }

        remote_spread_meta.push_back(fluid_owner);
        remote_spread_meta.push_back(eNoN);
        for (int a = 0; a < eNoN; a++) {
          const auto& row = *rows[a];
          remote_spread_meta.push_back(row.ibGlobalNode);
          remote_spread_meta.push_back(row.fluidElemOwnerRank);
          remote_spread_meta.push_back(row.fluidGlobalNodes.size());
          for (int n = 0; n < row.fluidGlobalNodes.size(); n++) {
            remote_spread_meta.push_back(row.fluidGlobalNodes(n));
          }
        }

        for (int a = 0; a < eNoN; a++) {
          const auto& row = *rows[a];
          for (int n = 0; n < row.N.size(); n++) {
            remote_spread_values.push_back(row.N(n));
          }
        }
        for (int a = 0; a < eNoN; a++) {
          for (int i = 0; i < nsd; i++) {
            remote_spread_values.push_back(lR(i,a));
          }
        }
        for (int b = 0; b < eNoN; b++) {
          for (int a = 0; a < eNoN; a++) {
            for (int j = 0; j < nsd; j++) {
              for (int i = 0; i < nsd; i++) {
                remote_spread_values.push_back(lK(i + j*dof,a,b));
              }
            }
          }
        }
      }
    }
  }

  if (!com_mod.cm.seq()) {
    add_remote_ifem_spread_to_fluid(com_mod, columns, remote_spread_meta, remote_spread_values);
  }
}

}
