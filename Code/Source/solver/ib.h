// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef IB_H
#define IB_H

#include "ComMod.h"
#include "SolutionStates.h"
#include "Simulation.h"

/// @brief Immersed finite element method (IFEM) for fluid-solid interaction.
///
/// The immersed solid is interpolated from the background fluid mesh, and its
/// residual and tangent are projected onto the fluid unknowns, following
/// Black et al. (2026).
namespace ib {

/// @brief Build the immersed solid mesh view from the immersed solid domain.
void initialize_immersed_meshes(ComMod& com_mod);

/// @brief Locate the immersed solid nodes in the background fluid mesh and
/// report whether the sparse graph must be rebuilt.
bool build_ifem_coupling_operator(ComMod& com_mod, const SolutionStates& solutions);

/// @brief Build the fluid interpolation row of every immersed solid node.
void build_coupling_rows(ComMod& com_mod, const int fluid_domain);

/// @brief Add the sparse graph entries that the projected solid tangent needs.
void add_ifem_coupling_to_lhs_graph(ComMod& com_mod, int& mnnzeic, Array<int>& uInd);

/// @brief Replace the immersed solid rows of the linear system with identity rows.
void apply_ifem_reduced_solid_rows(ComMod& com_mod);

/// @brief Interpolate the solved fluid increment to the immersed solid nodes.
void project_fluid_increment_to_solid(ComMod& com_mod);

/// @brief Interpolate the fluid velocity to the immersed solid nodes.
void project_fluid_velocity_to_solid(ComMod& com_mod, SolutionStates& solutions);

/// @brief Interpolate the VMS stabilization factor s at a quadrature point.
double interpolate_vms_stabilization_s(const ComMod& com_mod, const Vector<int>& nodes,
    const Vector<double>& N);

/// @brief Assemble the fluid and the projected immersed solid for one mesh.
void construct_immersed_fsi(ComMod& com_mod, CepMod& cep_mod, const mshType& lM, const SolutionStates& solutions);

};

#endif
