# **Problem Description**
Simulation of a 2D square pipe flow with an immersed 2D block.

The model parameters are specified in the `Immersed_method` sub-section
```
<Add_equation type="immersed_FSI" > 
   <Coupled> true </Coupled>
   <Min_iterations> 3 </Min_iterations>  
   <Max_iterations> 10 </Max_iterations> 
   <Tolerance> 1e-4 </Tolerance> 
   
  <Immersed_method type="IFEM">
    <Background_fluid_domain> 0 </Background_fluid_domain>
    <Immersed_solid_domain> 1 </Immersed_solid_domain>
    <Coupling_method type="monolithic"> </Coupling_method>
    <Interpolation type="FE"> </Interpolation>
    <VMS_stabilization_s> 100.0 </VMS_stabilization_s>
    <VMS_stabilization_width> 1.0 </VMS_stabilization_width>
  </Immersed_method>
```

## Linear solver

The reduced immersed system has the velocity-pressure block structure of a
fluid-only problem, so the segregated `NS` linear solver (block
preconditioning of the momentum and Schur-complement blocks) applies to it.
`solver_ns.xml` is this case with `<LS type="NS">`. It gives the GMRES solution
to the solver tolerance and runs about 10 times faster than GMRES with the
diagonal preconditioner (`solver.xml`). `solver_fixed_left.xml` also fixes the
block's left face, which is inside the flow.
