# Response theory and output conventions

## What the four probes measure

Hold all nuclei fixed. A charge $q_p$ in units of the elementary charge at position $\mathbf R_p$ changes the one-electron Hamiltonian by $q_p h_p$. The atomic orbital (AO) matrix for a positive unit charge is

$$
(h_p)_{\mu\nu}=-\int
\frac{\chi_\mu(\mathbf r)\chi_\nu(\mathbf r)}
{|\mathbf r-\mathbf R_p|}\,d\mathbf r.
$$

The minus sign is the electron charge. Each site creates a spatially varying perturbation. Four such perturbations sample a four-dimensional space of external potentials. They do not determine a general response to arbitrary charge distributions or a complete uniform-field hyperpolarizability tensor.

Let $E(\mathbf q)$ be the self-consistent electronic energy in this potential. The polarization energy removes the value and tangent at zero field,

$$
E_{\rm pol}(\mathbf q)=E(\mathbf q)-E(\mathbf 0)
-\sum_p q_p \left.\frac{\partial E}{\partial q_p}\right|_{\mathbf 0}.
$$

Any fixed nucleus–probe interaction is linear in $\mathbf q$ and cancels here. The expansion starts at second order. To recover a full electrostatic interaction, add the permanent electrostatic contribution separately.

## From orbitals to the quadratic energy

The reference is spin-restricted, density-fitted $\omega$B97X-D3 with def2-TZVPP and def2-universal-jkfit. The numerical integration uses a level-3 grid with NWChem pruning and no density-based removal of quadrature points in the final SCF. The functional is selected by HYB_GGA_XC_WB97X_D3. A geometry-only dispersion correction is constant under these perturbations and drops out of the response.

Write $C_o,C_v$ for occupied and virtual coefficient matrices, orthonormal in the AO overlap metric $S$. Let $X_p$ be the virtual–occupied orbital rotation induced by an infinitesimal unit charge at site $p$. Define $U_p=C_v X_p$. For the closed-shell density $D_0=2 C_o C_o^\mathsf T$ the derivative is

$$
D_p^{(1)}=2(U_p C_o^\mathsf T+C_o U_p^\mathsf T).
$$

The first-order orbitals follow from coupled-perturbed Kohn–Sham (CPKS) equations. With $\mathcal G[D]$ the derivative of the effective potential acting on $D$, define the orbital Hessian action

$$
(\mathcal A X)_{ai}=(\epsilon_a-\epsilon_i)X_{ai}
+\left[C_v^\mathsf T \mathcal G[D^{(1)}(X)] C_o\right]_{ai}.
$$

The operator includes Coulomb, hybrid exchange including its long-range part, and the exchange-correlation kernel. Differentiating the stationarity condition gives

$$
\mathcal A X_p=-C_v^\mathsf T h_p C_o.
$$

All four right-hand sides use the same unperturbed molecule. The solver applies the operator iteratively without storing the full orbital Hessian. The first derivative of the energy is the trace of the density with the external operator. Differentiating once more gives

$$
H_{pq}=\operatorname{Tr}(D_p^{(1)}h_q),\qquad
E_{\rm pol}^{(2)}=\tfrac12\mathbf q^\mathsf T H\mathbf q.
$$

The array **cross** holds $H$. The array **energy** holds $H_{pp}/2$. The factor of one half accounts for turning on the charge from zero to its final value. A stable ground state normally gives a negative quadratic contribution.

## What changes at cubic and quartic order

The first-order density scales linearly with the applied perturbation. Allowing the orbitals to respond further produces a density correction quadratic in the charge and a cubic term in the energy. For one perturbation, write the orbital rotation as $X(q)=qX_1+q^2X_2+\cdots$. The second coefficient includes the Taylor factorial. Expanding the normalized occupied projector gives the following contribution to the second-order density even before solving for $X_2$,

$$
D_{2,\mathrm{norm}}=2\left[U_1U_1^\mathsf T
-C_o(X_1^\mathsf T X_1)C_o^\mathsf T\right].
$$

For a direction $\mathbf q$, form $X_1=\sum_p q_p X_p$ and $F_1=\sum_p q_p(h_p+\mathcal G[D_p^{(1)}])$. By stationarity the unknown second-order orbital rotation cancels from the cubic energy. Its coefficient follows from

$$
E_{\rm pol}^{(3)}
=\operatorname{Tr}(D_{2,\mathrm{norm}} F_1)
+\tfrac16 E_{\rm xc}^{(3)}[D_1,D_1,D_1].
$$

Here $D_1=\sum_p q_p D_p^{(1)}$ and the functional derivative includes the density gradients required by the GGA. The code symmetrizes the probe indices. The saved tensor **cubic** already includes the Taylor factors. Contract it once over all ordered indices.

For the quartic term, the engine solves the second-order stationarity equation separately along each single-site direction. If $R_2$ denotes the coefficient left in the virtual–occupied Fock residual by the first-order orbitals, then

$$
\mathcal A X_2=-R_2.
$$

In the closed-shell normalization used by the code, the terms that depend on $X_2$ are $4\langle R_2,X_2\rangle+2\langle X_2,\mathcal A X_2\rangle$, where $\langle A,B\rangle=\operatorname{Tr}(A^\mathsf T B)$. Substitution gives

$$
Q_p=Q_{p,\mathrm{frozen}}+2\langle R_2,X_2\rangle.
$$

**frozen** evaluates the fourth-order coefficient before this second-order relaxation, including orbital normalization and exchange-correlation derivatives through fourth order. **relax** stores the last term above. Their sum is **quartic_diag**.

## Evaluating an energy

For a single nonzero charge $q$ at site $p$, the fourth-order prediction in hartree is

$$
E_{\rm pol}(q\mathbf e_p)\simeq
q^2\,\mathrm{energy}_p+q^3\,\mathrm{cubic}_{ppp}
+q^4\,\mathrm{quartic\_diag}_p .
$$

Changing the sign of the charge reverses only the cubic term at this order. With multiple charges the complete prediction through third order is

$$
E_{\rm pol}(\mathbf q)=
\tfrac12\sum_{pq} H_{pq}q_pq_q+
\sum_{pqr} \mathrm{cubic}_{pqr}\,q_pq_qq_r
+O(\|\mathbf q\|^4).
$$

Mixed fourth-order coefficients are unavailable. Adding only the four diagonal quartic terms is incomplete for simultaneous charges. This is a local Taylor expansion around zero charge. Solver residuals test numerical convergence and do not bound truncation error at large charges or short contact distances.

## Reading a label

All quantities use atomic units. Coordinates are in bohr. Energy coefficients are in hartree per corresponding power of the elementary charge. Multiply an evaluated energy by 627.509474 to convert to kcal/mol. The dimensions below use $P=4$ probes, $M$ basis functions, $O$ occupied orbitals and $G=128$ surface points for the standard worker.

| Array | Shape | Meaning |
| --- | --- | --- |
| **probes_bohr**, **grid_bohr** | (P,3), (G,3) | Charge locations and positions where the induced electrostatic potential is evaluated |
| **occupied**, **first** | (M,O), (P,M,O) | $C_o$ and $U_p$ in the AO basis |
| **cross**, **energy** | (P,P), (P,) | Quadratic energy Hessian and half its diagonal |
| **cubic**, **quartic_diag** | (P,P,P), (P,) | Cubic coefficients and single-site quartic coefficients |
| **frozen**, **relax** | (P,) each | Two contributions to the quartic coefficient |
| **charge** | (P,1) | $-\operatorname{Tr}(D_p^{(1)}S)$, ideally zero by charge conservation |
| **dipole** | (P,3) | $-\operatorname{Tr}(D_p^{(1)}\mathbf r)$ in the input coordinate frame |
| **second_moment** | (P,3,3) | Raw induced Cartesian second moment, before any traceless quadrupole convention |
| **esp** | (P,G) | Induced electronic potential per unit probe charge, evaluated on the surface |
| **residual**, **second_residual** | scalar each | Maximum first- and second-order equation residuals |
| **scf_energy**, **charge_mol** | scalar each | Unperturbed SCF energy and total molecular charge |
| **times** | (4,) | Seconds for SCF, setup plus first solve, projection, and nonlinear response |
| **solver**, **grid_level**, **verified** | scalar each | Selected path, integration grid and internal verification status |

The dipoles, moments and surface potentials are first derivatives. Multiply them by the probe charges and sum over probes for the linear induced observables. They do not include permanent molecular moments. Independent audit runs also record residuals from a separate response evaluation and checks in the original AO order.
