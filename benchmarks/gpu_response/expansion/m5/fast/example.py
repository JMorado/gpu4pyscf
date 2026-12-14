"""Single GPU example with a fixed water geometry and four independent charge sites."""
import os
from pathlib import Path
import numpy as np
from pyscf import gto
from speed.worker_memory import configure
configure(os.environ['QM_GC'])
from speed.label import surface
from speed.minimum import generate

mol = gto.M(atom='O 0 0 0; H 0.757 0 0.586; H -0.757 0 0.586',
            unit='Angstrom', basis='def2-tzvpp', verbose=1)
probes = np.array([[0., 0., -5.], [0., 5., 0.], [5., 0., 4.], [-5., 0., 4.]])
labels = generate(mol, probes, surface(mol.atom_coords(), 42), mode='carry')
assert labels['verified'] and max(labels['residual'], labels['second_residual']) < 1e-7
np.testing.assert_allclose(labels['energy'], np.diag(labels['cross']) / 2)
np.testing.assert_allclose(labels['quartic_diag'], labels['frozen'] + labels['relax'])
q = 0.417
e = (q**2 * labels['energy'][0] + q**3 * labels['cubic'][0, 0, 0]
     + q**4 * labels['quartic_diag'][0])
print('First-site polarization energy through fourth order (kcal/mol)', 627.509474 * e)
print('Residuals', labels['residual'], labels['second_residual'])
np.savez(Path('water_response.npz'), **labels)
