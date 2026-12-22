# Third-party notices

starkfield is distributed under the GNU General Public License, version 3 (see `LICENSE`). It contains
or derives from the work below.

## dieke (GPL-3.0)

https://github.com/jevonlongdell/dieke, by Jevon Longdell and contributors. starkfield follows its operator
conventions, uses the Carnall LaF3 level lists from its tests, and is checked against its matrices. Its data
files go back to the f-shell tables of Hannah Crosswhite.

## PyCrystalField (GPL-3.0)

https://github.com/asche1/PyCrystalField, by Allen Scheie; J. Appl. Cryst. 54, 356 (2021),
doi:10.1107/S160057672001554X. Radial integrals, shielding factors, transition-metal spin-orbit constants and the Ni3+
form-factor coefficients are ported from it; each data file cites the original sources and lists the values changed here.
Its table of operator conversion factors is used in the tests. The coupling of an ion to phonons (`phonon.py`)
covers the physics of its `PhononCEFlib.py` and is compared with it in the tests.

## Magnetic form factors

Coefficients by P. J. Brown, International Tables for Crystallography, Vol. C, section 4.4.5, transcribed from the
tables published online by the Institut Laue-Langevin.

## YouZhiSan (AGPL-3.0)

https://github.com/QiDawei98/YouZhiSan. No code from YouZhiSan is included. Its set of literature cases
suggested several of the worked examples, which cite the original papers.

## qlanth (MIT)

https://github.com/zia-lab/qlanth; Phys. Rev. B 113, 075127 (2026). The f^2 and f^3 reduced matrix elements behind the
magnetic and three-body operators, the LaF3 and LiYF4 parameter sets and the table of allowed crystal-field terms used in
the tests come from qlanth, under this licence:

    MIT License
    
    Copyright (c) 2026 Juan David Lizarazo Ferro
    
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.