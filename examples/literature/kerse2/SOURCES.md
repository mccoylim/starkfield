# KErSe2: the data of example 14

Paper: A. Scheie, V. O. Garlea, L. D. Sanjeewa, J. Xing and A. S. Sefat, "Crystal field Hamiltonian
and anisotropy in KErSe2 and CsErSe2", Phys. Rev. B 101, 144432 (2020), doi:10.1103/PhysRevB.101.144432
(read as arXiv:2001.03175v3).

The files come from the authors' repository PyCrystalField, https://github.com/asche1/PyCrystalField,
folder `Publications/AErSe2/`, branch master (head de5abbfbb70e on 2026-12-24), downloaded that day.
The repository is under the GNU General Public License, version 3, the licence of starkfield; its
`Publications/AErSe2/README.md` says the folder accompanies the paper and includes its data
folders.

| file here | file there | changes | sha256 |
|---|---|---|---|
| cuts_ei9mev_1p6K.txt | KES_CEF_data/cuts_ei9mev_1p6K.txt | none | 01e04e5ab88f2bc0d2848eda9cde533ff30863fd162271bbc6a723e95ec4470e |
| cuts_ei9mev_15K.txt | KES_CEF_data/cuts_ei9mev_15K.txt | none | 5e1f202175982a19d7642ffd7ca96b4009fb27f3e7bb0cf73c304605b3dd65da |
| cuts_ei9mev_100K.txt | KES_CEF_data/cuts_ei9mev_100K.txt | none | fbc30dd8c945de0969a2dc2c0fbaee90d10899bbb484c806fc77e63926942bf5 |
| MT.dat | KErSe2_bulkdata/MT.dat | none | 8f3a895a70d976f805818925eacb4f4237b067b5e03464a687c096158bbaa23b |
| Hpara_2K.dc.dat | KErSe2_bulkdata/RE__CsErSe2_heat_capacity_and_magnetization_results/KErSe2_Hparatoplate_12.07.2019.dc.dat | first 129 lines: header and M(H) at 2 K | e3f010ae7b78203d12280640b6db846677de74ece1833fa005d3159340783587 |
| Hperp_2K.dc.dat | same folder, KErSe2_Hpertoplate_12.07.2019.dc.dat | first 129 lines: header and M(H) at 2 K | a906ec9a83b9f7c7ada46af79d60dce52112ec959610db4e23e260a7de33a5fe |

The recipes (`hyspec_cut*.json`, `chi_powder.json`) and the project file `kerse2.json` are part of
starkfield. What they take from the authors' notebook `KES_CEF_fit2.ipynb`:

- the Gaussian resolution, FWHM = 0.36263 - 0.024958 E (meV), written as two points of a table;
- the temperature factor of the level energies, 2.17e-4 /K, its fitted value for Model 1 (for
  Model 2 it is 2.03e-4; both published sets are fitted here with the first),
  `calibration` = 1 + 2.17e-4 T;
- the fitted points, cut on the energy axis as measured, before it is scaled: 0.66 to 6.49 meV (59
  points) at 1.8 K, and at 15 and 100 K also -5.98 to -0.45 meV (115 points each).

The |Q| range, 1.5 to 2.5 1/angstrom, is the one in the headers of the cut files; the paper's text
says 1.25 to 1.9. The elastic peak of the cuts is at +0.15 meV; it has no offset of its own and moves
with the shift of the spectrum (`elastic_shift` 0), as the notebook shifts the whole axis by one
offset. The susceptibility file states no error: the fit estimates it. It was measured at 1 T and is
calculated as the zero-field susceptibility. The crystal of the magnetisation files has 0.560 mg
(their headers); M(H) is used for the comparison only, without the first four rows of each file (bad
points).
