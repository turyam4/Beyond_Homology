from typing import List, Tuple
import os
import sys

from torch_geometric.data import InMemoryDataset
from data.complex_data import ComplexData
from toponetx.classes import CombinatorialComplex as CCC
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from orient_common import build_closed_grid, betti_numbers_cw, degree_profile


class PuncturedOrientabilityDataset(InMemoryDataset):
    """
    Punctured Torus vs Punctured Klein Bottle: the primary, hardest
    orientability benchmark in this suite.

    Built with punctured=True from the exact same orient_common.build_closed_grid
    used by ClosedOrientabilityDataset with punctured=False -- this is the fix
    for the consistency bug: previously this file used an h x p grid while
    klein_torus_dataset.py used a collar/fan presentation complex, so "closed"
    and "punctured" Torus/Klein were not the same base manifold discretized
    two ways as the pipeline's narrative claimed. Now they provably are: same
    builder, only the `punctured` flag differs.

    """

    def __init__(
        self,
        root,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        min_dim: int = 4,
        max_dim: int = 13,
        number_of_permuted_copies: int = 32,
        low_rk: int = 0,
        high_rk: int = 1,
        first_element_of_pair: bool = True,
        seed: int = 0,
        girth_matched: bool = False,
    ):
        self.min_dim = max(4, min_dim)
        self.max_dim = max_dim
        self.number_of_permuted_copies = number_of_permuted_copies
        self.first_element_of_pair = first_element_of_pair
        self.low_rk = low_rk
        self.high_rk = high_rk
        self.seed = seed
        self.girth_matched = girth_matched
        super().__init__(root, transform, pre_transform, pre_filter)
        self.load(self.processed_paths[0], data_cls=ComplexData)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return (f"punctured_orientability_h{self.min_dim}-{self.max_dim}"
                f"_seed{self.seed}_gm{int(self.girth_matched)}.pt")

    def process(self):
        data_list = self._create_data_list()
        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]
        self.save(data_list, self.processed_paths[0])

    def _create_data_list(self):
        data_list = []
        for h in tqdm(range(self.min_dim, self.max_dim + 1),
                      desc="Generating Punctured Torus/Klein pairs"):
            for p in range(self.min_dim, self.max_dim + 1):
                if self.girth_matched and p % 2 != 0:
                    continue  # girth-matching requires p even; skip odd p
                data_list.extend(
                    build_punctured_orientability_copies(
                        h=h,
                        p=p,
                        number_of_permuted_copies=self.number_of_permuted_copies,
                        low_rk=self.low_rk,
                        high_rk=self.high_rk,
                        first_element_of_pair=self.first_element_of_pair,
                        girth_matched=self.girth_matched,
                    )
                )
        return data_list


def build_punctured_orientability_copies(
    h: int,
    p: int,
    number_of_permuted_copies: int,
    low_rk: int,
    high_rk: int,
    first_element_of_pair: bool,
    girth_matched: bool,
) -> List[ComplexData]:
    """Build permuted ComplexData copies for exactly one punctured grid shape.

    This is the same scientific construction as PuncturedOrientabilityDataset,
    but scoped to one (h, p) pair so evaluators can stream BREC trials without
    materializing the full sweep as a PyG InMemoryDataset cache.
    """
    if girth_matched and p % 2 != 0:
        raise ValueError("girth_matched=true requires even p for a single punctured grid")

    vshift = (p // 2) if girth_matched else 0
    e_t, f_t = build_closed_grid(h, p, twisted=False, punctured=True, vertical_shift=vshift)
    e_k, f_k = build_closed_grid(h, p, twisted=True, punctured=True)

    assert degree_profile(e_t) == degree_profile(e_k)
    bt, bk = betti_numbers_cw(e_t, f_t), betti_numbers_cw(e_k, f_k)
    assert bt == bk == (1, 2, 0), \
        f"punctured Betti numbers should match: torus={bt} klein={bk}"
    chi_t = h * p - len(e_t) + len(f_t)
    chi_k = h * p - len(e_k) + len(f_k)
    assert chi_t == chi_k == -1

    is_klein_target = not first_element_of_pair
    e_target, f_target = (e_k, f_k) if is_klein_target else (e_t, f_t)

    cc_shape = _to_ccc(e_target, f_target)
    d_shape = ComplexData.create_from_cc(cc_shape)

    data_list = []
    for copy in d_shape.get_permuted_copies(num_copies=number_of_permuted_copies):
        copy.compute_subcomplex_feature(low_rk=low_rk, high_rk=high_rk)
        data_list.append(copy)
    return data_list


def _to_ccc(edges: List[Tuple[int, int]], faces: List[List[int]]) -> "CCC":
    ccc = CCC()
    ccc.add_cells_from([tuple(sorted(e)) for e in edges], ranks=1)
    ccc.add_cells_from([tuple(sorted(f)) for f in faces], ranks=2)
    return ccc
