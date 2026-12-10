"""Real published in-vitro endpoints used for fitting and validation.

Every number in this module is transcribed from the cited open-access
publication. Values are in mM (converted from the published units where
needed, with the conversion documented in `note`).
"""

from __future__ import annotations

from .params import PublishedEndpoint

PUBLISHED: tuple[PublishedEndpoint, ...] = (
    PublishedEndpoint(
        assay="lorincz2021-hepg2-2d-mtt",
        citation=(
            "Lorincz T., Deak V., Makk-Merczel K., Varga D., Hajdinak P., Szarka A. "
            "The Performance of HepG2 and HepaRG Systems through the Glass of "
            "Acetaminophen-Induced Toxicity. Life (Basel) 2021, 11(8):856. "
            "doi:10.3390/life11080856 (open access, CC-BY). PMCID PMC8400973. "
            "Section 3.1 / Fig. 1a / Appendix B: 'The LC50 was found to be 10 mM' "
            "for monolayer HepG2, MTT assay, 24 h treatment."
        ),
        cell="HepG2-2D",
        endpoint="viability",
        hours=24.0,
        statistic="lc50",
        value_mm=10.0,
        note="membrane-integrity-linked MTT viability; treatment range 1-80 mM",
    ),
    PublishedEndpoint(
        assay="chembl2411429-hepg2-atp",
        citation=(
            "ChEMBL assay CHEMBL2411429 (document CHEMBL2406914): cytotoxicity against "
            "human HepG2 cells assessed as intracellular ATP level after 24 h by "
            "luciferase assay. Reported EC50 594000 nM = 0.594 mM. "
            "Retrieved via the public ChEMBL REST API, 2025."
        ),
        cell="HepG2-2D",
        endpoint="atp",
        hours=24.0,
        statistic="ec50",
        value_mm=0.594,
        note="metabolic ATP endpoint — much more sensitive than membrane integrity",
    ),
    PublishedEndpoint(
        assay="kim2024-hepg2-2d",
        citation=(
            "Kim N.-J. et al. Comparison of in vitro models for drug-induced liver "
            "injury assessment. J Biomed Transl Res 2024, 25(2):53-67, Table 3. "
            "doi:10.12729/jbtr.2024.25.2.53 (open access). IC50 of acetaminophen in "
            "HepG2 2D culture 14.95 mM (sigmoidal dose-response, GraphPad)."
        ),
        cell="HepG2-2D",
        endpoint="viability",
        hours=24.0,
        statistic="ic50",
        value_mm=14.95,
        note="independent replication of the HepG2 viability LC50 scale",
    ),
    PublishedEndpoint(
        assay="kim2024-heparg-2d",
        citation=(
            "Kim N.-J. et al. J Biomed Transl Res 2024, 25(2):53-67, Table 3. "
            "IC50 of acetaminophen in differentiated HepaRG 2D culture 7.11 mM."
        ),
        cell="HepaRG-2D",
        endpoint="viability",
        hours=24.0,
        statistic="ic50",
        value_mm=7.11,
        note="CYP-competent HepaRG is more sensitive — consistent with bioactivation mechanism",
    ),
)

FIT_TARGET = "lorincz2021-hepg2-2d-mtt"
HELDOUT = tuple(a.assay for a in PUBLISHED if a.assay != FIT_TARGET)


def by_assay(assay: str) -> PublishedEndpoint:
    for ep in PUBLISHED:
        if ep.assay == assay:
            return ep
    raise KeyError(assay)
