"""GPU name canonicalization, vendored from the NVDA offer tracker (core.py, PARSER_VERSION 2) so this repo runs standalone.
Keep in sync manually if the tracker's rules change."""
import re

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

# ---------- GPU canonicalization ----------
_GPU_RULES = [
    (r"\bMIG\b|\d+\s*GB\s*MIG|MIG\s*\d", None),               # skip MIG slices
    (r"GB\s?300|Blackwell\s?Ultra.{0,20}(NVL\s?72|NVL\s?36|Superchip|Grace)|p6e-gb300", "GB300"),
    (r"GB\s?200|p6e-gb200", "GB200"),
    (r"B300|Blackwell\s?Ultra", "B300"),      # HGX B300, B300 SXM6 AC, p6-b300, B300x8, 8B300.240V, Blackwell Ultra
    (r"B200", "B200"),
    (r"GH200", "GH200"),
    (r"H200", "H200"),
    (r"H100.{0,12}NVL|H100NVL", "H100_NVL"),
    (r"H100.{0,12}PCI[Ee]|H100[-_ ]?PCIE", "H100_PCIe"),
    (r"H100", "H100_SXM"),
    (r"A100.{0,20}40\s*G|A100[-_ ]?40", "A100_40G"),
    (r"A100.{0,20}PCI[Ee]", "A100_80G_PCIe"),
    (r"A100", "A100_80G_SXM"),
    (r"L40S", "L40S"), (r"\bL40\b", "L40"), (r"\bL4\b", "L4"),
    (r"RTX\s*PRO\s*6000|RTX\s*Pro\s*6000|PRO6000|Pro 6000", "RTX_PRO_6000_BW"),
    (r"RTX\s*6000\s*Ada|6000ADA|RTX6000ADA", "RTX_6000_Ada"),
    (r"\bA6000\b|RTX\s*A6000|RTXA6000", "A6000"),
    (r"5090", "RTX_5090"), (r"4090", "RTX_4090"), (r"3090", "RTX_3090"),
    (r"\bA10G?\b", "A10"), (r"\bT4\b", "T4"), (r"V100", "V100"),
    (r"MI355", "MI355X"), (r"MI350", "MI350X"), (r"MI325", "MI325X"), (r"MI300", "MI300X"),
]
_GPU_RX = [(re.compile(p, re.I), c) for p, c in _GPU_RULES]
GPU_ALIAS_RX = re.compile(r"(GB ?[23]00|Blackwell ?Ultra|\bB[23]00\b|HGX ?B[23]00|B[23]00 ?SXM|GH200|H200|H100|A100|L40S|\bL40\b|RTX ?PRO ?6000|Pro 6000|RTX ?6000 ?Ada|\bA6000\b|RTX ?[345]090|\bMI3[025]5?X?\b)", re.I)

def canon_gpu(raw: str):
    s = raw or ""
    for rx, c in _GPU_RX:
        if rx.search(s):
            return c
    return "UNMAPPED"
