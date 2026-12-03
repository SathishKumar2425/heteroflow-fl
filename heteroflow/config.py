"""All experiment hyper-parameters in one place (mirrors Sections III-IV of the paper)."""
from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class Config:
    # data
    csv_path: str = "data/ML-EdgeIIoT-dataset.csv"
    sample_size: int = 120_000
    sampling_seed: int = 42
    min_class_samples: int = 250
    n_time_bins: int = 5
    # partition
    n_silos: int = 4
    min_silo_rows: int = 2000
    max_size_ratio: float = 8.0
    cv_penalty: float = 0.05
    opt_steps: int = 20_000
    dirichlet_alpha_label: float = 0.25
    dirichlet_alpha_service: float = 0.5   # not specified in the paper (our choice)
    dirichlet_alpha_time: float = 0.5      # not specified in the paper (our choice)
    distinct_threshold: float = 0.001
    # model / FL
    hidden: int = 96
    batch_size: int = 1024
    lr: float = 1e-3
    mu: float = 0.01
    rounds: int = 30                       # not specified in the paper (our choice)
    local_epochs: int = 1
    seeds: List[int] = field(default_factory=lambda: [42, 52, 62, 72, 82])
    out_dir: str = "results"

    def to_dict(self):
        return asdict(self)
