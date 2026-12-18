"""Density-based clustering of Gaia DR2 astrometry and kinematics."""

__version__ = "1.0.0"

from .clustering import (  # noqa: E402
    ClusteringResult,
    MemberComparison,
    compare_members,
    control_recovery,
    estimate_eps,
    run_dbscan,
    run_hdbscan,
    run_optics,
    select_cluster,
)
from .features import (  # noqa: E402
    FEATURE_SETS,
    KINEMATIC_FEATURES,
    MEMBERSHIP_FEATURES,
    SKY_FEATURES,
    add_features,
    standardize,
)
from .kinematics import add_kinematics, find_kinematic_groups, uvw_from_astrometry  # noqa: E402
from .pipeline import PipelineConfig, PipelineResult, run_pipeline  # noqa: E402
from .quality import apply_quality_cuts  # noqa: E402

__all__ = [
    "FEATURE_SETS",
    "KINEMATIC_FEATURES",
    "MEMBERSHIP_FEATURES",
    "SKY_FEATURES",
    "ClusteringResult",
    "MemberComparison",
    "PipelineConfig",
    "PipelineResult",
    "__version__",
    "add_features",
    "add_kinematics",
    "apply_quality_cuts",
    "compare_members",
    "control_recovery",
    "estimate_eps",
    "find_kinematic_groups",
    "run_dbscan",
    "run_hdbscan",
    "run_optics",
    "run_pipeline",
    "select_cluster",
    "standardize",
    "uvw_from_astrometry",
]
