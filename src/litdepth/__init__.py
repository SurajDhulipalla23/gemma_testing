"""litdepth-bench: measuring the literature-depth dependence of perturbation models.

The central object is the **literature-depth slope (LDS)**: the slope of a model's
predictive accuracy regressed on log literature depth of the perturbed gene, after
adjusting for true effect size, baseline expression, essentiality and hub degree.

See PROJECT_SPEC.md for the full design and prereg/preregistration.md for the
frozen analysis plan.
"""

__version__ = "0.1.0"

from litdepth.config import Config, load_config
from litdepth.provenance import Provenance, config_hash, git_sha

__all__ = ["Config", "load_config", "Provenance", "config_hash", "git_sha", "__version__"]
