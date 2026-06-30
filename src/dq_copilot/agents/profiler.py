from __future__ import annotations

import pandas as pd

from dq_copilot.core.models import DatasetProfile
from dq_copilot.core.profiling import profile_dataframe


class ProfilerAgent:
    name = "profiler_agent"

    def run(self, df: pd.DataFrame) -> DatasetProfile:
        return profile_dataframe(df)

