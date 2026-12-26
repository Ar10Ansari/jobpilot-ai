"""Platform automation adapters."""

from jobpilot.platforms.base import ApplyResult, JobPosting, PlatformAdapter
from jobpilot.platforms.indeed import IndeedAdapter
from jobpilot.platforms.internshala import InternshalaAdapter
from jobpilot.platforms.linkedin import LinkedInAdapter
from jobpilot.platforms.naukri import NaukriAdapter
from jobpilot.platforms.wellfound import WellfoundAdapter

ADAPTERS: dict[str, type[PlatformAdapter]] = {
    "linkedin": LinkedInAdapter,
    "naukri": NaukriAdapter,
    "wellfound": WellfoundAdapter,
    "indeed": IndeedAdapter,
    "internshala": InternshalaAdapter,
}

__all__ = [
    "ADAPTERS",
    "ApplyResult",
    "IndeedAdapter",
    "InternshalaAdapter",
    "JobPosting",
    "LinkedInAdapter",
    "NaukriAdapter",
    "PlatformAdapter",
    "WellfoundAdapter",
]
