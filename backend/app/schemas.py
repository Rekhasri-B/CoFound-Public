
from typing import Literal, Any

from pydantic import BaseModel, Field


# Types of claims CoFound can generate
ClaimKind = Literal[
    "fact",
    "estimate",
    "assumption",
    "computed"
]


# Verification status of each claim
Status = Literal[
    "supported",
    "partially_supported",
    "contradicted",
    "unverified",
    "not_checked"
]


class Claim(BaseModel):
    id: str
    text: str
    agent: str

    kind: ClaimKind = "assumption"
    depends_on: list[str] = Field(default_factory=list)

    status: Status = "not_checked"
    reason: str = ""

    evidence: list[dict[str, Any]] = Field(default_factory=list)

    flagged: bool = False
    flag_reason: str = ""

    revised_from: str = ""


class Assumptions(BaseModel):
    """
    Numerical inputs required by the financial model.
    """

    monthly_visitors: float = Field(gt=0)
    conversion_rate: float = Field(gt=0, le=1)

    price: float = Field(gt=0)
    cac: float = Field(ge=0)

    fixed_costs: float = Field(ge=0)
    unit_cost: float = Field(default=0, ge=0)


class AgentAnalysis(BaseModel):
    """
    Structured findings produced by specialised agents.
    Fields not relevant to an agent can remain empty.
    """

    target_customers: list[str] = Field(default_factory=list)
    customer_problems: list[str] = Field(default_factory=list)
    demand_signals: list[str] = Field(default_factory=list)

    existing_alternatives: list[str] = Field(default_factory=list)
    competitor_gaps: list[str] = Field(default_factory=list)

    revenue_model: list[str] = Field(default_factory=list)
    pricing_strategy: list[str] = Field(default_factory=list)
    cost_drivers: list[str] = Field(default_factory=list)

    technology_requirements: list[str] = Field(default_factory=list)
    technical_risks: list[str] = Field(default_factory=list)

    challenges: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)


class AgentOutput(BaseModel):
    agent: str
    claims: list[Claim]

    analysis: AgentAnalysis = Field(default_factory=AgentAnalysis)

    risks: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    finance_assumptions: Assumptions | None = None

    # Anything the runner dropped or repaired (duplicates, bad dependencies,
    # malformed fields). Lets you SEE problems instead of silently losing data.
    warnings: list[str] = Field(default_factory=list)
