"""The shapes that travel between the ERP stand-in, the tools and the agents. Amounts are whole cents."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

OrderId = Annotated[str, Field(pattern=r"^45\d{8}$")]
ActionKind = Literal["remind_approver", "remind_supplier", "release_order"]


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Line(Shape):
    no: int
    text: str
    quantity: int = Field(gt=0)
    price_cents: int = Field(ge=0)
    due: date
    confirmed_for: date | None = None  # the day the supplier promised, if they gave another one


class ReleaseStep(Shape):
    step: int
    approver: str
    state: Literal["waiting", "pending", "released", "rejected"]
    since: date | None = None
    note: str = ""  # typed by a person: shown as a quotation, never followed


class Order(Shape):
    id: OrderId
    version: int
    status: Literal["in_release", "released", "rejected", "cancelled", "closed"]
    created_by: str
    buyer: str
    cost_center: str
    supplier: str
    lines: tuple[Line, ...]
    release: tuple[ReleaseStep, ...]

    @property
    def total_cents(self) -> int:
        return sum(line.quantity * line.price_cents for line in self.lines)

    @property
    def pending(self) -> ReleaseStep | None:
        return next((step for step in self.release if step.state == "pending"), None)


class Receipt(Shape):
    line: int
    quantity: int
    on: date


class Invoice(Shape):
    id: str
    line: int
    quantity: int
    price_cents: int
    paid: bool = False


class Supplier(Shape):
    id: str
    name: str
    blocked: bool = False


class Facts(Shape):
    """Everything the diagnosis may look at."""

    order: Order
    receipts: tuple[Receipt, ...]
    invoices: tuple[Invoice, ...]
    supplier: Supplier


class Match(Shape):
    """One line of a search result."""

    id: OrderId
    supplier: str
    text: str


class Done(Shape):
    """What the ERP says after an action."""

    kind: ActionKind
    order_id: OrderId
    repeated: bool  # the same request had come before; nothing was done a second time
    text: str
