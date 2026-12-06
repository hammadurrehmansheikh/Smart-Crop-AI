"""SQLAlchemy ORM models for Smart Crop AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-naive UTC datetime for portable SQLite/MySQL storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Declarative base class for ORM models."""


class Farmer(Base):
    """Registered farmer profile."""

    __tablename__ = "farmers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    contact: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    region: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    preferred_language: Mapped[str] = mapped_column(String(10), nullable=False, default="en")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utc_now, onupdate=utc_now
    )

    scans: Mapped[List["ScanLog"]] = relationship(
        "ScanLog",
        back_populates="farmer",
        passive_deletes=True,
    )


class Disease(Base):
    """Bilingual structured crop disease knowledge base entry."""

    __tablename__ = "diseases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    disease_key: Mapped[str] = mapped_column(String(140), unique=True, nullable=False, index=True)
    crop_name: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    crop_name_ur: Mapped[str] = mapped_column(String(120), nullable=False)
    disease_name: Mapped[str] = mapped_column(String(150), nullable=False, index=True)
    disease_name_ur: Mapped[str] = mapped_column(String(200), nullable=False)
    is_healthy: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    symptoms_en: Mapped[str] = mapped_column(Text, nullable=False)
    symptoms_ur: Mapped[str] = mapped_column(Text, nullable=False)
    causes_en: Mapped[str] = mapped_column(Text, nullable=False)
    causes_ur: Mapped[str] = mapped_column(Text, nullable=False)
    prevention_en: Mapped[str] = mapped_column(Text, nullable=False)
    prevention_ur: Mapped[str] = mapped_column(Text, nullable=False)
    organic_treatment_en: Mapped[str] = mapped_column(Text, nullable=False)
    organic_treatment_ur: Mapped[str] = mapped_column(Text, nullable=False)
    chemical_treatment_en: Mapped[str] = mapped_column(Text, nullable=False)
    chemical_treatment_ur: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_en: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_ur: Mapped[str] = mapped_column(Text, nullable=False)
    safety_warning_en: Mapped[str] = mapped_column(Text, nullable=False)
    safety_warning_ur: Mapped[str] = mapped_column(Text, nullable=False)


class ScanLog(Base):
    """Persisted crop leaf diagnosis record."""

    __tablename__ = "scan_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_uid: Mapped[str] = mapped_column(String(40), unique=True, nullable=False, index=True)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    crop_name: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    predicted_disease: Mapped[str] = mapped_column(String(150), nullable=False, index=True)
    disease_key: Mapped[Optional[str]] = mapped_column(String(140), nullable=True)
    is_healthy: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    top_predictions_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_architecture: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    farmer_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("farmers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)

    farmer: Mapped[Optional["Farmer"]] = relationship("Farmer", back_populates="scans")
