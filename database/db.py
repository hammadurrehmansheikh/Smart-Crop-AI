"""Database engine, session management, initialization, and CRUD operations."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional

from sqlalchemy import Engine, create_engine, desc, func, or_, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from config import get_database_url
from database.models import Base, Disease, Farmer, ScanLog
from database.seed import get_seed_entries
from utils.helpers import delete_uploaded_image, generate_scan_uid
from utils.validators import ValidationError, mask_contact, sanitize_text, validate_farmer_input


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy engine compatible with SQLite and MySQL."""
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )


_ENGINE: Optional[Engine] = None
_SESSION_FACTORY: Optional[sessionmaker] = None


def configure_database(database_url: Optional[str] = None) -> Engine:
    """Configure global engine and session factory (useful for app startup and tests)."""
    global _ENGINE, _SESSION_FACTORY
    _ENGINE = create_db_engine(database_url)
    _SESSION_FACTORY = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False, expire_on_commit=False)
    return _ENGINE


def get_engine() -> Engine:
    """Return the active SQLAlchemy engine, configuring default if needed."""
    global _ENGINE
    if _ENGINE is None:
        configure_database()
    assert _ENGINE is not None
    return _ENGINE


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Provide a transactional database session scope."""
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None:
        configure_database()
    assert _SESSION_FACTORY is not None

    session: Session = _SESSION_FACTORY()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(database_url: Optional[str] = None) -> None:
    """Create tables if missing and seed the disease knowledge base idempotently."""
    engine = configure_database(database_url) if database_url else get_engine()
    Base.metadata.create_all(bind=engine)
    seed_diseases()


def seed_diseases() -> int:
    """Insert or update the bilingual disease knowledge base."""
    entries = get_seed_entries()
    inserted_or_updated = 0
    with get_session() as session:
        existing_map = {
            d.disease_key: d for d in session.query(Disease).all()
        }
        for entry in entries:
            key = str(entry["disease_key"])
            record = existing_map.get(key)
            if record is None:
                record = Disease(**entry)
                session.add(record)
                inserted_or_updated += 1
            else:
                for field, value in entry.items():
                    setattr(record, field, value)
                inserted_or_updated += 1
    return inserted_or_updated


def check_database_status() -> Dict[str, Any]:
    """Check database connectivity and row counts for diagnostics/settings."""
    engine = get_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        with get_session() as session:
            farmers_count = session.query(func.count(Farmer.id)).scalar() or 0
            diseases_count = session.query(func.count(Disease.id)).scalar() or 0
            scans_count = session.query(func.count(ScanLog.id)).scalar() or 0
        backend = "SQLite" if engine.url.drivername.startswith("sqlite") else engine.url.drivername
        return {
            "connected": True,
            "backend": backend,
            "farmers_count": int(farmers_count),
            "diseases_count": int(diseases_count),
            "scans_count": int(scans_count),
            "error": None,
        }
    except SQLAlchemyError as exc:
        return {
            "connected": False,
            "backend": str(engine.url.drivername),
            "farmers_count": 0,
            "diseases_count": 0,
            "scans_count": 0,
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Farmer CRUD
# ---------------------------------------------------------------------------

def create_farmer(
    name: str,
    contact: str,
    region: str,
    preferred_language: str = "en",
) -> Farmer:
    """Validate and create a new farmer profile."""
    clean_name, clean_contact, clean_region = validate_farmer_input(name, contact, region)
    lang = "ur" if preferred_language == "ur" else "en"

    with get_session() as session:
        farmer = Farmer(
            name=clean_name,
            contact=clean_contact,
            region=clean_region,
            preferred_language=lang,
        )
        session.add(farmer)
        session.flush()
        session.refresh(farmer)
        return farmer


def list_farmers() -> List[Farmer]:
    """List all registered farmers ordered by most recently updated."""
    with get_session() as session:
        return session.query(Farmer).order_by(desc(Farmer.updated_at), desc(Farmer.id)).all()


def get_farmer_by_id(farmer_id: int) -> Optional[Farmer]:
    """Fetch a single farmer profile by primary key."""
    with get_session() as session:
        return session.query(Farmer).filter(Farmer.id == farmer_id).first()


def update_farmer(
    farmer_id: int,
    name: str,
    contact: str,
    region: str,
    preferred_language: str = "en",
) -> Farmer:
    """Validate and update an existing farmer profile."""
    clean_name, clean_contact, clean_region = validate_farmer_input(name, contact, region)
    lang = "ur" if preferred_language == "ur" else "en"

    with get_session() as session:
        farmer = session.query(Farmer).filter(Farmer.id == farmer_id).first()
        if farmer is None:
            raise ValidationError("Selected farmer profile was not found.")
        farmer.name = clean_name
        farmer.contact = clean_contact
        farmer.region = clean_region
        farmer.preferred_language = lang
        session.flush()
        session.refresh(farmer)
        return farmer


def delete_farmer(farmer_id: int) -> bool:
    """Delete a farmer profile (scan logs remain with farmer_id set to NULL)."""
    with get_session() as session:
        farmer = session.query(Farmer).filter(Farmer.id == farmer_id).first()
        if farmer is None:
            return False
        session.query(ScanLog).filter(ScanLog.farmer_id == farmer_id).update(
            {ScanLog.farmer_id: None}
        )
        session.delete(farmer)
        return True


def get_farmer_stats(farmer_id: int) -> Dict[str, Any]:
    """Return scan statistics and recent activity for a given farmer."""
    with get_session() as session:
        total = session.query(func.count(ScanLog.id)).filter(ScanLog.farmer_id == farmer_id).scalar() or 0
        healthy = (
            session.query(func.count(ScanLog.id))
            .filter(ScanLog.farmer_id == farmer_id, ScanLog.is_healthy.is_(True))
            .scalar()
            or 0
        )
        infected = (
            session.query(func.count(ScanLog.id))
            .filter(ScanLog.farmer_id == farmer_id, ScanLog.is_healthy.is_(False))
            .scalar()
            or 0
        )
        recent = (
            session.query(ScanLog)
            .filter(ScanLog.farmer_id == farmer_id)
            .order_by(desc(ScanLog.created_at), desc(ScanLog.id))
            .limit(10)
            .all()
        )
        return {
            "total_scans": int(total),
            "healthy_scans": int(healthy),
            "infected_scans": int(infected),
            "recent_scans": recent,
        }


# ---------------------------------------------------------------------------
# Disease Knowledge Base CRUD & Search
# ---------------------------------------------------------------------------

def list_diseases(
    crop_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    healthy_filter: Optional[bool] = None,
) -> List[Disease]:
    """Query structured disease knowledge base with optional filters."""
    with get_session() as session:
        query = session.query(Disease)
        if crop_filter and crop_filter != "All":
            query = query.filter(Disease.crop_name == crop_filter)
        if healthy_filter is not None:
            query = query.filter(Disease.is_healthy.is_(healthy_filter))
        if search_query and search_query.strip():
            term = f"%{sanitize_text(search_query, 120)}%"
            query = query.filter(
                or_(
                    Disease.disease_name.ilike(term),
                    Disease.disease_name_ur.ilike(term),
                    Disease.crop_name.ilike(term),
                    Disease.crop_name_ur.ilike(term),
                    Disease.symptoms_en.ilike(term),
                    Disease.symptoms_ur.ilike(term),
                    Disease.causes_en.ilike(term),
                )
            )
        return query.order_by(Disease.crop_name, Disease.is_healthy.desc(), Disease.disease_name).all()


def get_disease_by_key(disease_key: str) -> Optional[Disease]:
    """Find a disease record by exact key or case-insensitive crop+disease fallback."""
    if not disease_key:
        return None
    with get_session() as session:
        exact = session.query(Disease).filter(Disease.disease_key == disease_key).first()
        if exact:
            return exact

        lowered = disease_key.lower().replace(" ", "_")
        all_rows = session.query(Disease).all()
        for row in all_rows:
            if row.disease_key.lower() == lowered:
                return row
        return None


def find_matching_disease(crop_name: str, disease_name: str, is_healthy: bool) -> Optional[Disease]:
    """Match an AI prediction cleanly to a knowledge base entry."""
    with get_session() as session:
        if is_healthy:
            match = (
                session.query(Disease)
                .filter(Disease.crop_name.ilike(crop_name), Disease.is_healthy.is_(True))
                .first()
            )
            if match:
                return match

        candidates = session.query(Disease).filter(Disease.crop_name.ilike(crop_name)).all()
        target = disease_name.lower().strip()
        for candidate in candidates:
            if candidate.disease_name.lower().strip() == target or target in candidate.disease_name.lower():
                return candidate
        return None


# ---------------------------------------------------------------------------
# Scan Log CRUD & Analytics
# ---------------------------------------------------------------------------

def create_scan_log(
    image_path: str,
    original_filename: str,
    crop_name: str,
    predicted_disease: str,
    is_healthy: bool,
    confidence_score: float,
    disease_key: Optional[str] = None,
    top_predictions: Optional[List[Dict[str, Any]]] = None,
    model_architecture: Optional[str] = None,
    farmer_id: Optional[int] = None,
) -> ScanLog:
    """Persist a completed AI scan result in scan_logs."""
    if not image_path:
        raise ValidationError("Image path is required to log a scan.")
    if not (0.0 <= float(confidence_score) <= 100.0):
        raise ValidationError("Confidence score must be between 0 and 100.")

    top_json = json.dumps(top_predictions or [], ensure_ascii=False)
    with get_session() as session:
        resolved_farmer_id = farmer_id
        if resolved_farmer_id is not None:
            exists = session.query(Farmer.id).filter(Farmer.id == resolved_farmer_id).first()
            if not exists:
                resolved_farmer_id = None

        scan = ScanLog(
            scan_uid=generate_scan_uid(),
            image_path=image_path,
            original_filename=sanitize_text(original_filename, 255) or "leaf_image.jpg",
            crop_name=sanitize_text(crop_name, 80) or "Unknown",
            predicted_disease=sanitize_text(predicted_disease, 150) or "Unknown",
            disease_key=sanitize_text(disease_key or "", 140) or None,
            is_healthy=bool(is_healthy),
            confidence_score=round(float(confidence_score), 2),
            top_predictions_json=top_json,
            model_architecture=sanitize_text(model_architecture or "", 80) or None,
            farmer_id=resolved_farmer_id,
        )
        session.add(scan)
        session.flush()
        session.refresh(scan)
        return scan


def list_scan_logs(
    crop_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    farmer_id: Optional[int] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """Return scan log records joined with privacy-masked farmer metadata."""
    with get_session() as session:
        query = session.query(ScanLog, Farmer).outerjoin(Farmer, ScanLog.farmer_id == Farmer.id)

        if crop_filter and crop_filter != "All":
            query = query.filter(ScanLog.crop_name == crop_filter)
        if status_filter == "Healthy":
            query = query.filter(ScanLog.is_healthy.is_(True))
        elif status_filter == "Infected":
            query = query.filter(ScanLog.is_healthy.is_(False))
        if farmer_id is not None:
            query = query.filter(ScanLog.farmer_id == farmer_id)
        if search_query and search_query.strip():
            term = f"%{sanitize_text(search_query, 120)}%"
            query = query.filter(
                or_(
                    ScanLog.scan_uid.ilike(term),
                    ScanLog.crop_name.ilike(term),
                    ScanLog.predicted_disease.ilike(term),
                )
            )

        rows = query.order_by(desc(ScanLog.created_at), desc(ScanLog.id)).limit(limit).all()

        results: List[Dict[str, Any]] = []
        for scan, farmer in rows:
            try:
                top_preds = json.loads(scan.top_predictions_json) if scan.top_predictions_json else []
            except json.JSONDecodeError:
                top_preds = []
            results.append(
                {
                    "id": scan.id,
                    "scan_uid": scan.scan_uid,
                    "image_path": scan.image_path,
                    "original_filename": scan.original_filename,
                    "crop_name": scan.crop_name,
                    "predicted_disease": scan.predicted_disease,
                    "disease_key": scan.disease_key,
                    "is_healthy": scan.is_healthy,
                    "confidence_score": scan.confidence_score,
                    "top_predictions": top_preds,
                    "model_architecture": scan.model_architecture,
                    "farmer_id": scan.farmer_id,
                    "farmer_name": farmer.name if farmer else "Guest / Anonymous",
                    "farmer_region": farmer.region if farmer else "-",
                    "farmer_contact_masked": mask_contact(farmer.contact) if farmer else "-",
                    "created_at": scan.created_at,
                }
            )
        return results


def delete_scan_log(scan_id: int, remove_image_file: bool = True) -> bool:
    """Delete a scan record and optionally clean up its safely stored upload file."""
    with get_session() as session:
        scan = session.query(ScanLog).filter(ScanLog.id == scan_id).first()
        if scan is None:
            return False
        img_path = scan.image_path
        session.delete(scan)
        session.flush()

    if remove_image_file and img_path:
        delete_uploaded_image(img_path)
    return True


def get_dashboard_metrics() -> Dict[str, Any]:
    """Compute aggregate analytics for the Home Dashboard."""
    with get_session() as session:
        total_scans = session.query(func.count(ScanLog.id)).scalar() or 0
        healthy_scans = (
            session.query(func.count(ScanLog.id)).filter(ScanLog.is_healthy.is_(True)).scalar() or 0
        )
        infected_scans = (
            session.query(func.count(ScanLog.id)).filter(ScanLog.is_healthy.is_(False)).scalar() or 0
        )

        # Disease frequency (infected only)
        disease_counts = (
            session.query(ScanLog.predicted_disease, func.count(ScanLog.id).label("cnt"))
            .filter(ScanLog.is_healthy.is_(False))
            .group_by(ScanLog.predicted_disease)
            .order_by(desc("cnt"))
            .limit(8)
            .all()
        )

        # Crop distribution
        crop_counts = (
            session.query(ScanLog.crop_name, ScanLog.is_healthy, func.count(ScanLog.id).label("cnt"))
            .group_by(ScanLog.crop_name, ScanLog.is_healthy)
            .all()
        )

        # Daily scan timeline
        all_scans_dates = session.query(ScanLog.created_at, ScanLog.is_healthy).order_by(ScanLog.created_at).all()

    timeline_map: Dict[str, Dict[str, int]] = {}
    for dt, is_healthy in all_scans_dates:
        if isinstance(dt, datetime):
            day = dt.strftime("%Y-%m-%d")
        else:
            day = str(dt)[:10]
        if day not in timeline_map:
            timeline_map[day] = {"date": day, "healthy": 0, "infected": 0, "total": 0}
        timeline_map[day]["total"] += 1
        if is_healthy:
            timeline_map[day]["healthy"] += 1
        else:
            timeline_map[day]["infected"] += 1

    return {
        "total_scans": int(total_scans),
        "healthy_scans": int(healthy_scans),
        "infected_scans": int(infected_scans),
        "top_diseases": [{"disease": row[0], "count": int(row[1])} for row in disease_counts],
        "crop_breakdown": [
            {"crop": row[0], "is_healthy": bool(row[1]), "count": int(row[2])}
            for row in crop_counts
        ],
        "timeline": list(timeline_map.values()),
    }
