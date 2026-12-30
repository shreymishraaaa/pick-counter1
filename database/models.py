"""PostgreSQL tables, described as Python classes (SQLAlchemy)."""
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

now = lambda: datetime.now(timezone.utc)
TS = DateTime(timezone=True)


class Base(DeclarativeBase):
    pass


class Camera(Base):
    __tablename__ = "cameras"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    kind: Mapped[str] = mapped_column(String(20))      # webcam|usb|file|rtsp|stream
    uri: Mapped[str] = mapped_column(Text)
    layout: Mapped[dict | None] = mapped_column(JSON)  # counting line or zones
    created_at: Mapped[datetime] = mapped_column(TS, default=now)


class Delivery(Base):
    __tablename__ = "deliveries"
    id: Mapped[int] = mapped_column(primary_key=True)
    delivery_code: Mapped[str] = mapped_column(String(80), unique=True)
    truck_number: Mapped[str] = mapped_column(String(40), default="")
    supplier: Mapped[str] = mapped_column(String(120), default="")
    bag_type: Mapped[str] = mapped_column(String(60), default="")
    expected: Mapped[int] = mapped_column(Integer)
    operation: Mapped[str] = mapped_column(String(20))  # loading|unloading|bidirectional
    scheduled_at: Mapped[datetime] = mapped_column(TS, default=now)
    status: Mapped[str] = mapped_column(String(20), default="open")  # open|completed
    completed_at: Mapped[datetime | None] = mapped_column(TS)
    created_at: Mapped[datetime] = mapped_column(TS, default=now)


class CountingSession(Base):
    __tablename__ = "counting_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    delivery_id: Mapped[int] = mapped_column(ForeignKey("deliveries.id"), index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"))
    mode: Mapped[str] = mapped_column(String(20))
    # running|paused|stopped|interrupted
    status: Mapped[str] = mapped_column(String(20), default="running")
    layout: Mapped[dict] = mapped_column(JSON)
    last_frame: Mapped[int] = mapped_column(Integer, default=-1)  # resume point for files
    started_at: Mapped[datetime] = mapped_column(TS, default=now)
    ended_at: Mapped[datetime | None] = mapped_column(TS)


class DetectionEvent(Base):
    """A once-per-second summary of what the AI saw (not every box: that would
    be millions of rows a day)."""
    __tablename__ = "detection_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("counting_sessions.id"), index=True)
    frame: Mapped[int] = mapped_column(Integer)
    objects: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(TS, default=now)


class CountingEvent(Base):
    __tablename__ = "counting_events"
    # The same bag cannot be stored twice for the same frame of one session.
    __table_args__ = (UniqueConstraint("session_id", "run", "bag_id", "frame"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("counting_sessions.id"), index=True)
    run: Mapped[str] = mapped_column(String(32))         # changes at every start/resume
    bag_id: Mapped[int] = mapped_column(Integer)
    track_id: Mapped[int] = mapped_column(Integer)
    carrier_ids: Mapped[list] = mapped_column(JSON)
    direction: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))      # confirmed|pending|rejected
    reasons: Mapped[list] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float)
    frame: Mapped[int] = mapped_column(Integer)
    video_time: Mapped[float] = mapped_column(Float)
    box: Mapped[list] = mapped_column(JSON)
    path: Mapped[list] = mapped_column(JSON)
    reviewed_by: Mapped[str | None] = mapped_column(String(80))
    reviewed_at: Mapped[datetime | None] = mapped_column(TS)
    created_at: Mapped[datetime] = mapped_column(TS, default=now)


class Evidence(Base):
    __tablename__ = "evidence"
    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("counting_events.id"), index=True)
    kind: Mapped[str] = mapped_column(String(10))        # image|clip
    path: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TS, default=now)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    delivery_id: Mapped[int | None] = mapped_column(ForeignKey("deliveries.id"), index=True)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("counting_sessions.id"))
    level: Mapped[str] = mapped_column(String(10))       # info|warning|critical
    kind: Mapped[str] = mapped_column(String(40))
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(TS, default=now)


class ManualCorrection(Base):
    """Rows are only ever added, never edited: this is the audit history."""
    __tablename__ = "manual_corrections"
    id: Mapped[int] = mapped_column(primary_key=True)
    delivery_id: Mapped[int] = mapped_column(ForeignKey("deliveries.id"), index=True)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("counting_sessions.id"))
    direction: Mapped[str] = mapped_column(String(20))
    delta: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(20), default="adjust")  # adjust|reset
    reason: Mapped[str] = mapped_column(Text)
    operator: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(TS, default=now)
