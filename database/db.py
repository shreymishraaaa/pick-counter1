"""Database connection."""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config.loader import load_settings
from database.models import Base

engine = create_engine(load_settings()["database"]["url"], pool_pre_ping=True)
Session = sessionmaker(engine, expire_on_commit=False)


def init_db():
    Base.metadata.create_all(engine)
