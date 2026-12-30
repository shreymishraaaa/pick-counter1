"""Tests use their own database, so real counts are never touched."""
import os

os.environ["BAGCOUNT_DB_URL"] = "postgresql+psycopg://bagcount@127.0.0.1:5440/bagcount_test"
