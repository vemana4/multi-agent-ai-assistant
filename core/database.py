import sqlite3
from sqlalchemy import create_engine, Column, Integer, String, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from core.config import settings
from core.logging import logger

# SQLAlchemy Setup
SQLALCHEMY_DATABASE_URL = settings.DATABASE_URL
connect_args = {}

if SQLALCHEMY_DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False

engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Auth Models
class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    is_active = Column(Boolean, default=True)

def init_db():
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing database: {str(e)}")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# LangGraph Checkpointer Helper
def get_langgraph_checkpointer():
    """
    Returns a persistent checkpointer for LangGraph state management.
    Falls back to SQLite if PostgreSQL is not active or connection fails.
    """
    if SQLALCHEMY_DATABASE_URL.startswith("postgresql"):
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg2.pool import SimpleConnectionPool
            
            # Simple connection pool for Postgres checkpointer
            # Convert sqlalchemy URL to connection details for psycopg2
            # e.g., postgresql://user:pass@host:port/db
            connection_url = SQLALCHEMY_DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://")
            connection_url = connection_url.replace("postgresql+psycopg2://", "postgresql://")
            
            pool = SimpleConnectionPool(
                minconn=1,
                maxconn=10,
                dsn=connection_url
            )
            
            # Note: PostgresSaver requires connection or connection pool
            checkpointer = PostgresSaver(pool)
            logger.info("Configured PostgresSaver checkpointer for LangGraph.")
            return checkpointer
        except Exception as e:
            logger.warning(f"Failed to initialize Postgres checkpointer: {e}. Falling back to SQLite.")
            
    # SQLite Fallback
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        # Extract file path from sqlite:///agent_state.db
        db_file = SQLALCHEMY_DATABASE_URL.replace("sqlite:///", "")
        # Create a connection pool or check_same_thread=False connection
        conn = sqlite3.connect(db_file, check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        logger.info(f"Configured SqliteSaver checkpointer for LangGraph on path: {db_file}")
        return checkpointer
    except Exception as e:
        logger.error(f"Critical error initializing checkpointer: {e}")
        raise e
