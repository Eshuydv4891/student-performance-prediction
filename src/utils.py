"""
Utility Module - Student Performance Prediction System
------------------------------------------------------
This script contains helper functions to initialize the project folder structure,
configure logging, and programmatically download the dataset from a public mirror.
Author: Advanced Agentic Coding Assistant
"""

import os
import urllib.request
import logging
from pathlib import Path

# Setup logging
def get_logger(name: str = "StudentPerformance") -> logging.Logger:
    """
    Creates and returns a logger instance that outputs to both a log file and the console.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if logger is already initialized
    if not logger.handlers:
        # Create directory for logs
        log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / "project.log"

        # Create formatter
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # File Handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.INFO)

        # Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)

        # Add handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger

# Initialize logger
logger = get_logger("Utils")

# Define Project Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DIRECTORIES = [
    ROOT_DIR / "dataset",
    ROOT_DIR / "notebook",
    ROOT_DIR / "src",
    ROOT_DIR / "saved_model",
    ROOT_DIR / "reports",
    ROOT_DIR / "graphs",
    ROOT_DIR / "logs"
]

DATASET_URL = "https://raw.githubusercontent.com/NadavKiani/Students-Performance-in-Exams/master/StudentsPerformance.csv"
DATASET_PATH = ROOT_DIR / "dataset" / "StudentsPerformance.csv"

def initialize_project_structure():
    """
    Creates all necessary project subdirectories if they do not exist.
    """
    logger.info("Initializing project folder structure...")
    for directory in DIRECTORIES:
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {directory.relative_to(ROOT_DIR)}")
        else:
            logger.debug(f"Directory already exists: {directory.relative_to(ROOT_DIR)}")
    logger.info("Folder structure initialization complete.")

def download_dataset():
    """
    Downloads the Student Performance dataset from the mirror URL.
    """
    initialize_project_structure()
    
    if DATASET_PATH.exists():
        logger.info(f"Dataset already exists at: {DATASET_PATH.relative_to(ROOT_DIR)}. Skipping download.")
        return

    logger.info(f"Downloading dataset from mirror: {DATASET_URL}")
    try:
        # Create a request with a User-Agent to avoid potential HTTP 403 Forbidden
        req = urllib.request.Request(
            DATASET_URL, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(DATASET_PATH, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        logger.info(f"Dataset downloaded successfully and saved to: {DATASET_PATH.relative_to(ROOT_DIR)}")
    except Exception as e:
        logger.error(f"Failed to download dataset. Error: {str(e)}")
        raise e

if __name__ == "__main__":
    # If run directly, run initialization and download dataset
    download_dataset()
