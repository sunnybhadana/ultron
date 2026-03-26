from setuptools import setup, find_packages
from pathlib import Path

long_description = Path("README.md").read_text(encoding="utf-8") if Path("README.md").exists() else ""

setup(
    name="ultron",
    version="0.1.0",
    description="AI-powered knowledge agent with desktop automation tools",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Sunny",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "typer>=0.9.0",
        "rich>=13.0.0",
        "python-dotenv>=1.0.0",
        "PyMuPDF>=1.23.0",
        "pdfplumber>=0.10.0",
        "python-docx>=1.0.0",
        "chardet>=5.0.0",
        "beautifulsoup4>=4.12.0",
        "httpx>=0.25.0",
        "trafilatura>=1.6.0",
        "pytesseract>=0.3.10",
        "Pillow>=10.0.0",
        "pyyaml>=6.0.0",
        "lxml>=4.9.0",
        "sentence-transformers>=2.2.0",
        "chromadb>=0.4.0",
        "anthropic>=0.25.0",
        "pyautogui>=0.9.54",
        "pyperclip>=1.8.0",
    ],
    extras_require={
        "ollama": ["ollama>=0.1.0"],
        "playwright": ["playwright>=1.40.0"],
        "window": ["pygetwindow>=0.0.9"],
        "opencv": ["opencv-python>=4.8.0"],
        "all": [
            "ollama>=0.1.0",
            "playwright>=1.40.0",
            "pygetwindow>=0.0.9",
            "opencv-python>=4.8.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ultron=ultron.main:run",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
