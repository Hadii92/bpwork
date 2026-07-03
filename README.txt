========================================================================
BACHELOR THESIS - SOURCE CODE AND EXPERIMENTS
========================================================================
------------------------------------------------------------------------
1. FOLDER STRUCTURE
------------------------------------------------------------------------
.
├── maincode.py               # Main control script
├── tricky_data.csv           # Input dataset used for the experiments
├── README.txt                # This document with instructions
├── 3b.txt                    # Log file from experiment no. 1
├── 7b.txt                    # Log file from experiment no. 2
├── 14b.txt                   # Log file from experiment no. 3
└── 32b.txt                   # Log file from experiment no. 4

------------------------------------------------------------------------
2. SYSTEM REQUIREMENTS
------------------------------------------------------------------------
WARNING: Running this code requires a powerful computer, as the script
utilizes a local LLM model (Ollama) and intensive computations.

- RAM: Minimum 16 GB
- GPU: Dedicated graphics card (2+ GB or more)

------------------------------------------------------------------------
3. INSTALLATION AND EXECUTION
------------------------------------------------------------------------
To successfully run the code, the following is required:

A) Installation of Ollama and the LLM model:
   Download Ollama from https://ollama.com/
   In your terminal, download the required model using the command:
   ollama run qwen2.5-coder:32b

B) Installation of Python libraries:
   Run the following command in your terminal:
   pip install xgboost pandas pydantic crewai lightgbm imblearn litellm catboost openpyxl

------------------------------------------------------------------------
4. NOTE ON EXPERIMENTS (LOGS)
------------------------------------------------------------------------
The attached files (3b.txt, 7b.txt, 14b.txt, 32b.txt) contain records
from four different runs of the optimization cycle.zo štyroch rôznych spustení optimalizačného cyklu. 

