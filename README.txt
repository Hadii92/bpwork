========================================================================
BAKALÁRSKA PRÁCA - ZDROJOVÝ KÓD A EXPERIMENTY
========================================================================
------------------------------------------------------------------------
1. ŠTRUKTÚRA PRIEČINKA
------------------------------------------------------------------------
.
├── maincode.py               # Hlavný riadiaci skript 
├── tricky_data.csv           # Vstupný dataset použitý pre experimenty
├── README.txt                # Tento dokument s inštrukciami
├── 3b.txt                    # Log súbor z experimentu č. 1
├── 7b.txt                    # Log súbor z experimentu č. 2
├── 14b.txt                   # Log súbor z experimentu č. 3
└── 32b.txt                   # Log súbor z experimentu č. 4

------------------------------------------------------------------------
2. POŽIADAVKY NA SYSTÉM
------------------------------------------------------------------------
UPOZORNENIE: Spustenie kódu vyžaduje výkonný počítač, pretože skript 
využíva lokálny LLM model (Ollama) a náročné výpočty.

- RAM: minimálne 16 GB 
- GPU: Vyhradená grafická karta (od 2+ GB)

------------------------------------------------------------------------
3. INŠTALÁCIA A SPUSTENIE
------------------------------------------------------------------------
Pre úspešné spustenie kódu je potrebné:

A) Inštalácia nástroja Ollama a LLM modelu:
   1. Stiahnite si Ollama z adresy https://ollama.com/
   2. V termináli stiahnite potrebný model príkazom:
      ollama run qwen2.5-coder:32b

B) Inštalácia Python knižníc:
   V termináli spustite nasledujúci príkaz:
   pip install xgboost pandas pydantic crewai lightgbm imblearn litellm catboost openpyxl

------------------------------------------------------------------------
4. POZNÁMKA K EXPERIMENTOM (LOGOM)
------------------------------------------------------------------------
Priložené súbory (3b.txt, 7b.txt, 14b.txt, 32b.txt) obsahujú záznamy 
zo štyroch rôznych spustení optimalizačného cyklu. 

