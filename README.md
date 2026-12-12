# Moteur de recherche documentaire

Mini-projet — Techniques d'indexation et référencement, ISITCOM, 3e Licence.

## Description
Moteur de recherche sur un corpus de 13 documents (intelligence artificielle).
Modèles : TF-IDF (cosinus), BM25, booléen ET/OU. Interface : Streamlit.

## Lancement
pip install -r requirements.txt
streamlit run app.py

## Contenu
- app.py : interface web
- engine.py : prétraitement, index inversé, modèles de recherche
- corpus/ : les 13 documents


