"""Interface web Streamlit du moteur de recherche documentaire."""
from pathlib import Path

import streamlit as st

from engine import SearchEngine, make_snippet

st.set_page_config(page_title="Moteur de recherche documentaire", page_icon="🔎", layout="centered")


@st.cache_resource
def load_engine():
    return SearchEngine(Path(__file__).parent / "corpus")


engine = load_engine()
MODELS = {
    "TF-IDF (similarité cosinus)": "tfidf",
    "BM25": "bm25",
    "Booléen — ET": "and",
    "Booléen — OU": "or",
}

# ---- Page d'accueil
st.title("🔎 Moteur de recherche documentaire")
st.markdown(
    "Projet **Techniques d'indexation et référencement** — ISITCOM, 3ᵉ Licence.  \n"
    "Ce moteur indexe une collection de documents sur l'**intelligence artificielle** "
    "et retourne les plus pertinents pour votre requête."
)

# ---- Barre latérale : statistiques + index inversé
with st.sidebar:
    st.header("Index")
    st.metric("Documents", engine.N)
    st.metric("Termes distincts", len(engine.index))
    with st.expander("Voir un extrait de l'index inversé"):
        for term in sorted(engine.index)[:15]:
            st.code(f"{term} → {dict(engine.index[term])}")

# ---- Recherche
query = st.text_input("Votre requête", placeholder="ex. apprentissage profond images")
mode_label = st.radio("Mode de recherche", list(MODELS), horizontal=True)

if query.strip():
    model = MODELS[mode_label]
    results, q_terms = engine.search(query, model)
    st.caption(f"Termes après prétraitement : {q_terms}")
    if not results:
        st.warning("Aucun document ne correspond à cette requête.")
    else:
        st.subheader(f"{len(results)} document(s) trouvé(s)")
        for doc, score in results:
            with st.container(border=True):
                st.markdown(f"### {doc['title']}")
                st.markdown(make_snippet(doc["text"], q_terms))
                if score is not None:
                    label = "Score de similarité" if model == "tfidf" else "Score BM25"
                    st.caption(f"{label} : {score:.4f} — fichier : {doc['file']}")
                else:
                    st.caption(f"fichier : {doc['file']}")
