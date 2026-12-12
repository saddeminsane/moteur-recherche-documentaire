from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=30).run()
assert not at.exception, at.exception
print("Accueil OK :", at.title[0].value)
for label, q in [("TF-IDF (similarité cosinus)", "apprentissage profond images"),
                 ("BM25", "moteur de recherche index"),
                 ("Booléen — ET", "intelligence artificielle santé"),
                 ("TF-IDF (similarité cosinus)", "football")]:
    at.text_input[0].set_value(q); at.radio[0].set_value(label); at.run()
    assert not at.exception, at.exception
    print(f"\n[{label}] {q!r}")
    print("  ", at.subheader[0].value if at.subheader else at.warning[0].value)
    for c in at.caption[1:4]: print("   ", c.value)
