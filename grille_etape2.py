# grille_etape2.py
# Teste UN levier a la fois sur N images ICDAR, mesure le CER, ecrit un tableau.
# Usage :  python grille_etape2.py --max-images 40

import argparse, io, os, re, sys, contextlib
import projet_ocr as P

def run_config(tag, hauteur, psm, langue, whitelist, max_images):
    # applique les globals
    P.OCR_HAUTEUR_MIN = hauteur
    P.OCR_PSM         = psm
    P.OCR_WHITELIST   = whitelist
    # force la langue
    P.choisir_langue  = lambda _l=langue: _l
    # capture la sortie standard de evaluer()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.evaluer("icdar/images", "icdar/gt", max_images,
                  [("east", "gris")], "frozen_east_text_detection.pb",
                  640, 30, "sortie/_grille_tmp")
    out = buf.getvalue()
    # extrait la ligne du tableau de reconnaissance : | EAST + Tesseract (gris) | CER | WER | ...
    m = re.search(r"\|\s*EAST \+ Tesseract \(gris\)\s*\|\s*([0-9.]+%|n/a)\s*\|\s*([0-9.]+%|n/a)\s*\|\s*([0-9.]+%)\s*\|\s*([0-9.]+%)\s*\|\s*([0-9.]+%)\s*\|", out)
    if not m:
        return (tag, "?", "?", "?", "?", "?")
    return (tag, m.group(1), m.group(2), m.group(3), m.group(4), m.group(5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=40)
    a = ap.parse_args()

    # langues disponibles (on evite 'eng_best' si absent)
    langues_dispo = set(P.pytesseract.get_languages(config=""))
    candidats_langue = [l for l in ["eng", "eng_best"] if l in langues_dispo]
    if not candidats_langue:
        candidats_langue = ["eng"]

    WL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-"

    # ---- Grille : UN levier a la fois, baseline = reglages actuels ----
    configs = [
        # (tag, hauteur, psm, langue, whitelist)
        ("A0 baseline (h40, psm7+6, eng)",             40, (7, 6), "eng", None),
        ("A1 h60",                                     60, (7, 6), "eng", None),
        ("A2 h100",                                   100, (7, 6), "eng", None),
        ("B1 psm7 seul",                               40, (7,),   "eng", None),
        ("B2 psm6 seul",                               40, (6,),   "eng", None),
        ("B3 psm8 seul",                               40, (8,),   "eng", None),
        ("C1 meilleure langue dispo",                  40, (7, 6), candidats_langue[-1], None),
        ("D1 baseline + whitelist alphanum",           40, (7, 6), "eng", WL),
    ]

    print(f"Grille etape 2 sur {a.max_images} images. Configs : {len(configs)}")
    print(f"Langues disponibles : {sorted(langues_dispo)}")
    print()
    print(f"{'Config':<42} {'CER':>7} {'WER':>7} {'P_e2e':>7} {'R_e2e':>7} {'F_e2e':>7}")
    print("-" * 82)
    for (tag, h, psm, lang, wl) in configs:
        r = run_config(tag, h, psm, lang, wl, a.max_images)
        print(f"{r[0]:<42} {r[1]:>7} {r[2]:>7} {r[3]:>7} {r[4]:>7} {r[5]:>7}")

if __name__ == "__main__":
    main()
