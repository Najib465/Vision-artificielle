# diagnostic_crops.py
# Enregistre, pour les 5 premieres images ICDAR, chaque recadrage envoye
# a Tesseract (chemin exact du pipeline projet_ocr.py) dans crops\.
#
# Usage  :  python diagnostic_crops.py
# Sortie :  crops\img_N__pred-<r>__gt-<g>__att-<attendu>__lu-<lu>__conf-<c>.png
#           crops\_index.csv
#
# IMPORTANT : ce script IMPORTE projet_ocr.py (P) et reutilise SES fonctions
# (ordonner, elargir, decouper_quad, normaliser_zone, nettoyer, detecter_east,
#  lire_gt, apparier). Le recadrage est donc identique a celui du pipeline.

import os
import csv
import re
import sys

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

import projet_ocr as P

DOSSIER_IMAGES = os.path.join("icdar", "images")
DOSSIER_GT     = os.path.join("icdar", "gt")
DOSSIER_CROPS  = "crops"
MAX_IMAGES     = 5
EAST_MODEL     = "frozen_east_text_detection.pb"
EAST_TAILLE    = 640
SOURCE         = "gris"     # 'gris' ou 'binaire'
LANGUE         = None       # None -> P.choisir_langue()


def slug(s, maxlen=20):
    s = (s or "").strip()
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")
    return (s[:maxlen] if s else "vide")


def lire_sans_seuil(zone, langue):
    for psm in (7, 6):
        d = pytesseract.image_to_data(zone, lang=langue, output_type=Output.DICT,
                                      config=f"--oem 1 --psm {psm}")
        mots = [(t, float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip()]
        if mots:
            texte = P.nettoyer(" ".join(t for t, _ in mots))
            conf = sum(c for _, c in mots) / len(mots)
            return texte, conf, psm
    return "", 0.0, 0


def main():
    if not os.path.isdir(DOSSIER_IMAGES):
        print(f"[ERREUR] dossier introuvable : {DOSSIER_IMAGES}")
        sys.exit(1)

    os.makedirs(DOSSIER_CROPS, exist_ok=True)
    langue = LANGUE or P.choisir_langue()

    def cle(p):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p)]
    toutes = sorted([f for f in os.listdir(DOSSIER_IMAGES)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))], key=cle)
    images = toutes[:MAX_IMAGES]

    index_path = os.path.join(DOSSIER_CROPS, "_index.csv")
    index = open(index_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(index, delimiter=";")
    writer.writerow(["image", "rang_pred", "rang_gt", "attendu", "ignorer",
                     "lu", "conf", "psm", "largeur_px", "hauteur_px",
                     "source", "fichier"])

    for img_name in images:
        chemin = os.path.join(DOSSIER_IMAGES, img_name)
        image = cv2.imread(chemin)
        if image is None:
            print(f"[SKIP] illisible : {img_name}")
            continue
        base = os.path.splitext(img_name)[0]
        gt_path = os.path.join(DOSSIER_GT, f"gt_{base}.txt")
        verite = P.lire_gt(gt_path) if os.path.isfile(gt_path) else []

        quads, _ = P.detecter(image, "east", EAST_MODEL, EAST_TAILLE)
        paires = P.apparier(quads, verite) if verite else {}

        gris, _flou, binaire = P.pretraiter(image)
        src = binaire if SOURCE == "binaire" else gris

        n_valides = sum(1 for g in verite if not g["ignorer"])
        print(f"=== {img_name} : {len(quads)} zones EAST | "
              f"{n_valides} mots attendus (hors ###) | "
              f"{len(paires)} apparies (IoU>=0.5) ===")

        for i, q in enumerate(quads):
            k = paires.get(i)
            if k is not None:
                attendu = verite[k]["texte"]
                ignorer = verite[k]["ignorer"]
                rang_gt = k + 1
            else:
                attendu = "(non apparie)"
                ignorer = False
                rang_gt = ""

            q_ord = P.ordonner(q)
            q_el = P.elargir(q_ord)
            zone = P.decouper_quad(src, q_el)
            if zone is None:
                print(f"  [pred {i+1}] decouper_quad -> None (quad invalide)")
                continue
            zone = P.normaliser_zone(zone)

            lu, conf, psm = lire_sans_seuil(zone, langue)
            h, w = zone.shape[:2]

            fname = (f"{base}"
                     f"__pred-{i+1:02d}"
                     f"__gt-{str(rang_gt) if rang_gt else 'none'}"
                     f"__att-{slug(attendu, 16)}"
                     f"__lu-{slug(lu, 16)}"
                     f"__conf-{int(round(conf)):03d}.png")
            fpath = os.path.join(DOSSIER_CROPS, fname)
            cv2.imwrite(fpath, zone)

            writer.writerow([img_name, i + 1, rang_gt, attendu, int(ignorer),
                             lu, f"{conf:.1f}", psm, w, h, SOURCE, fname])
            print(f"  [pred {i+1:02d} / gt {rang_gt or '-'}] "
                  f"att='{attendu}' lu='{lu}' conf={conf:.0f}% "
                  f"zone={w}x{h} -> {fname}")

    index.close()
    print(f"\nOK. {len(images)} images traitees.")
    print(f"Recadrages : {os.path.abspath(DOSSIER_CROPS)}")
    print(f"Index      : {os.path.abspath(index_path)}")


if __name__ == "__main__":
    main()
