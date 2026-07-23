#!/usr/bin/env python3
"""Descarga documentada de los datos crudos del proyecto.

Uso
---
    python scripts/descargar_datos.py            # descarga si falta
    python scripts/descargar_datos.py --forzar   # vuelve a descargar

Fuentes
-------
1. Indices geomagneticos y solares (Kp, ap, Ap, SN, F10.7), un registro por dia
   desde 1932-01-01. GFZ German Research Centre for Geosciences, Observatorio
   Geomagnetico de Niemegk.
       https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt
   Licencia: CC BY 4.0 (el numero de manchas solares SN incluido en ese archivo
   se rige por CC BY-NC 4.0).
   Cita: Matzka, J., Stolle, C., Yamazaki, Y., Bronkalla, O. y Morschhauser, A.
   (2021). The geomagnetic Kp index and derived indices of geomagnetic activity.
   Space Weather, 19. https://doi.org/10.1029/2020SW002641

2. Numero diario total de manchas solares (dataset de respaldo).
   WDC-SILSO, Real Observatorio de Belgica, Bruselas.
       https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.txt
   Licencia: CC BY-NC 4.0.
   Cita: Clette, F. y Lefevre, L. (2016). The New Sunspot Number: assembling all
   corrections. Solar Physics, 291. https://doi.org/10.1007/s11207-016-1014-y

El script deja constancia de la fecha de descarga y del hash SHA-256 de cada
archivo en data/raw/PROCEDENCIA.json, de modo que cualquier persona pueda
verificar que analizo exactamente los mismos bytes que nosotros.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR_RAW = RAIZ / "data" / "raw"

FUENTES = {
    "kp_ap_sn_f107_since_1932.txt": {
        "url": "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt",
        "descripcion": "Kp, ap, Ap, SN y F10.7 diarios desde 1932 (GFZ Potsdam)",
        "licencia": "CC BY 4.0 (SN: CC BY-NC 4.0)",
    },
    "silso_sn_d_tot_v2.0.txt": {
        "url": "https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.txt",
        "descripcion": "Numero diario total de manchas solares v2.0 (WDC-SILSO)",
        "licencia": "CC BY-NC 4.0",
    },
    "kp_formato.txt": {
        "url": "https://kp.gfz.de/app/format/Kp_ap_Ap_SN_F107_format.txt",
        "descripcion": "Descripcion oficial del formato de los archivos GFZ",
        "licencia": "CC BY 4.0",
        "opcional": True,
    },
}


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar(nombre: str, meta: dict, forzar: bool) -> dict | None:
    destino = DIR_RAW / nombre
    if destino.exists() and not forzar:
        print(f"[=] {nombre} ya existe ({destino.stat().st_size/1e6:.1f} MB)")
    else:
        print(f"[>] descargando {nombre} desde {meta['url']}")
        try:
            peticion = urllib.request.Request(
                meta["url"], headers={"User-Agent": "MCC002-UNI/1.0 (proyecto academico)"}
            )
            with urllib.request.urlopen(peticion, timeout=180) as resp:
                contenido = resp.read()
        except Exception as exc:  # pragma: no cover - depende de la red
            if meta.get("opcional"):
                print(f"[!] fuente opcional no disponible ({exc}); se continua")
                return None
            print(f"[X] fallo la descarga de {nombre}: {exc}", file=sys.stderr)
            raise
        destino.write_bytes(contenido)
        print(f"[+] guardado en {destino} ({len(contenido)/1e6:.1f} MB)")

    return {
        "archivo": nombre,
        "url": meta["url"],
        "descripcion": meta["descripcion"],
        "licencia": meta["licencia"],
        "bytes": destino.stat().st_size,
        "sha256": sha256(destino),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forzar", action="store_true", help="vuelve a descargar aunque exista")
    args = parser.parse_args()

    DIR_RAW.mkdir(parents=True, exist_ok=True)
    registros = []
    for nombre, meta in FUENTES.items():
        info = descargar(nombre, meta, args.forzar)
        if info is not None:
            registros.append(info)

    procedencia = {
        "descargado_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "fuentes": registros,
    }
    (DIR_RAW / "PROCEDENCIA.json").write_text(
        json.dumps(procedencia, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[+] procedencia registrada en {DIR_RAW/'PROCEDENCIA.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
