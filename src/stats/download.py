"""Téléchargement des tableaux prédéfinis d'EDEN (entrepôt de données de la BCEAO) et manifeste.

Usage : python -m src.stats.download [--only ID ...] [--lot N] [--force]
"""
import argparse
import csv
import hashlib
import io
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

URL = "https://edenpub.bceao.int/rapportPredefini.php"
# Les 8 États de l'UMOA et l'agrégat de l'Union (Z).
LOCALITIES = "B;C;A;S;D;H;K;T;Z"
PAUSE_SECONDS = 2.0
MAX_TOTAL_BYTES = 60_000_000
FREQUENCIES = {"annuelle": "A", "mensuelle": "M"}
MANIFEST_FIELDS = ["id", "code", "titre", "frequence", "url", "parametres", "date_extraction",
                   "octets", "sha256"]

STATS_DIR = Path(__file__).resolve().parents[2] / "corpus" / "stats"


class DownloadError(Exception):
    """Téléchargement refusé : rien n'est écrit."""


def check_url(url: str) -> None:
    """Liste blanche : HTTPS vers edenpub.bceao.int, rien d'autre."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "edenpub.bceao.int":
        raise DownloadError(f"adresse refusée : {url}")


class EdenRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urllib_transport(url: str, data: dict, max_bytes: int | None, *handlers) -> tuple[str, bytes]:
    """POST réel. La vérification HTTPS est celle, par défaut, de Python."""
    check_url(url)
    opener = urllib.request.build_opener(EdenRedirects, *handlers)
    with opener.open(url, urllib.parse.urlencode(data).encode("ascii"), timeout=180) as response:
        body = response.read(-1 if max_bytes is None else max_bytes)
        announced = response.headers.get("Content-Length")
        # Une lecture arrêtée au plafond est traitée par l'appelant, pas ici.
        if announced and len(body) != max_bytes and len(body) != int(announced):
            raise DownloadError(f"réponse coupée : {len(body)} octets sur {announced}")
        return response.geturl(), body


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def has_data(body: bytes) -> bool:
    """Vrai si la page contient un tableau de données (au moins un code de série)."""
    text = body.decode("latin-1")
    return "TauxDirectorTable" in text and re.search(r"<td>[A-Z]{3}[A-Z0-9]{7,}</td>", text) is not None


def write_atomic(path: Path, content: bytes) -> None:
    """Écrit à côté puis renomme : jamais de fichier à moitié écrit."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def write_manifest(path: Path, entries: dict[str, dict]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries[key] for key in sorted(entries, key=int))
    write_atomic(path, buffer.getvalue().encode("utf-8"))


def build_params(table: dict) -> str:
    """Paramètres de la requête, bornes lues dans tableaux.csv."""
    if FREQUENCIES[table["frequence"]] == "A":
        return f"A*{LOCALITIES}*{table['debut']}*{table['fin']}*1*l"
    return f"M*{LOCALITIES}*1;{table['debut']}*12;{table['fin']}*1*l"


def download(tables_path: Path, raw_dir: Path, manifest_path: Path, transport, *,
             only=None, lot: int = 1, force: bool = False, sleep=time.sleep,
             max_total: int = MAX_TOTAL_BYTES) -> None:
    """Télécharge les tableaux demandés (par défaut ceux du lot 1) et tient le manifeste."""
    tables = read_csv(tables_path)
    unknown = sorted(set(only or []) - {t["id"] for t in tables})
    if unknown:
        raise DownloadError(f"tableaux absents de tableaux.csv : {', '.join(unknown)}")
    selected = [t for t in tables if (t["id"] in only if only else int(t["lot"]) == lot)]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = {e["id"]: e for e in read_csv(manifest_path)} if manifest_path.exists() else {}
    total = 0
    requested = False
    for table in selected:
        target = raw_dir / f"tab_{table['id']}.html"
        entry = manifest.get(table["id"])
        if (not force and entry and target.exists()
                and hashlib.sha256(target.read_bytes()).hexdigest() == entry["sha256"]):
            print(f"{table['code']} : déjà présent")
            continue
        params = build_params(table)
        data = {"idTab": table["id"], "frequence": FREQUENCIES[table["frequence"]], "params": params}
        if requested:
            sleep(PAUSE_SECONDS)
        requested = True
        # Un octet de plus que le reste autorisé : de quoi voir le dépassement sans tout lire.
        final_url, body = transport(URL, data, max_total - total + 1)
        check_url(final_url)
        total += len(body)
        if total > max_total:
            raise DownloadError(f"plafond de {max_total} octets dépassé au tableau {table['id']}")
        if not body.rstrip().endswith(b"</html>"):
            raise DownloadError(f"tableau {table['id']} : réponse coupée (pas de </html> final)")
        if not has_data(body):
            raise DownloadError(f"tableau {table['id']} : page sans tableau de données")
        write_atomic(target, body)
        manifest[table["id"]] = {
            **{key: table[key] for key in ("id", "code", "titre", "frequence")},
            "url": URL, "parametres": params, "date_extraction": date.today().isoformat(),
            "octets": len(body), "sha256": hashlib.sha256(body).hexdigest(),
        }
        write_manifest(manifest_path, manifest)
        print(f"{table['code']} : {len(body)} octets")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Télécharge les tableaux EDEN de la BCEAO.")
    parser.add_argument("--only", nargs="+", metavar="ID", help="identifiants de tableaux")
    parser.add_argument("--lot", type=int, default=1, help="lot de tableaux.csv (1 par défaut)")
    parser.add_argument("--force", action="store_true", help="retélécharger même si présent")
    args = parser.parse_args(argv)
    download(STATS_DIR / "tableaux.csv", STATS_DIR / "raw", STATS_DIR / "manifeste.csv",
             urllib_transport, only=args.only, lot=args.lot, force=args.force)


if __name__ == "__main__":
    main()
