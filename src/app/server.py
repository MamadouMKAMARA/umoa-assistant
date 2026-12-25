"""Serveur local de l'interface (D-063) : bibliothèque standard, `127.0.0.1` seulement.

Usage : `python -m src.app [--port 8000] [--model M] [--no-llm] [--delai 180] [--open]`

Il ne calcule rien : il appelle le routeur et rend sa réponse en JSON.
"""
import argparse
import base64
import errno
import hashlib
import json
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.app.view import answer
from src.generation.answer import LLM_MODEL, REFERENCE_INDEX_DIR, llm_model_problem
from src.registry import load_registry_or_exit
from src.retrieval.index import EMBEDDING_MODEL, ROOT, canonical_model
from src.router import ask as router
from src.stats import ask as stats
from src.stats.download import STATS_DIR

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("page.html")
FONTS = ROOT / "demo" / "maquette" / "polices"
FONT_PATHS = {f"/polices/{name}-{weight}.woff2" for name in ("sans", "serif", "etroit") for weight in (400, 700)}
MAX_QUESTION = 1000
MAX_BODY = 16_384  # 1 000 caractères, même tous échappés en JSON
DELAY = 180  # secondes ; une question mixte a pris 85 s à froid (essai du 25 décembre 2026, 8 Go)
BUSY = "Une autre question est en cours de traitement. Réessayez dans un instant."
LATE = ("La question a dépassé le délai prévu. Le calcul tourne encore : réessayez dans un instant et, si le message "
        "revient, relancez l'application.")
STUCK = ("Le calcul précédent dépasse le délai et n'est pas terminé. Relancez l'application (Ctrl-C dans le terminal, "
         "puis la même commande).")
FAILED = "Un problème est survenu. La question n'a pas reçu de réponse."


def _policy(page: str) -> str:
    """Politique de contenu : seuls le script et le style de la page, reconnus à leur empreinte."""

    def digest(tag):
        block = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.S)[1]
        return f"'sha256-{base64.b64encode(hashlib.sha256(block.encode('utf-8')).digest()).decode()}'"

    return (f"default-src 'none'; script-src {digest('script')}; style-src {digest('style')}; font-src 'self'; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class _Handler(BaseHTTPRequestHandler):
    timeout = 30  # un envoi qui n'arrive pas ne bloque pas un fil indéfiniment

    def log_message(self, *args):  # ni les questions ni les adresses ne sont journalisées à l'écran
        pass

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        for name, value in {
            "Content-Type": kind, "Content-Length": str(len(body)), "Content-Security-Policy": self.server.policy,
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
        }.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"erreur": message})

    def send_error(self, code, message=None, explain=None):  # méthode inconnue, requête mal formée…
        self._error(405 if code == 501 else code, "Demande non prise en charge.")

    def _local(self) -> bool:
        """`Host` et `Origin` doivent désigner ce serveur : un autre site ne peut pas l'interroger."""
        port = self.server.server_address[1]
        hosts = {f"{HOST}:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts}):
            return True
        self._error(403, "Demande refusée : cette interface ne répond qu'à sa propre page.")
        return False

    def do_GET(self):
        if not self._local():
            return
        if self.path == "/":
            self._send(200, self.server.page, "text/html; charset=utf-8")
        elif self.path == "/etat":
            self._json(200, {"avis": self.server.notices})
        elif self.path in FONT_PATHS:
            self._send(200, (FONTS / self.path.rsplit("/", 1)[1]).read_bytes(), "font/woff2")
        else:
            self._error(404, "Page introuvable.")

    def do_POST(self):
        if not self._local():
            return
        if self.path != "/question":
            return self._error(404, "Page introuvable.")
        if self.headers.get_content_type() != "application/json":
            return self._error(415, "Demande non prise en charge.")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAX_BODY:
            return self._error(413, f"Question trop longue : {MAX_QUESTION} caractères au plus.")
        try:
            data = json.loads(self.rfile.read(int(length)))
            question = data["question"].strip()
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return self._error(400, "Demande illisible.")
        if not question:
            return self._error(400, "Écrivez une question.")
        if len(data["question"]) > MAX_QUESTION:
            return self._error(400, f"Question trop longue : {MAX_QUESTION} caractères au plus.")
        self._answer(question, data.get("serie_choisie") is True)

    def _answer(self, question: str, chosen_series: bool) -> None:
        """Une seule question à la fois ; au-delà du délai, la page reprend la main mais le calcul continue :
        un fil Python ne s'arrête pas de l'extérieur."""
        server = self.server
        if not server.busy.acquire(blocking=False):
            late = time.monotonic() - server.started >= server.delay
            return self._error(503, STUCK) if late else self._error(409, BUSY)
        server.started = time.monotonic()
        result, done = [], threading.Event()

        def work():
            try:
                shown, trace = answer(question, server.modules, server.registry, server.stats_dir,
                                      chosen_series=chosen_series)
                stats._append(server.trace_path, trace)
                result.append(shown)
            except (Exception, SystemExit) as error:
                print(f"Question non traitée : {type(error).__name__}: {error}", file=sys.stderr)
            finally:
                server.busy.release()
                done.set()

        threading.Thread(target=work, daemon=True).start()
        if not done.wait(server.delay):
            return self._error(504, LATE)
        if not result:
            return self._error(500, FAILED)
        self._json(200, result[0])


class _Server(ThreadingHTTPServer):
    daemon_threads = True  # Ctrl-C n'attend pas la question en cours

    def handle_error(self, request, client_address):  # page fermée en cours de route : rien à afficher
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def make_server(port: int, modules: dict, registry, stats_dir, notices: list[str], trace_path,
                delay: float = DELAY) -> _Server:
    """Le serveur prêt à servir, lié à `127.0.0.1` ; `port=0` : un port libre."""
    server = _Server((HOST, port), _Handler)
    server.page = PAGE.read_bytes()
    server.policy = _policy(server.page.decode("utf-8"))
    server.modules, server.registry, server.stats_dir = modules, registry, stats_dir
    server.notices, server.trace_path, server.busy = notices, Path(trace_path), threading.Lock()
    server.delay, server.started = delay, 0.0
    return server


def notices(model: str, no_llm: bool, stats_dir, index_dir, list_models=None) -> list[str]:
    """Ce qui manque au lancement, dit à l'écran ; l'interface démarre quand même."""
    said = []
    search = llm_model_problem(EMBEDDING_MODEL, list_models)
    answering = None if no_llm else llm_model_problem(model, list_models)
    if no_llm:
        said.append("Lancée sans modèle de langue : pour les textes, les passages trouvés sont montrés sans réponse "
                    "rédigée.")
    if (answering or search or "").startswith("Ollama ne répond pas"):
        said.append("Ollama n'est pas lancé : les textes sont indisponibles, les chiffres sont lus sans modèle. "
                    "Démarrez Ollama, puis relancez l'application.")
    else:
        if answering:
            said.append(f"Le modèle {model} n'est pas installé : les textes sont indisponibles, les chiffres sont "
                        f"lus sans modèle (installation : voir le README).")
        if search:
            said.append(f"Le modèle de recherche {EMBEDDING_MODEL} n'est pas installé : les textes sont "
                        "indisponibles (installation : voir le README).")
    if not (Path(index_dir) / "meta.json").exists():
        said.append("L'index des textes n'est pas construit : les textes sont indisponibles (voir le README).")
    if not (Path(stats_dir) / "stats.sqlite").exists():
        said.append("La base des statistiques n'est pas construite : les chiffres sont indisponibles "
                    "(voir le README).")
    return said


def main(argv=None, open_browser=webbrowser.open) -> None:
    parser = argparse.ArgumentParser(description="Interface locale de l'assistant, sur ce poste seulement.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=canonical_model, default=LLM_MODEL, help="modèle local (Ollama)")
    parser.add_argument("--no-llm", action="store_true", help="sans modèle de réponse")
    parser.add_argument("--delai", type=float, default=DELAY, help="secondes avant d'abandonner l'attente")
    parser.add_argument("--open", action="store_true", help="ouvre la page dans le navigateur")
    args = parser.parse_args(argv)
    registry = load_registry_or_exit(ROOT / "corpus" / "inventaire.csv")
    try:
        server = make_server(args.port, router.build_modules(args.model, args.no_llm), registry, STATS_DIR,
                             notices(args.model, args.no_llm, STATS_DIR, REFERENCE_INDEX_DIR), router.TRACE_PATH,
                             args.delai)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(f"Le port {args.port} est déjà utilisé : choisissez-en un autre avec --port.") from None
    url = f"http://{HOST}:{server.server_address[1]}/"
    print(f"Assistant sur {url} (Ctrl-C pour arrêter)", flush=True)
    for notice in server.notices:
        print(notice)
    try:
        if args.open:
            open_browser(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêté.")
    finally:
        server.server_close()
