"""Interface locale (phase 6, ticket 01) : modules factices pour les textes, base factice, aucun modèle."""
import base64
import hashlib
import http.client
import json
import re
import socket
import threading
import time

import pytest

from src.app.server import main, make_server, notices
from src.app.view import answer
from src.generation.answer import _envelope
from src.registry import load_registry_or_exit
from src.retrieval.index import ROOT
from src.router.ask import build_modules, texts_module, unsupported_numbers
from tests.stats_base import build


@pytest.fixture
def base(tmp_path):
    return build(tmp_path)


def test_router_modules_can_be_built_for_reuse_without_a_model(base, tmp_path):
    modules = build_modules(no_llm=True, stats_dir=base, figures_trace_path=tmp_path / "c.jsonl", embed=None)
    assert set(modules) == {"textes", "chiffres"}
    envelope = modules["chiffres"]("Quel était le taux d'inflation au Mali en 2022 ?")[0]
    assert envelope["module"] == "chiffres" and not envelope["refus"]["oui"]


INFLATION = "Quel était le taux d'inflation au Mali en 2022 ?"
# Réponse enregistrée (experiments/reponse-14b-cluster, Q011), article 12 de LBC-03.
Q011 = "Dans quel délai une banque doit-elle transmettre son rapport annuel, et à qui ?"
DEADLINE = "Dans un délai de deux mois, à la BCEAO et à son autorité de contrôle."


@pytest.fixture(scope="module")
def registry():
    return load_registry_or_exit(ROOT / "corpus" / "inventaire.csv")


def texts(refusal=None, warnings=(), statut="en vigueur", replaced=None, missing=()):
    """Module factice des textes : l'enveloppe d'une réponse enregistrée."""

    def call(question):
        source = {"unit_id": "LBC-03:art-12", "texte_id": "LBC-03", "article": "art. 12", "statut": statut,
                  "remplace_par": replaced, "extrait": "Article 12: Rapport…"}
        envelope = _envelope(refus=refusal) if refusal else _envelope(
            texte=f"{DEADLINE} [1]", sources=[source],
            affirmations=[{"texte": DEADLINE, "citations": ["LBC-03:art-12"]}])
        envelope["verification"]["avertissements"] += list(warnings)
        envelope["verification"]["nombres_absents"] = list(missing)
        return envelope, "", None

    return call


@pytest.fixture
def modules(base, tmp_path):
    figures = build_modules(no_llm=True, stats_dir=base, figures_trace_path=tmp_path / "c.jsonl", embed=None)
    return {"textes": texts(), "chiffres": figures["chiffres"]}


def test_a_figure_answer_shows_module_reason_source_table_query_and_duration(modules, base, registry):
    shown, _ = answer(INFLATION, modules, registry, base, clock=iter([1.0, 1.4]).__next__)
    assert shown["module"] == "chiffres" and shown["raisons"] and shown["duree"] == "0,4 s"
    part, = shown["parties"]
    assert not part["refus"] and part["transmise"] is None
    assert any("Mali, 2022" in line for line in part["paragraphes"])
    assert part["source_chiffres"].startswith("Source : BCEAO, base EDEN, tableau 7")
    assert part["sql"].startswith("SELECT")
    assert not any(line.startswith("Source :") for line in part["paragraphes"])


def test_a_text_answer_cites_each_article_with_the_status_of_its_text(modules, base, registry):
    modules["textes"] = texts(statut="abrogé", replaced="LBC-01", missing=["deux mois"])
    shown, _ = answer(Q011, modules, registry, base)
    part, = shown["parties"]
    assert part["affirmations"] == [{"texte": DEADLINE, "renvois": ["LBC-03, art. 12"]}]
    source, = part["sources"]
    assert source["titre"] == registry["LBC-03"]["titre"] and source["reference"] == "LBC-03, art. 12"
    assert source["statut"] == "Abrogé, remplacé par LBC-01" and source["abroge"]
    assert part["alertes"] == ["Ce nombre ne figure pas dans l'article cité : deux mois"]


def test_a_mixed_answer_keeps_two_parts_and_shows_what_each_one_received(modules, base, registry):
    question = f"Au Mali, quel était le taux d'inflation en 2022 ? {Q011}"
    shown, _ = answer(question, modules, registry, base)
    assert shown["module"] == "mixte" and [p["module"] for p in shown["parties"]] == ["chiffres", "textes"]
    assert all(p["transmise"] for p in shown["parties"])


def test_a_removed_introduction_shows_the_transmitted_question(modules, base, registry):
    shown, _ = answer(f"Pour mon mémoire : {INFLATION[0].lower()}{INFLATION[1:]}", modules, registry, base)
    assert shown["parties"][0]["transmise"] == INFLATION


@pytest.mark.parametrize("question, sentence", [
    ("Quel est le taux de chômage au Mali en 2022 ?", "Je ne comprends pas ce mot : « chômage »."),
    ("Quel était le taux d'inflation au Mali en 2035 ?", "Cette donnée n'est pas publiée pour cette année."),
    ("Comment préparer un gâteau au chocolat ?",
     "Cette question ne porte ni sur la réglementation bancaire ni sur les statistiques."),
])
def test_a_refusal_says_why_in_plain_words(modules, base, registry, question, sentence):
    shown, _ = answer(question, modules, registry, base)
    part, = shown["parties"]
    assert part["refus"] and part["motif"] == sentence
    assert not part["paragraphes"] and not part["affirmations"]


@pytest.mark.parametrize("refusal, sentence", [
    ("aucune disposition pertinente", "Les textes consultés ne contiennent rien d'assez proche de la question."),
    ("abstention du LLM", "Le modèle dit que les passages trouvés ne permettent pas de répondre."),
    ("citations invalides", "La réponse du modèle ne citait pas correctement ses sources : elle n'est pas affichée."),
])
def test_a_text_refusal_says_why_in_plain_words(modules, base, registry, refusal, sentence):
    modules["textes"] = texts(refusal)
    shown, _ = answer(Q011, modules, registry, base)
    assert shown["parties"][0]["motif"] == sentence


def test_proposed_series_are_offered_without_any_figure(modules, base, registry):
    shown, _ = answer("Quel est le taux de chômage au Mali en 2022 ?", modules, registry, base)
    part, = shown["parties"]
    assert part["propositions"] and all(isinstance(q, str) for q in part["propositions"])
    assert part["source_chiffres"] == "" and part["sql"] is None and shown["enveloppe"]["lignes"] == []


@pytest.mark.parametrize("error, sentence", [
    (ConnectionError("[Errno 61] Connection refused /secret/path"), "La partie textes n'a pas pu répondre."),
    (RuntimeError("Ollama ne répond pas ([Errno 61]) : la recherche a besoin de `ollama serve`."),
     "Ollama n'est pas lancé : la partie textes est indisponible. Démarrez Ollama, puis reposez la question."),
])
def test_an_unavailable_module_never_shows_a_technical_error(modules, base, registry, error, sentence):
    def broken(question):
        raise error

    modules["textes"] = broken
    shown, _ = answer(Q011, modules, registry, base)
    assert shown["parties"][0]["motif"] == sentence
    assert "Errno" not in str(shown)


def test_a_chosen_series_goes_straight_to_the_figures(modules, base, registry):
    modules["textes"] = None  # ne doit pas être appelé
    shown, trace = answer(INFLATION, modules, registry, base, chosen_series=True)
    assert shown["module"] == "chiffres" and not shown["parties"][0]["refus"]
    assert trace["route"]["raisons"] == ["chiffres : série choisie à l'écran"]


# --- Serveur ---------------------------------------------------------------------------------------


@pytest.fixture
def serve(modules, base, registry, tmp_path):
    """Démarre le serveur sur un port libre ; rend une fonction d'appel HTTP."""
    servers = []

    def start(mods=None, notices=()):
        server = make_server(0, mods or modules, registry, base, list(notices), tmp_path / "app.jsonl")
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]

        def call(method, path, body=None, headers=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            payload = json.dumps(body) if isinstance(body, dict) else body
            sent = {"Content-Type": "application/json", **(headers or {})}
            connection.request(method, path, payload, sent)
            response = connection.getresponse()
            data = response.read().decode("utf-8", "replace")
            connection.close()
            return response.status, dict(response.getheaders()), data

        call.port, call.server = port, server
        return call

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_the_server_answers_a_question_with_the_envelope_and_writes_its_trace(serve, tmp_path):
    call = serve()
    status, headers, data = call("POST", "/question", {"question": INFLATION})
    shown = json.loads(data)
    assert status == 200 and headers["Content-Type"].startswith("application/json")
    assert shown["module"] == "chiffres" and shown["enveloppe"]["module"] == "chiffres"
    assert json.loads((tmp_path / "app.jsonl").read_text(encoding="utf-8"))["question"] == INFLATION


def test_the_server_listens_on_the_loopback_address_only(serve):
    assert serve().server.server_address[0] == "127.0.0.1"


@pytest.mark.parametrize("headers", [
    {"Host": "exemple.test"}, {"Origin": "http://exemple.test"}, {"Origin": "null"},
])
def test_a_foreign_host_or_origin_is_rejected(serve, headers):
    status, _, data = serve()("POST", "/question", {"question": INFLATION}, headers)
    assert status == 403 and "paragraphes" not in data


def test_the_local_origin_is_accepted_and_a_foreign_host_cannot_read_the_page(serve):
    call = serve()
    origin = {"Origin": f"http://localhost:{call.port}", "Host": f"localhost:{call.port}"}
    assert call("POST", "/question", {"question": INFLATION}, origin)[0] == 200
    assert call("GET", "/", headers={"Host": "exemple.test"})[0] == 403


@pytest.mark.parametrize("body, headers, status", [
    ({"question": "a" * 1001}, None, 400),
    ({"question": "   "}, None, 400),
    ({"question": 3}, None, 400),
    ("pas du JSON", None, 400),
    ({"question": INFLATION}, {"Content-Type": "text/plain"}, 415),
    (None, {"Content-Length": "100000"}, 413),
])
def test_a_bad_or_oversized_question_is_rejected_with_a_plain_message(serve, body, headers, status):
    code, _, data = serve()("POST", "/question", body, headers)
    assert code == status and json.loads(data)["erreur"] and "Traceback" not in data


def test_a_question_of_exactly_1000_characters_is_accepted(serve):
    assert serve()("POST", "/question", {"question": INFLATION.ljust(999, " ") + "?"})[0] == 200


@pytest.mark.parametrize("method, path", [("GET", "/absent"), ("GET", "/polices/../server.py"), ("PUT", "/")])
def test_unknown_requests_get_a_plain_error(serve, method, path):
    status, _, data = serve()(method, path)
    assert status in (404, 405) and "erreur" in data and "<html" not in data


def test_every_response_carries_a_strict_content_policy_matching_the_page(serve):
    call = serve()
    status, headers, page = call("GET", "/")
    policy = headers["Content-Security-Policy"]
    assert status == 200 and "default-src 'none'" in policy and "unsafe" not in policy and "*" not in policy
    for tag, name in (("script", "script-src"), ("style", "style-src")):
        block, = re.findall(rf"<{tag}>(.*?)</{tag}>", page, re.S)
        digest = base64.b64encode(hashlib.sha256(block.encode("utf-8")).digest()).decode()
        assert f"{name} 'sha256-{digest}'" in policy
    assert call("GET", "/etat")[1]["Content-Security-Policy"] == policy
    assert call("GET", "/absent")[1]["X-Content-Type-Options"] == "nosniff"


def test_the_page_loads_nothing_from_the_network_and_its_fonts_are_local(serve):
    call = serve()
    page = call("GET", "/")[2]
    assert not re.search(r"https?://|url\(['\"]?//|(src|href)=['\"]//|@import", page)
    for font in re.findall(r"url\(([^)]+\.woff2)\)", page):
        assert font.startswith("/polices/")
        status, headers, _ = call("GET", font)
        assert status == 200 and headers["Content-Type"] == "font/woff2"


def test_data_is_only_written_as_text_by_the_page():
    page = (ROOT / "src" / "app" / "page.html").read_text(encoding="utf-8")
    assert "textContent" in page
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", page)


def test_a_second_question_is_told_that_the_tool_is_busy_then_accepted(serve, modules):
    started, release = threading.Event(), threading.Event()

    def slow(question):
        started.set()
        assert release.wait(10)
        return texts()(question)

    call = serve({**modules, "textes": slow})
    first = threading.Thread(target=call, args=("POST", "/question", {"question": Q011}))
    first.start()
    assert started.wait(10)
    status, _, data = call("POST", "/question", {"question": INFLATION})
    assert status == 409 and "en cours" in json.loads(data)["erreur"]
    release.set()
    first.join()
    assert call("POST", "/question", {"question": INFLATION})[0] == 200


def test_an_unexpected_failure_shows_no_technical_trace(serve, monkeypatch):
    def broken(*args, **kwargs):
        raise KeyError("/secret/path")

    monkeypatch.setattr("src.app.server.answer", broken)
    status, _, data = serve()("POST", "/question", {"question": INFLATION})
    assert status == 500 and "secret" not in data and json.loads(data)["erreur"]


def test_the_page_shows_both_warnings_labels_the_answer_zone_and_offers_four_examples(serve):
    page = serve()("GET", "/")[2]
    assert "Projet personnel, non officiel" in page and "ne remplace pas un avis juridique" in page
    assert re.search(r'id="reponse"[^>]*aria-live="polite"', page)
    assert 'maxlength="1000"' in page and 'lang="fr"' in page and 'name="viewport"' in page
    assert len(re.findall(r'class="exemple"', page)) == 4
    assert "AbortController" in page and ":focus-visible" in page


def test_colour_pairs_of_the_page_reach_a_contrast_of_4_5_to_1():
    page = (ROOT / "src" / "app" / "page.html").read_text(encoding="utf-8")
    colours = dict(re.findall(r"--([a-z]+):(#[0-9A-Fa-f]{6})", page))

    def luminance(colour):
        channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        red, green, blue = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue

    pairs = [("encre", "feuille"), ("encre", "pale"), ("encre", "jaune"), ("doux", "feuille"), ("doux", "pale"),
             ("feuille", "toile"), ("jaune", "toile"), ("rouge", "feuille"), ("toile", "feuille")]
    for front, back in pairs:
        high, low = sorted((luminance(colours[front]), luminance(colours[back])), reverse=True)
        assert (high + 0.05) / (low + 0.05) >= 4.5, (front, back)


# --- Lancement -------------------------------------------------------------------------------------


def test_without_ollama_or_index_the_start_says_what_is_unavailable(base, tmp_path):
    def down():
        raise ConnectionError("refused")

    text = " ".join(notices("qwen2.5:3b", False, base, tmp_path / "absent", down))
    assert "Ollama n'est pas lancé" in text and "python -m" not in text and "chiffres" in text and "index des textes" in text
    assert "refused" not in text


def test_with_everything_installed_there_is_no_notice(base, tmp_path):
    (tmp_path / "meta.json").write_text("{}")
    assert notices("qwen2.5:3b", False, base, tmp_path, lambda: ["qwen2.5:3b", "bge-m3:latest"]) == []


def test_no_llm_is_said_on_screen(base, tmp_path):
    (tmp_path / "meta.json").write_text("{}")
    said, = notices("qwen2.5:3b", True, base, tmp_path, lambda: ["bge-m3:latest"])
    assert "sans modèle" in said


def test_the_command_serves_on_the_asked_port_opens_the_page_and_stops_cleanly_on_ctrl_c(monkeypatch, capsys):
    opened, ports = [], []

    def interrupted(server, *args):
        ports.append(server.server_address)
        raise KeyboardInterrupt

    monkeypatch.setattr("src.app.server._Server.serve_forever", interrupted)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    main(["--port", str(port), "--no-llm", "--open"], open_browser=opened.append)
    assert ports == [("127.0.0.1", port)] and opened == [f"http://127.0.0.1:{port}/"]
    out = capsys.readouterr()
    assert f"http://127.0.0.1:{port}/" in out.out and "Arrêté" in out.out and "Traceback" not in out.err


def test_a_busy_port_gives_a_clear_message(capsys):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(SystemExit) as stop:
            main(["--port", str(port), "--no-llm"])
    assert str(stop.value) == f"Le port {port} est déjà utilisé : choisissez-en un autre avec --port."


# --- Corrections de l'audit ------------------------------------------------------------------------

# LBC-03, art. 12 (corpus), dernier alinéa et début.
ARTICLE_12 = ("Article 12: Rapport de mise en œuvre du dispositif interne de prévention du BC/FT/FP \n"
              "L'institution financière élabore un rapport annuel.\n"
              "L'institution financière transmet le rapport mentionné au présent article à la BCEAO et à son \n"
              "autorité de contrôle, dans un délai de deux (2) mois à compter de la fin de l'exercice concerné. \n")


def real_texts(registry, output, *codes):
    """Le vrai module des textes : recherche et modèle factices, passages = LBC-0x, article 12."""
    chunks = [{"chunk_id": f"{code}:art-12#1", "unit_id": f"{code}:art-12", "texte_id": code, "articles": ["12"],
               "parties": [], "citable": True, "texte": ARTICLE_12, "score": 0.9} for code in codes]
    return texts_module("modele", search=lambda question, k: chunks, llm=lambda prompt: output, registry=registry)


def test_each_cited_article_comes_whole_with_the_sentence_of_the_delay_marked(modules, base, registry):
    modules["textes"] = real_texts(registry, "Le délai est de deux mois [1].", "LBC-03")
    shown, _ = answer(Q011, modules, registry, base)
    source, = shown["parties"][0]["sources"]
    assert "".join(text for text, _ in source["article"]) == ARTICLE_12
    marked, = [text for text, mark in source["article"] if mark]
    assert "deux (2) mois" in marked and marked.startswith("L'institution financière transmet")
    assert source["ouvert"] and len(source["extrait"]) < len(ARTICLE_12) + 1


def test_an_article_without_the_figure_of_the_answer_stays_closed(modules, base, registry):
    modules["textes"] = real_texts(registry, "Le rapport est annuel [1].", "LBC-03")
    source, = answer(Q011, modules, registry, base)[0]["parties"][0]["sources"]
    assert not source["ouvert"] and not any(mark for _, mark in source["article"])


@pytest.mark.parametrize("answered, flagged", [
    ("Le délai est de six mois.", ["six mois"]),
    ("Il faut conserver dix ans, puis quinze jours.", ["dix ans", "quinze jours"]),
    ("Le délai est de deux ans.", ["deux ans"]),
    ("Le délai est de 6 mois.", ["6 mois"]),
    ("Le délai est de dix-huit mois.", ["dix-huit mois"]),
    ("Le délai est de deux mois.", []),
    ("Le délai est de deux (2) mois.", []),
    ("Le délai est de 2 mois.", []),
    ("Un article le prévoit, une année sur deux.", []),
])
def test_delays_written_in_words_are_checked_against_the_article(answered, flagged):
    listed = ARTICLE_12 + "6. dresser une cartographie ;\n10. présenter les perspectives ;\n15. autre."
    assert unsupported_numbers(answered, [listed]) == flagged


def test_a_range_of_the_article_supports_both_ends():
    assert unsupported_numbers("Entre deux mois et six mois.", ["de deux à six mois"]) == []


def test_an_answer_resting_only_on_a_repealed_text_says_so_before_the_answer(modules, base, registry):
    modules["textes"] = real_texts(registry, "Le délai est de deux mois [1].", "LBC-05")
    part, = answer(Q011, modules, registry, base)[0]["parties"]
    assert part["alerte_tete"] == ("Cette réponse s'appuie seulement sur un texte abrogé, remplacé par LBC-03.")


def test_one_repealed_citation_among_others_raises_no_general_alert(modules, base, registry):
    modules["textes"] = real_texts(registry, "Le délai est de deux mois [1][2].", "LBC-05", "LBC-03")
    part, = answer(Q011, modules, registry, base)[0]["parties"]
    assert part["alerte_tete"] == "" and [s["abroge"] for s in part["sources"]] == [True, False]


def test_without_ollama_the_figures_say_it_without_any_technical_message(base, registry, tmp_path):
    def down():
        raise ConnectionError("Failed to connect. https://ollama.com/download")

    modules = build_modules(stats_dir=base, figures_trace_path=tmp_path / "c.jsonl", embed=None, list_models=down)
    for question in (INFLATION, f"Au Mali, quel était le taux d'inflation en 2022 ? {Q011}"):
        shown, _ = answer(question, modules, registry, base)
        assert "Ollama n'est pas lancé : chiffres lus sans modèle." in shown["parties"][0]["details"]
        assert not re.search(r"http|Errno|`|Failed|python -m", json.dumps(shown, ensure_ascii=False))


def test_a_refused_query_keeps_its_database_message_out_of_the_page(modules, base, registry):
    def refused(question):
        envelope = {**_envelope(refus="requête invalide"), "module": "chiffres", "sql": None}
        envelope["verification"]["avertissements"] = ["near \"SELEC\": syntax error"]
        return envelope, "", None

    modules["chiffres"] = refused
    shown, _ = answer(INFLATION, modules, registry, base)
    assert "syntax" not in json.dumps(shown)


def test_a_question_over_the_delay_gets_a_clear_message_then_the_tool_recovers(modules, registry, base, tmp_path):
    release = threading.Event()

    def stuck(question):
        release.wait(10)
        return texts()(question)

    server = make_server(0, {**modules, "textes": stuck}, registry, base, [], tmp_path / "t.jsonl", delay=0.2)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(question):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("POST", "/question", json.dumps({"question": question}),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = json.loads(response.read())
        connection.close()
        return response.status, data

    status, data = ask(Q011)
    assert status == 504 and "délai" in data["erreur"]
    status, data = ask(INFLATION)
    assert status == 503 and "relancez" in data["erreur"].lower()
    release.set()
    for _ in range(100):
        if ask(INFLATION)[0] == 200:
            break
        time.sleep(0.05)
    assert ask(INFLATION)[0] == 200
    server.shutdown()
    server.server_close()


def test_the_delay_is_ninety_seconds_unless_asked_otherwise(monkeypatch):
    delays = []

    def interrupted(server, *args):
        delays.append(server.delay)
        raise KeyboardInterrupt

    monkeypatch.setattr("src.app.server._Server.serve_forever", interrupted)
    main(["--port", "0", "--no-llm"])
    main(["--port", "0", "--no-llm", "--delai", "20"])
    assert delays == [180, 20]


def test_a_deeply_nested_request_is_a_plain_bad_request(serve):
    status, _, data = serve()("POST", "/question", "[" * 16000)
    assert status == 400 and json.loads(data)["erreur"] == "Demande illisible."
