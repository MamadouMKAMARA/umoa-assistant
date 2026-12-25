"""Affichage de la page dans Chrome sans interface : le serveur est remplacé par des réponses toutes faites.

Les réponses viennent de `src.app.view` (modules factices, base factice). Sauté si Chrome est absent.
"""
import glob
import html
import json
import re
import subprocess
from pathlib import Path

import pytest

from src.app.view import answer
from src.registry import load_registry_or_exit
from src.retrieval.index import ROOT
from src.router.ask import build_modules
from tests.stats_base import build
from tests.test_app import INFLATION, Q011, real_texts

PAGE = ROOT / "src" / "app" / "page.html"
BROWSERS = sorted(glob.glob(str(Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-*/*/"
                                              "chrome-headless-shell")))
pytestmark = pytest.mark.skipif(not BROWSERS, reason="Chrome sans interface absent (chrome-headless-shell)")
UNEMPLOYMENT = "Quel est le taux de chômage au Mali en 2022 ?"

# Le faux serveur : une réponse par envoi, dans l'ordre ; `null` : jamais de réponse.
STUB = """<script>window.ERR=[];addEventListener('error',e=>ERR.push(e.message));window.SENT=[];
window.fetch=(url,opt)=>{if(url==='/etat')return Promise.resolve(new Response('{"avis":[]}'));
SENT.push(JSON.parse(opt.body));const next=REPLIES.shift();
return next?Promise.resolve(new Response(JSON.stringify(next[1]),{status:next[0]})):new Promise((ok,ko)=>
opt.signal.addEventListener('abort',()=>ko(new DOMException('', 'AbortError'))))};</script>"""
DRIVER = """<script>(async()=>{
const wait=()=>new Promise(r=>setTimeout(r,30)),q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const cards=()=>all('#reponse article').map(a=>({text:a.innerText,
 spans:[...a.querySelectorAll('[class]')].map(n=>[n.className,n.textContent]),
 volets:[...a.querySelectorAll('details')].map(d=>[d.querySelector('summary').textContent,d.open]),
 marks:[...a.querySelectorAll('mark')].map(n=>n.textContent)}));
const enter=shift=>q('#question').dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',shiftKey:shift,bubbles:true,cancelable:true}));
const out={};
SCENARIO
out.errors=ERR;const p=document.createElement('pre');p.id='sonde';p.textContent=JSON.stringify(out);document.body.append(p)})();</script>"""


@pytest.fixture(scope="module")
def registry():
    return load_registry_or_exit(ROOT / "corpus" / "inventaire.csv")


@pytest.fixture
def replies(tmp_path, registry):
    """(question, sortie du modèle, textes cités) -> ce que le serveur enverrait à la page."""
    base = build(tmp_path)
    figures = build_modules(no_llm=True, stats_dir=base, figures_trace_path=tmp_path / "c.jsonl", embed=None)

    def reply(question, output="", *codes, chosen_series=False):
        modules = {"chiffres": figures["chiffres"], "textes": real_texts(registry, output, *codes)}
        return [200, answer(question, modules, registry, base, chosen_series=chosen_series)[0]]

    return reply


@pytest.fixture
def play(tmp_path):
    def run(scenario, replies=(), width=1280):
        page = PAGE.read_text(encoding="utf-8")
        stub = f"<script>window.REPLIES={json.dumps(list(replies), ensure_ascii=False)};</script>" + STUB
        page = page.replace("<head>", "<head>" + stub.replace("</script><script>", ";"), 1)
        page = page.replace("</body>", DRIVER.replace("SCENARIO", scenario) + "</body>", 1)
        copy = tmp_path / "page.html"
        copy.write_text(page, encoding="utf-8")
        result = subprocess.run(
            [BROWSERS[-1], "--no-sandbox", "--disable-gpu", f"--window-size={width},900",
             "--virtual-time-budget=5000", "--dump-dom", copy.as_uri()], capture_output=True, text=True, timeout=90)
        found = re.search(r'<pre id="sonde">(.*?)</pre>', result.stdout, re.S)
        assert found, result.stderr[-800:]
        out = json.loads(html.unescape(found[1]))
        assert out["errors"] == []
        return out

    return run


ASK = "await demander(%s);await wait();out.cards=cards();out.annonce=q('#annonce').textContent;"


def ask(question):
    return ASK % json.dumps(question, ensure_ascii=False)


def classed(card, name):
    return [text for classes, text in card["spans"] if name in classes.split()]


def test_number_alert_status_model_text_and_unsourced_badge_are_shown(play, replies):
    reply = replies(Q011, "Le délai est de deux mois [1]. Il passe à six mois.", "LBC-01")
    card, = play(ask(Q011), [reply])["cards"]
    assert classed(card, "alerte") == ["Ce nombre ne figure pas dans l'article cité : six mois"]
    assert classed(card, "statut") == ["Texte modèle, applicable selon la loi adoptée par chaque État"]
    assert classed(card, "sans-source") == ["sans source"] and classed(card, "renvoi") == ["LBC-01, art. 12"]


def test_the_whole_article_is_in_a_panel_opened_on_the_marked_sentence(play, replies):
    card, = play(ask(Q011), [replies(Q011, "Le délai est de deux mois [1].", "LBC-03")])["cards"]
    assert ["Lire l'article entier", True] in card["volets"]
    mark, = card["marks"]
    assert "deux (2) mois" in mark and "élabore un rapport annuel" in card["text"]


def test_a_repealed_answer_is_announced_before_the_answer(play, replies):
    card, = play(ask(Q011), [replies(Q011, "Le délai est de deux mois [1].", "LBC-05")])["cards"]
    alert = "Cette réponse s'appuie seulement sur un texte abrogé, remplacé par LBC-03."
    assert card["text"].index(alert) < card["text"].index("Le délai est de deux mois")
    assert classed(card, "renvoi") == ["LBC-05, art. 12 · abrogé"] and classed(card, "abroge")


def test_one_repealed_citation_among_others_has_its_own_badge(play, replies):
    card, = play(ask(Q011), [replies(Q011, "Le délai est de deux mois [1][2].", "LBC-05", "LBC-03")])["cards"]
    assert classed(card, "renvoi") == ["LBC-05, art. 12 · abrogé", "LBC-03, art. 12"]
    assert [text for classes, text in card["spans"] if classes == "renvoi abroge"] == ["LBC-05, art. 12 · abrogé"]


def test_a_figure_answer_shows_its_source_line(play, replies):
    card, = play(ask(INFLATION), [replies(INFLATION)])["cards"]
    assert classed(card, "source")[0].startswith("Source : BCEAO, base EDEN, tableau 7")


def test_choosing_a_series_says_so_to_the_server_and_keeps_the_texts_part(play, replies):
    mixed = f"Au Mali, quel était le taux de chômage en 2022 ? {Q011}"
    first = replies(mixed, "Le délai est de deux mois [1].", "LBC-03")
    proposal = first[1]["parties"][0]["propositions"][0]
    second = replies(proposal, chosen_series=True)
    out = play(ask(mixed) + "q('.propositions button').click();await wait();await wait();"
               "out.apres=cards();out.sent=SENT;", [first, second])
    assert [s["serie_choisie"] for s in out["sent"]] == [False, True]
    assert len(out["apres"]) == 2 and "Mali, 2022" in out["apres"][0]["text"]
    assert "Le délai est de deux mois" in out["apres"][1]["text"]


@pytest.mark.parametrize("reply, said", [
    ([409, {"erreur": "Une autre question est en cours."}], "Erreur"),
    ([200, None], "Réponse affichée."),
])
def test_the_announcement_tells_an_error_from_an_answer(play, replies, reply, said):
    if reply[0] == 200:
        reply = replies(INFLATION)
    assert play(ask(INFLATION), [reply])["annonce"].startswith(said)


def test_enter_sends_once_keeps_the_focus_away_from_cancel_and_shift_enter_does_not_send(play):
    out = play("q('#question').focus();q('#question').value='Une question';enter(true);out.avant=SENT.length;enter(false);enter(false);"
               "await wait();out.focus=document.activeElement.id;out.apres=SENT.length;"
               "out.attente=!q('#attente').hidden;", [None])
    assert out["avant"] == 0 and out["apres"] == 1 and out["attente"] and out["focus"] == "question"


@pytest.mark.parametrize("width, expected", [(1280, 180), (800, 180), (390, None)])
def test_the_button_keeps_its_width_and_the_field_grows_with_a_long_question(play, width, expected):
    long = "Quel est le délai pour transmettre le rapport annuel ? " * 6
    out = play("out.court=q('#question').offsetHeight;const c=q('#question');c.value=" + json.dumps(long) +
               ";c.dispatchEvent(new Event('input'));out.long=c.offsetHeight;out.bouton=q('#envoyer').offsetWidth;"
               "out.debord=document.documentElement.scrollWidth-innerWidth;", width=width)
    assert out["long"] > out["court"] and out["debord"] <= 0
    if expected:
        assert out["bouton"] == expected
