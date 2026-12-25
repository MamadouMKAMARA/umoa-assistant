"""Ticket 01 de la phase 4 : téléchargement des tableaux EDEN, sans réseau."""
import csv
import email.message
import io
import urllib.request
import urllib.response
from pathlib import Path

import pytest

from src.stats import download as dl

# Page minimale à la forme d'EDEN ; la valeur est celle de la source (tableau 21, KKKSR3072A0BP, 2023).
PAGE = (
    "<html><table class=\"TauxDirectorTable\"><tr><th>CODE</th><th>LIBELLE</th></tr>"
    "<tr><td>KKKSR3072A0BP</td><td>x</td><td>Pourcentage</td><td>Aucune</td>"
    "<td>s</td><td>t</td><td>m</td><td>5,900</td></tr></table></html>"
).encode("latin-1")

ROW_A = {"id": "21", "code": "TAUXINFL_A", "titre": "Inflation", "frequence": "annuelle",
         "debut": "2000", "fin": "2026", "lot": "1"}
ROW_M = {**ROW_A, "id": "22", "code": "TAUXINFL_M", "frequence": "mensuelle", "debut": "2015"}
ROW_LOT2 = {**ROW_A, "id": "5", "code": "IHPC", "lot": "2"}


def setup(tmp_path: Path, *rows) -> dict:
    tables = tmp_path / "tableaux.csv"
    with tables.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ROW_A))
        writer.writeheader()
        writer.writerows(rows or [ROW_A])
    return {"tables_path": tables, "raw_dir": tmp_path / "raw", "manifest_path": tmp_path / "manifeste.csv"}


class Transport:
    def __init__(self, body=PAGE, final_url=dl.URL):
        self.body, self.final_url, self.calls = body, final_url, []

    def __call__(self, url, data, max_bytes):
        self.calls.append((url, data))
        return self.final_url, self.body


def run(paths, transport, **kwargs):
    kwargs.setdefault("sleep", lambda seconds: None)
    return dl.download(transport=transport, **paths, **kwargs)


def test_posts_exact_eden_parameters_for_annual_and_monthly_tables_of_lot_one(tmp_path):
    transport = Transport()
    run(setup(tmp_path, ROW_A, ROW_M, ROW_LOT2), transport)
    assert transport.calls == [
        (dl.URL, {"idTab": "21", "frequence": "A", "params": "A*B;C;A;S;D;H;K;T;Z*2000*2026*1*l"}),
        (dl.URL, {"idTab": "22", "frequence": "M", "params": "M*B;C;A;S;D;H;K;T;Z*1;2015*12;2026*1*l"}),
    ]
    assert dl.URL == "https://edenpub.bceao.int/rapportPredefini.php"
    assert (tmp_path / "raw" / "tab_21.html").read_bytes() == PAGE


@pytest.mark.parametrize("url", [
    "https://example.org/rapportPredefini.php",
    "https://edenpub.bceao.int.example.org/x",
    "http://edenpub.bceao.int/rapportPredefini.php",
])
def test_refuses_any_url_outside_https_eden_including_after_redirect(tmp_path, url):
    paths = setup(tmp_path)
    with pytest.raises(dl.DownloadError):
        run(paths, Transport(final_url=url))
    assert not (tmp_path / "raw" / "tab_21.html").exists()
    # La redirection est refusée avant d'être suivie.
    with pytest.raises(dl.DownloadError):
        dl.EdenRedirects().redirect_request(None, None, 302, "Found", {}, url)


def test_waits_at_least_two_seconds_between_requests(tmp_path):
    events = []
    transport = Transport()
    run(setup(tmp_path, ROW_A, ROW_M), lambda *args: events.append("request") or transport(*args),
        sleep=lambda seconds: events.append(seconds))
    assert events[0] == events[-1] == "request" and len(events) == 3
    assert events[1] >= 2


def test_stops_when_the_run_exceeds_the_byte_cap(tmp_path):
    paths = setup(tmp_path, ROW_A, ROW_M)
    with pytest.raises(dl.DownloadError, match="plafond"):
        run(paths, Transport(), max_total=len(PAGE) + 1)
    assert (tmp_path / "raw" / "tab_21.html").exists()
    assert not (tmp_path / "raw" / "tab_22.html").exists()
    assert dl.MAX_TOTAL_BYTES == 60_000_000


@pytest.mark.parametrize("body", [
    b"<html><body>Accueil</body></html>",
    b"<table class=\"TauxDirectorTable\"><tr><th>CODE</th></tr></table>",
])
def test_refuses_a_page_without_data_table_and_overwrites_nothing(tmp_path, body):
    paths = setup(tmp_path)
    run(paths, Transport())
    manifest = paths["manifest_path"].read_bytes()
    with pytest.raises(dl.DownloadError):
        run(paths, Transport(body=body), force=True)
    assert (tmp_path / "raw" / "tab_21.html").read_bytes() == PAGE
    assert paths["manifest_path"].read_bytes() == manifest


def test_writes_atomically(tmp_path, monkeypatch):
    paths = setup(tmp_path)
    run(paths, Transport())

    def interrupted(source, target):
        raise OSError("interrompu")

    monkeypatch.setattr(dl.os, "replace", interrupted)
    with pytest.raises(OSError, match="interrompu"):
        run(paths, Transport(body=PAGE + b" "), force=True)
    assert (tmp_path / "raw" / "tab_21.html").read_bytes() == PAGE


def test_does_not_request_again_a_file_matching_the_manifest_unless_forced(tmp_path):
    paths = setup(tmp_path)
    run(paths, Transport())
    second = Transport()
    run(paths, second)
    assert second.calls == []
    forced = Transport()
    run(paths, forced, force=True)
    assert len(forced.calls) == 1
    (tmp_path / "raw" / "tab_21.html").write_bytes(b"altered")
    repair = Transport()
    run(paths, repair)
    assert len(repair.calls) == 1
    entry = dl.read_csv(paths["manifest_path"])[0]
    assert (entry["octets"], len(entry["sha256"])) == (str(len(PAGE)), 64)


def test_refuses_a_cut_response(tmp_path):
    paths = setup(tmp_path)
    with pytest.raises(dl.DownloadError, match="coupée"):
        run(paths, Transport(body=PAGE.removesuffix(b"</html>")))
    assert not (tmp_path / "raw" / "tab_21.html").exists()


class FakeEden(urllib.request.HTTPSHandler):
    """Remplace la couche HTTPS d'urllib : aucune connexion n'est ouverte."""

    def __init__(self, status=200, headers=(), body=PAGE):
        super().__init__()
        self.status, self.headers, self.body, self.requested = status, headers, body, []

    def https_open(self, request):
        self.requested.append(request.full_url)
        headers = email.message.Message()
        for name, value in self.headers if len(self.requested) == 1 else ():
            headers[name] = value
        status = self.status if len(self.requested) == 1 else 200
        response = urllib.response.addinfourl(io.BytesIO(self.body), headers, request.full_url, status)
        response.msg = "x"
        return response


def test_checks_the_announced_content_length(tmp_path):
    short = FakeEden(headers=[("Content-Length", str(len(PAGE) + 10))])
    with pytest.raises(dl.DownloadError, match="coupée"):
        dl.urllib_transport(dl.URL, {}, None, short)
    exact = FakeEden(headers=[("Content-Length", str(len(PAGE)))])
    assert dl.urllib_transport(dl.URL, {}, None, exact) == (dl.URL, PAGE)
    assert dl.urllib_transport(dl.URL, {}, None, FakeEden()) == (dl.URL, PAGE)


def test_rejects_an_unknown_table_id(tmp_path):
    transport = Transport()
    with pytest.raises(dl.DownloadError, match="99"):
        run(setup(tmp_path, ROW_A), transport, only=["21", "99"])
    assert transport.calls == []


def test_real_transport_checks_redirects_before_following_them():
    eden = FakeEden(status=302, headers=[("Location", "https://example.org/x")])
    with pytest.raises(dl.DownloadError):
        dl.urllib_transport(dl.URL, {"idTab": "21"}, None, eden)
    assert eden.requested == [dl.URL]


def test_real_transport_reads_no_more_than_the_cap():
    _, body = dl.urllib_transport(dl.URL, {}, 10, FakeEden(headers=[("Content-Length", str(len(PAGE)))]))
    assert body == PAGE[:10]
