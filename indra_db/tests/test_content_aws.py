from indra_db.cli import content_aws
from indra_db.cli.content_aws import PMC
from indra_db.cli.content import run
from indra_db.databases import texttypes

import pytest
from itertools import islice

from indra_db.cli.content_aws import _NihAwsClient


@pytest.mark.slow
def test_nih_aws_client_inventory():
    client = _NihAwsClient()

    manifest_key = client.get_latest_inventory_manifest_key()
    assert manifest_key.endswith("/manifest.json")

    csv_keys = client.get_inventory_csv_keys(manifest_key)
    assert len(csv_keys) > 0

    rows = list(islice(client.iter_article_versions_from_inventory(), 5))
    assert len(rows) == 5

    for pmcid, version, article_prefix, metadata_key in rows:
        assert pmcid.startswith("PMC")
        assert isinstance(version, int)
        assert article_prefix == f"{pmcid}.{version}"
        assert metadata_key == f"metadata/{article_prefix}.json"

        xml_key = client.get_xml_key(article_prefix)
        assert xml_key == f"{article_prefix}/{article_prefix}.xml"


def test_article_versions_from_inventory(tmp_path, monkeypatch):
    client = _NihAwsClient(local=True, local_root=str(tmp_path))
    inventory_rows = [
        ("PMC1", 1, "PMC1.1", "metadata/PMC1.1.json"),
        ("PMC1", 2, "PMC1.2", "metadata/PMC1.2.json"),
        ("PMC2", 1, "PMC2.1", "metadata/PMC2.1.json"),
        ]
    monkeypatch.setattr(
        client, "iter_article_versions_from_inventory",
        lambda: iter(inventory_rows)
        )

    article_versions = client.get_article_versions_from_inventory(
        skip_pmcids={"PMC2"}
        )

    assert article_versions == {
        "PMC1": [
            (1, "PMC1.1", "metadata/PMC1.1.json"),
            (2, "PMC1.2", "metadata/PMC1.2.json"),
            ]
        }


def test_select_version_per_source(tmp_path, monkeypatch):
    pmc = PMC(local=True, local_root=str(tmp_path))
    article_versions = {
        "PMC1": [
            (1, "PMC1.1", "metadata/PMC1.1.json"),
            (2, "PMC1.2", "metadata/PMC1.2.json"),
            (3, "PMC1.3", "metadata/PMC1.3.json"),
            ],
        "PMC2": [
            (1, "PMC2.1", "metadata/PMC2.1.json"),
            ],
        }
    metadata = {
        "metadata/PMC1.1.json": {
            "pmcid": "PMC1", "version": 1,
            "is_manuscript": True, "is_pmc_openaccess": False,
            },
        "metadata/PMC1.2.json": {
            "pmcid": "PMC1", "version": 2,
            "is_manuscript": False, "is_pmc_openaccess": True,
            },
        "metadata/PMC1.3.json": {
            "pmcid": "PMC1", "version": 3,
            "is_manuscript": False, "is_pmc_openaccess": True,
            },
        "metadata/PMC2.1.json": {
            "pmcid": "PMC2", "version": 1,
            "is_manuscript": True, "is_pmc_openaccess": True,
            },
        }
    monkeypatch.setattr(pmc.aws, "get_json", metadata.get)

    selected = list(pmc.iter_metadata(article_versions))

    assert [(source, key) for source, key, _ in selected] == [
        ("pmc_oa", "metadata/PMC1.3.json"),
        ("manuscripts", "metadata/PMC1.1.json"),
        ("manuscripts", "metadata/PMC2.1.json"),
        ]


def test_xml_falls_back_to_older_version(tmp_path, monkeypatch):
    pmc = PMC(local=True, local_root=str(tmp_path))
    article_versions = {
        "PMC1": [
            (1, "PMC1.1", "metadata/PMC1.1.json"),
            (2, "PMC1.2", "metadata/PMC1.2.json"),
            ]
        }
    metadata = {
        "metadata/PMC1.1.json": {
            "pmcid": "PMC1", "version": 1,
            "is_manuscript": False, "is_pmc_openaccess": True,
            },
        "metadata/PMC1.2.json": {
            "pmcid": "PMC1", "version": 2,
            "is_manuscript": False, "is_pmc_openaccess": True,
            },
        }

    def get_file(key):
        if key == "PMC1.2/PMC1.2.xml":
            raise FileNotFoundError(key)
        return "<article/>"

    monkeypatch.setattr(pmc.aws, "get_json", metadata.get)
    monkeypatch.setattr(pmc.aws, "get_file", get_file)

    xmls = list(pmc.iter_xmls(article_versions))

    assert len(xmls) == 1
    assert xmls[0][1:4] == (
        "pmc_oa", "PMC1.1/PMC1.1.xml", "<article/>"
        )


def test_upload_batch_does_not_prefilter_text_ref_review(monkeypatch,
                                                         tmp_path):
    pmc = PMC(local=True, local_root=str(tmp_path))
    tr = {
        "pmid": "1", "pmcid": "PMC1", "doi": None,
        "manuscript_id": None, "pub_year": 2020,
        }
    tc = {"pmcid": "PMC1"}
    filtered = []

    monkeypatch.setattr(pmc, "get_missing_pmids", lambda db, data: None)
    monkeypatch.setattr(content_aws.gatherer, "add",
                        lambda field, num=1: None)
    monkeypatch.setattr(
        pmc, "filter_text_refs",
        lambda db, data, primary_id_types: (
            set(), [("over_match_db", tuple(tr[col]
                                             for col in pmc.tr_cols))], {}
            )
        )
    monkeypatch.setattr(pmc, "upload_text_refs",
                        lambda db, data: ({}, []))
    monkeypatch.setattr(
        pmc, "filter_text_content",
        lambda db, data: filtered.extend(data) or set()
        )
    monkeypatch.setattr(pmc, "upload_text_content",
                        lambda db, data: set())

    pmc.upload_batch(object(), [tr], [tc])

    assert filtered == [tc]


def test_content_cli_uses_aws_pmc():
    source_param = next(param for param in run.params
                        if param.name == "sources")
    assert source_param.type.choices == ["pubmed", "pmc"]


def test_flush_source_batch_uses_bulk_copy(tmp_path):
    pmc = PMC(local=True, local_root=str(tmp_path))
    uploaded = []

    class FakeDb:
        def __init__(self):
            self.copies = []

        def copy_lazy(self, table, data, cols, constraint=None):
            self.copies.append((table, data, cols, constraint))

    db = FakeDb()
    pmc.upload_batch_for_source = (
        lambda db, source, trs, tcs:
        uploaded.append((source, trs, tcs))
        )
    batch = {
        "labels": [("PMC1.1/PMC1.1.xml", 0, 0),
                   ("PMC2.1/PMC2.1.xml", 1, 0)],
        "trs": [{"pmcid": "PMC1"}, {"pmcid": "PMC2"}],
        "tcs": [{"pmcid": "PMC1"}, {"pmcid": "PMC2"}],
        }

    pmc._flush_source_batch(db, "pmc_oa", batch)

    assert len(uploaded) == 1
    assert db.copies == [
        (
            "source_file",
            {
                ("pmc_oa", "PMC1.1/PMC1.1.xml"),
                ("pmc_oa", "PMC2.1/PMC2.1.xml"),
            },
            ("source", "name"),
            "source_file_source_name_key",
            )
        ]
    assert batch == {"labels": [], "trs": [], "tcs": []}


def test_nih_aws_client_pmcid():
    client = _NihAwsClient()

    article_prefix = "PMC5443623.1"
    metadata_key = client.get_metadata_key(article_prefix)
    xml_key = client.get_xml_key(article_prefix)

    metadata = client.get_json(metadata_key)
    xml_str = client.get_file(xml_key)

    assert metadata["pmcid"] == "PMC5443623"
    assert metadata["version"] == 1
    assert "<article" in xml_str[:1000]


@pytest.mark.slow
def test_pmc_parser_single_pmcid():
    pmc = PMC()

    article_prefix = "PMC5443623.1"
    metadata_key = pmc.aws.get_metadata_key(article_prefix)
    xml_key = pmc.aws.get_xml_key(article_prefix)

    metadata = pmc.aws.get_json(metadata_key)
    xml_str = pmc.aws.get_file(xml_key)

    res = pmc.get_data_from_xml_str(
        xml_str,
        xml_key,
        metadata=metadata,
    )

    assert res is not None

    tr, tc = res

    assert tr["pmcid"] == "PMC5443623"
    assert tr["pmid"] == "26010632"
    assert tr["doi"] == "10.1001/JAMA.2015.5024"
    assert tr["manuscript_id"] == "NIHMS857042"
    assert tr["pub_year"] == 2015

    assert tc["pmcid"] == "PMC5443623"
    assert tc["text_type"] == texttypes.FULLTEXT
    assert tc["license"] is not None
    assert tc["content"] is not None

@pytest.mark.slow
def test_pmc_source():
    pmc = PMC()

    metadata = pmc.aws.get_json("metadata/PMC5443623.1.json")
    source = pmc.get_source_from_metadata(metadata)

    assert source in {"pmc_oa", "manuscripts"}
    assert source == "manuscripts"
