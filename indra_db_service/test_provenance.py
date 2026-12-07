import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from indra.sources.indra_db_rest.query_results import StatementQueryResult
from indra.statements import Activation, Agent, Evidence

from indra_db_service.provenance import DATABASE_ENV


class TestProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as path, patch.dict(os.environ, {
            'TESTING_DB_APP': '1',
            'INDRA_DB_API_VUE_ROOT': path,
        }):
            from indra_db_service.api import app
        cls.client = app.test_client()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'provenance.sqlite'
        config = patch.dict(os.environ, {DATABASE_ENV: str(self.path)})
        config.start()
        self.addCleanup(config.stop)

        evidence = Evidence(source_api='reach', pmid='123',
                            text='A activates B.')
        self.source = evidence.get_source_hash()
        self.stmt = Activation(Agent('A'), Agent('B'), evidence=[evidence])
        self.statement = self.stmt.get_hash()
        # Simulate evidence whose text changed while retaining its database hash.
        evidence.text = 'A activates [redacted].'
        with closing(sqlite3.connect(str(self.path))) as db, db:
            db.executescript('''
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO metadata VALUES ('schema_version', '3'),
                    ('validation_status', 'validated'), ('run_id', 'test'),
                    ('taxonomy_version', 'v7');
                CREATE TABLE evidence_provenance (
                    statement_hash INTEGER, source_hash INTEGER,
                    publication_key TEXT, annotation TEXT,
                    PRIMARY KEY (statement_hash, source_hash, publication_key));
            ''')
            db.executemany('INSERT INTO evidence_provenance VALUES (?,?,?,?)', [
                (self.statement, self.source, 'PMID:123',
                 '{"level_1":"primary_data","reasoning":"Authors report an experiment."}'),
                (self.statement, self.source, 'PMID:456', '{"level_1":"citation"}'),
            ])

    def result(self):
        data = self.stmt.to_json()
        # Identical hashes can occur in evidence from different publications.
        data['evidence'][0]['source_hash'] = self.source
        data['evidence'].extend(
            dict(data['evidence'][0], pmid=pmid, text_refs={'PMID': pmid})
            for pmid in ('456', '789')
        )
        h = self.statement
        return StatementQueryResult({h: data}, 100, 0, {h: 4}, {h: 1.0}, 3,
                                    {h: {'reach': 4}}, {})

    def test_statement_and_dedicated_routes_match(self):
        with patch('indra_db_service.api.get_ro_host', return_value='fixture'), \
                patch('indra_db.client.readonly.query.Query.get_statements',
                      side_effect=lambda **_: self.result()) as query:
            standard = self.client.get(
                '/statements/from_hash/%d?format=json-js&with_english=true'
                % self.statement
            )
            params = [('statement', str(self.statement)), ('statement', '999'),
                      ('explanation', 'true'), ('ev_limit', '3')]
            dedicated = self.client.get('/provenance/classifications',
                                        query_string=params)
            self.assertEqual(query.call_args[1]['ev_limit'], 3)
            self.assertIsNotNone(query.call_args[1]['evidence_filter'])
        self.assertEqual(standard.status_code, 200, standard.get_data(as_text=True))
        self.assertEqual(dedicated.status_code, 200, dedicated.get_data(as_text=True))
        key = str(self.statement)
        evidence = standard.get_json()['statements'][key]['evidence']
        self.assertEqual(evidence[0]['source_hash'], str(self.source))
        self.assertNotIn('provenance_classification', evidence[2])
        data = dedicated.get_json()
        self.assertEqual(data['missing'], ['999'])
        entry = data['statements'][key]
        self.assertFalse(entry['all_evidence_checked'])
        self.assertEqual(entry['evidence_checked'], 3)
        self.assertEqual([r['publication'] for r in entry['classifications']],
                         ['PMID:123', 'PMID:456'])
        self.assertEqual(
            [r['provenance_classification'] for r in entry['classifications']],
            [ev['provenance_classification'] for ev in evidence[:2]],
        )
        self.assertEqual(evidence[0]['provenance_classification']['level_1'],
                         'primary_data')
        self.assertIn('reasoning', evidence[0]['provenance_classification'])

    def test_unavailable_database_and_invalid_parameter(self):
        self.path.unlink()
        route = '/provenance/classifications'
        with patch('indra_db_service.api.get_ro_host', return_value='fixture'), \
                patch('indra_db.client.readonly.query.Query.get_statements',
                      side_effect=lambda **_: self.result()) as query:
            bad = self.client.get(route, query_string={'statement': 'invalid'})
            self.assertEqual(bad.status_code, 400)
            query.assert_not_called()
            self.assertEqual(self.client.get(
                route, query_string={'statement': self.statement}).status_code, 503)
            standard = self.client.get('/statements/from_hash/%d' % self.statement)
        self.assertEqual(standard.status_code, 200)
        self.assertNotIn('provenance_classification',
                         standard.get_json()['statements'][str(self.statement)]['evidence'][0])
