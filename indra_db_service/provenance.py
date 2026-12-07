"""Read evidence provenance classifications from a serving SQLite file."""

import json
import logging
import os
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path


logger = logging.getLogger('provenance')
DATABASE_ENV = 'INDRA_DB_API_PROVENANCE_DB'
MATCHING_POLICY = 'current-response-statement-source-publication-v1'


class ProvenanceUnavailable(Exception):
    """The configured provenance database cannot be queried."""


def _hash(value):
    if isinstance(value, str) and re.fullmatch(r'-?\d+', value):
        value = int(value)
    if type(value) is not int or not -(2 ** 63) <= value < 2 ** 63:
        raise ValueError('Expected a signed 64-bit integer hash')
    return value


def _publication(evidence):
    refs = evidence.get('text_refs') or {}
    direct = str(evidence.get('pmid') or '').strip()
    reference = str(refs.get('PMID') or '').strip()
    if direct and reference and direct != reference:
        return None
    pmid = direct or reference
    if pmid:
        return 'PMID:' + pmid if pmid.isdigit() else None
    pmcid = str(refs.get('PMCID') or '').strip().upper()
    if pmcid:
        return 'PMCID:' + pmcid if re.fullmatch(r'PMC\d+', pmcid) else None
    doi = str(refs.get('DOI') or '').strip().lower()
    if doi.startswith('https://doi.org/'):
        doi = doi[len('https://doi.org/'):]
    return 'DOI:' + doi if re.fullmatch(r'10\.\d+/\S+', doi) else None


def _evidence_by_key(statements):
    records = defaultdict(list)
    for statement_hash, statement in statements.items():
        for evidence in statement.get('evidence', []):
            publication = _publication(evidence)
            if publication is None:
                continue
            try:
                key = (_hash(statement_hash), _hash(evidence.get('source_hash')),
                       publication)
            except ValueError:
                continue
            records[key].append(evidence)
    return records


def _read_annotations(path, records):
    if not path:
        raise ProvenanceUnavailable('Provenance database is not configured')
    pairs = list(dict.fromkeys(key[:2] for key in records))
    matches = {}
    try:
        uri = Path(path).expanduser().resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            metadata = dict(db.execute('SELECT key, value FROM metadata'))
            version = metadata.get('schema_version')
            status = metadata.get('validation_status')
            ready = status == 'validated' or (
                status == 'runtime_matching'
                and metadata.get('matching_policy') == MATCHING_POLICY
            )
            if version not in {'2', '3'} or not ready:
                raise ValueError('Unsupported provenance database metadata')
            run = {key: metadata[key] for key in ('run_id', 'taxonomy_version')}
            publication_column = 'a.publication_key' if version == '3' else 'NULL'
            # Stay below SQLite's legacy limit of 999 query parameters.
            for start in range(0, len(pairs), 400):
                batch = pairs[start:start + 400]
                values = ','.join('(?,?)' for _ in batch)
                query = f'''
                    WITH requested(statement_hash, source_hash) AS (VALUES {values})
                    SELECT a.statement_hash, a.source_hash,
                           {publication_column}, a.annotation
                    FROM requested r JOIN evidence_provenance a
                    USING (statement_hash, source_hash)
                '''
                rows = db.execute(query, [value for pair in batch for value in pair])
                for statement, source, publication, payload in rows:
                    annotation = json.loads(payload)
                    if not isinstance(annotation, dict):
                        raise ValueError('Expected a provenance annotation object')
                    legacy_publication = annotation.pop('_publication_key', None)
                    key = statement, source, publication or legacy_publication
                    if key in records:
                        matches[key] = {**annotation, **run}
    except (sqlite3.Error, OSError, ValueError, KeyError) as error:
        raise ProvenanceUnavailable(
            'Provenance database is unavailable or incompatible'
        ) from error
    return matches


def add_provenance_annotations(statements):
    """Attach saved annotations to evidence in the current statement response."""
    path = os.environ.get(DATABASE_ENV)
    if not path:
        return
    records = _evidence_by_key(statements)
    if not records:
        return
    try:
        matches = _read_annotations(path, records)
    except ProvenanceUnavailable as error:
        logger.warning('Could not read provenance annotations: %s', error.__cause__)
        return
    for key, annotation in matches.items():
        for evidence in records[key]:
            evidence['provenance_classification'] = dict(annotation)


def parse_provenance_request(args):
    if set(args) - {'statement', 'explanation', 'ev_limit', 'api_key'}:
        raise ValueError('Unsupported provenance query parameter')
    values = [value.strip() for item in args.getlist('statement')
              for value in item.split(',') if value.strip()]
    if not 1 <= len(values) <= 100:
        raise ValueError('Provide between 1 and 100 statement hashes')
    hashes = list(dict.fromkeys(_hash(value) for value in values))
    explanation = args.get('explanation', 'false').lower()
    if explanation not in {'true', 'false'}:
        raise ValueError('explanation must be true or false')
    limit = _hash(args.get('ev_limit', '1000'))
    if not 1 <= limit <= 10000:
        raise ValueError('ev_limit must be between 1 and 10000')
    return hashes, explanation == 'true', limit


def get_provenance_classifications(statements, hashes, counts, explanations,
                                   limit):
    """Return annotations for the requested evidence visible to this caller."""
    statements = {str(key): statement for key, statement in statements.items()}
    evidence_counts = {str(key): count for key, count in counts.items()}
    output = {}
    for key in map(str, hashes):
        checked = len(statements.get(key, {}).get('evidence', []))
        total = evidence_counts.get(key)
        output[key] = {
            'classifications': [], 'statement_returned': key in statements,
            'evidence_checked': checked, 'total_evidence': total,
            'all_evidence_checked': key in statements and checked == total,
        }

    records = _evidence_by_key({key: statements[key] for key in output
                                if key in statements})
    matches = _read_annotations(os.environ.get(DATABASE_ENV), records)
    for statement, source, publication in records:
        label = matches.get((statement, source, publication))
        if label is None:
            continue
        if not explanations:
            label.pop('reasoning', None)
        output[str(statement)]['classifications'].append({
            'source_hash': str(source), 'publication': publication,
            'provenance_classification': label,
        })
    return {
        'statements': output, 'evidence_limit': limit,
        'missing': [key for key in output if not output[key]['classifications']],
        'matching_policy': MATCHING_POLICY,
    }
