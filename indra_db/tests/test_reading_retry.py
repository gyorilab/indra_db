from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from indra_db.cli.reading import BulkAwsReadingManager
from indra_db.reading.read_db import DatabaseReader, DatabaseReadingData
from indra_db.reading.submitter import DbReadingSubmitter
from indra_db.util.insert import insert_raw_agents


class FakeReading:
    reader_class = SimpleNamespace(name='SPARSER')
    reader_version = 'test-version'

    def __init__(self, tcid, reading):
        self.tcid = tcid
        self.reading = reading

    def make_tuple(self, batch_id):
        return self.tcid, batch_id, self.reading


def test_empty_result_is_distinct_from_failed_reading():
    reader_class = SimpleNamespace(name='SPARSER')
    failed = DatabaseReadingData(
        1, reader_class, 'test-version', 'json', None
    )
    empty = DatabaseReadingData(
        2, reader_class, 'test-version', 'json', {}
    )

    assert failed.zip_content() == b''
    assert empty.zip_content() != b''


def test_null_readings_are_not_stored():
    db = MagicMock()
    db.make_copy_batch_id.return_value = 123
    db_reader = object.__new__(DatabaseReader)
    db_reader.reader = SimpleNamespace(name='SPARSER')
    db_reader.new_readings = [
        FakeReading(1, None),
        FakeReading(2, {'events': []})
    ]
    db_reader._db = db
    db_reader.starts = {}
    db_reader.stops = {}

    with patch('indra_db.reading.read_db.gatherer.add'):
        db_reader.dump_readings_to_db()

    rows = db.copy_push.call_args.args[1]
    assert rows == [(2, 123, {'events': []})]
    assert db.copy_push.call_args.kwargs == {
        'constraint': 'reading-uniqueness'
    }


def test_null_readings_are_retried_once():
    manager = BulkAwsReadingManager(['SPARSER'], retry_null=True)
    first_submission = MagicMock()
    retry_submission = MagicMock()
    manager._submit_reading = MagicMock(
        side_effect=[first_submission, retry_submission]
    )
    manager._record_reader_versions = MagicMock(
        side_effect=['test-version', 'test-version']
    )
    manager._get_unread_tcids = MagicMock(
        side_effect=[{2, 3}, {3}]
    )

    assert manager._run_reading(MagicMock(), {1, 2, 3}, 'SPARSER')
    assert manager._submit_reading.call_count == 2
    assert manager._submit_reading.call_args_list[1].args[:2] == (
        {2, 3}, 'SPARSER'
    )
    assert manager._submit_reading.call_args_list[1].kwargs == {
        'suffix': 'retry_null',
        'read_mode': 'all'
    }


def test_unread_retry_lookup_is_batched():
    manager = BulkAwsReadingManager(['SPARSER'], retry_null=True)
    db = MagicMock()
    first_query = MagicMock()
    first_query.all.return_value = [(1,)]
    second_query = MagicMock()
    second_query.all.return_value = [(10000,)]
    db.filter_query.side_effect = [first_query, second_query]

    unread = manager._get_unread_tcids(
        db, set(range(10001)), 'SPARSER', 'test-version'
    )

    assert db.filter_query.call_count == 2
    assert unread == set(range(10001)) - {1, 10000}


def test_all_retry_shards_keep_read_mode():
    submitter = object.__new__(DbReadingSubmitter)
    submitter.job_base = 'test'
    submitter.s3_base = 'test/'
    submitter.batch_batch = None
    submitter.options = {}
    submitter.set_options(read_mode='all')

    first = submitter._get_base('first', 0, 10)
    second = submitter._get_base('second', 10, 20)

    assert first[7:9] == second[7:9] == ['all', 'all']
    assert submitter._get_extensions() == []


def test_insert_raw_agents_uses_known_statement_uuids():
    db = MagicMock()
    cursor = db.get_copy_cursor.return_value
    cursor.fetchmany.side_effect = [[(1, 'stmt-uuid')], []]
    stmt = SimpleNamespace(uuid='stmt-uuid')

    with patch('indra_db.util.insert.extract_agent_data',
               return_value=([], [], [])) as extract:
        insert_raw_agents(db, 123, [stmt])

    assert 'uuid = ANY' in cursor.execute.call_args.args[0]
    assert cursor.execute.call_args.args[1] == (['stmt-uuid'], 123)
    extract.assert_called_once_with(stmt, 1)
